//! Detect and escape Windows RedirectionGuard (`EnforceRedirectionTrust`) inherited
//! from the MSI installer (`msiexec.exe`) or Tauri's MSI updater.
//!
//! On Windows 11, `msiexec.exe` runs with `ProcessRedirectionTrustPolicy`
//! (`EnforceRedirectionTrust = 1`) enabled in its process token. When the MSI
//! finishes and launches Voicebox directly, both `voicebox.exe` and every
//! `voicebox-server*.exe` sidecar it spawns inherit that mitigation policy.
//!
//! Under `EnforceRedirectionTrust = 1`, the Windows kernel blocks traversal of
//! any non-administrator symbolic link with `ERROR_UNTRUSTED_MOUNT_POINT` (448).
//! On machines with Windows Developer Mode enabled, `huggingface_hub` creates
//! relative symlinks (`snapshots/<rev>/<file> -> ../../blobs/<hash>`) that the
//! process then cannot stat or open, causing every model download/load to fail
//! with misleading `transformers` errors (e.g. "Unrecognized model ... Should
//! have a `model_type` key in its config.json").
//!
//! Windows forbids disabling `EnforceRedirectionTrust` from inside an already
//! tainted process via `SetProcessMitigationPolicy`. Instead, we delegate a
//! clean relaunch through the user's desktop shell (`explorer.exe` via COM
//! `IShellDispatch2::ShellExecute`, the documented `ShellExecInExplorerProcess`
//! pattern) so the new process starts with Explorer's untainted token.

use std::ffi::OsString;
use std::path::Path;

/// Guard argument appended on relaunch so a failing Explorer token can never
/// cause an infinite relaunch loop.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const RELAUNCH_GUARD_ARG: &str = "--voicebox-skip-relaunch";

/// Escape hatch for tests or debugging.
#[cfg(windows)]
const SKIP_RELAUNCH_ENV: &str = "VOICEBOX_SKIP_REDIRECTION_RELAUNCH";

/// Bit 0 of `PROCESS_MITIGATION_REDIRECTION_TRUST_POLICY.Flags`.
#[cfg(windows)]
const ENFORCE_REDIRECTION_TRUST_BIT: u32 = 0x1;

/// Pure decision helper: whether startup should attempt an Explorer relaunch.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn should_relaunch(enforced: bool, args: &[OsString], skip_env: bool) -> bool {
    if !enforced || skip_env {
        return false;
    }
    !args.iter().any(|arg| arg == RELAUNCH_GUARD_ARG)
}

/// Quote a single argument for Windows `CommandLineToArgvW` parsing.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn quote_windows_arg(arg: &str) -> String {
    if !arg.is_empty()
        && !arg
            .chars()
            .any(|c| matches!(c, ' ' | '\t' | '\n' | '\x0b' | '"'))
    {
        return arg.to_string();
    }

    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                // Escape every preceding backslash plus the quote itself.
                for _ in 0..(backslashes * 2 + 1) {
                    out.push('\\');
                }
                out.push('"');
                backslashes = 0;
            }
            _ => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                backslashes = 0;
                out.push(ch);
            }
        }
    }
    // Trailing backslashes precede the closing quote and must be doubled.
    for _ in 0..(backslashes * 2) {
        out.push('\\');
    }
    out.push('"');
    out
}

/// Build the parameter string for `IShellDispatch2::ShellExecute`, preserving
/// any caller-supplied arguments (after `argv[0]`) and appending the loop guard.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn build_relaunch_params(args: &[OsString]) -> String {
    let mut parts: Vec<String> = args
        .iter()
        .skip(1)
        .filter(|arg| *arg != RELAUNCH_GUARD_ARG)
        .map(|arg| quote_windows_arg(&arg.to_string_lossy()))
        .collect();
    parts.push(RELAUNCH_GUARD_ARG.to_string());
    parts.join(" ")
}

/// Return `true` when the current process has Windows RedirectionGuard
/// enforcement (`EnforceRedirectionTrust`) enabled.
#[cfg(windows)]
pub(crate) fn is_redirection_trust_enforced() -> bool {
    use std::ffi::c_void;
    use std::mem::size_of;
    use windows::Win32::System::SystemServices::PROCESS_MITIGATION_REDIRECTION_TRUST_POLICY;
    use windows::Win32::System::Threading::{
        GetCurrentProcess, GetProcessMitigationPolicy, ProcessRedirectionTrustPolicy,
    };

    let mut policy = PROCESS_MITIGATION_REDIRECTION_TRUST_POLICY::default();
    let ok = unsafe {
        GetProcessMitigationPolicy(
            GetCurrentProcess(),
            ProcessRedirectionTrustPolicy,
            (&mut policy as *mut PROCESS_MITIGATION_REDIRECTION_TRUST_POLICY).cast::<c_void>(),
            size_of::<PROCESS_MITIGATION_REDIRECTION_TRUST_POLICY>(),
        )
    };
    if ok.is_err() {
        return false;
    }
    let flags = unsafe { policy.Anonymous.Flags };
    (flags & ENFORCE_REDIRECTION_TRUST_BIT) != 0
}

#[cfg(not(windows))]
#[allow(dead_code)]
pub(crate) fn is_redirection_trust_enforced() -> bool {
    false
}

/// Launch `exe` with `params` through the user's running `explorer.exe` shell
/// so the new process inherits Explorer's clean token instead of `msiexec`'s
/// `EnforceRedirectionTrust` mitigation policy.
#[cfg(windows)]
pub(crate) fn relaunch_via_explorer(exe: &Path, params: &str) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows::core::{Interface, BSTR};
    use windows::Win32::Foundation::RPC_E_CHANGED_MODE;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, IDispatch, IServiceProvider,
        CLSCTX_LOCAL_SERVER, COINIT_APARTMENTTHREADED,
    };
    use windows::Win32::System::Variant::VARIANT;
    use windows::Win32::UI::Shell::{
        IShellBrowser, IShellDispatch2, IShellFolderViewDual, IShellWindows, SID_STopLevelBrowser,
        ShellWindows, CSIDL_DESKTOP, SVGIO_BACKGROUND, SWC_DESKTOP, SWFO_NEEDDISPATCH,
    };
    use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    fn os_str_to_bstr(s: &std::ffi::OsStr) -> BSTR {
        let wide: Vec<u16> = s.encode_wide().collect();
        BSTR::from_wide(&wide)
    }

    struct ComGuard(bool);
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
    let should_uninit = if hr.is_ok() {
        true
    } else if hr == RPC_E_CHANGED_MODE {
        false
    } else {
        return Err(format!("CoInitializeEx failed: {hr:?}"));
    };
    let _com_guard = ComGuard(should_uninit);

    let shell_windows: IShellWindows =
        unsafe { CoCreateInstance(&ShellWindows, None, CLSCTX_LOCAL_SERVER) }
            .map_err(|e| format!("CoCreateInstance(ShellWindows) failed: {e}"))?;

    let loc = VARIANT::from(CSIDL_DESKTOP as i32);
    let empty = VARIANT::default();
    let mut hwnd: i32 = 0;
    let desktop_disp: IDispatch = unsafe {
        shell_windows.FindWindowSW(&loc, &empty, SWC_DESKTOP, &mut hwnd, SWFO_NEEDDISPATCH)
    }
    .map_err(|e| format!("IShellWindows::FindWindowSW(SWC_DESKTOP) failed: {e}"))?;

    let service_provider: IServiceProvider = desktop_disp
        .cast()
        .map_err(|e| format!("cast desktop dispatch to IServiceProvider failed: {e}"))?;

    let shell_browser: IShellBrowser =
        unsafe { service_provider.QueryService(&SID_STopLevelBrowser) }
            .map_err(|e| format!("QueryService(SID_STopLevelBrowser) failed: {e}"))?;

    let shell_view = unsafe { shell_browser.QueryActiveShellView() }
        .map_err(|e| format!("QueryActiveShellView failed: {e}"))?;

    let bg_disp: IDispatch = unsafe { shell_view.GetItemObject(SVGIO_BACKGROUND) }
        .map_err(|e| format!("GetItemObject(SVGIO_BACKGROUND) failed: {e}"))?;

    let folder_view: IShellFolderViewDual = bg_disp
        .cast()
        .map_err(|e| format!("cast background view to IShellFolderViewDual failed: {e}"))?;

    let app_disp: IDispatch = unsafe { folder_view.Application() }
        .map_err(|e| format!("IShellFolderViewDual::Application failed: {e}"))?;

    let shell_dispatch: IShellDispatch2 = app_disp
        .cast()
        .map_err(|e| format!("cast Application to IShellDispatch2 failed: {e}"))?;

    let exe_bstr = os_str_to_bstr(exe.as_os_str());
    let params_var = VARIANT::from(BSTR::from(params));
    let dir_var = exe
        .parent()
        .map(|p| VARIANT::from(os_str_to_bstr(p.as_os_str())))
        .unwrap_or_default();
    let op_var = VARIANT::from(BSTR::from("open"));
    let show_var = VARIANT::from(SW_SHOWNORMAL.0);

    unsafe { shell_dispatch.ShellExecute(&exe_bstr, &params_var, &dir_var, &op_var, &show_var) }
        .map_err(|e| format!("IShellDispatch2::ShellExecute failed: {e}"))?;

    Ok(())
}

/// If this Windows process inherited `EnforceRedirectionTrust` (typically from
/// `msiexec.exe`), relaunch cleanly through `explorer.exe` and return `true`
/// so the caller can exit before initializing WebView2 or spawning sidecars.
#[cfg(windows)]
pub(crate) fn relaunch_if_tainted() -> bool {
    let args: Vec<OsString> = std::env::args_os().collect();
    let skip_env = std::env::var_os(SKIP_RELAUNCH_ENV)
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if !should_relaunch(is_redirection_trust_enforced(), &args, skip_env) {
        return false;
    }

    let Ok(exe) = std::env::current_exe() else {
        eprintln!(
            "redirection_guard: EnforceRedirectionTrust is active, but current_exe() failed; continuing"
        );
        return false;
    };

    let params = build_relaunch_params(&args);
    match relaunch_via_explorer(&exe, &params) {
        Ok(()) => {
            eprintln!(
                "redirection_guard: relaunched via explorer.exe to clear inherited EnforceRedirectionTrust"
            );
            true
        }
        Err(err) => {
            eprintln!(
                "redirection_guard: EnforceRedirectionTrust is active and Explorer relaunch failed ({err}); continuing"
            );
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_relaunch_respects_enforcement_and_guards() {
        let base = vec![OsString::from("voicebox.exe")];
        assert!(!should_relaunch(false, &base, false));
        assert!(should_relaunch(true, &base, false));
        assert!(!should_relaunch(true, &base, true));

        let with_guard = vec![
            OsString::from("voicebox.exe"),
            OsString::from(RELAUNCH_GUARD_ARG),
        ];
        assert!(!should_relaunch(true, &with_guard, false));
    }

    #[test]
    fn quote_windows_arg_handles_spaces_quotes_and_backslashes() {
        assert_eq!(quote_windows_arg("--flag"), "--flag");
        assert_eq!(quote_windows_arg(""), "\"\"");
        assert_eq!(quote_windows_arg("hello world"), "\"hello world\"");
        assert_eq!(quote_windows_arg(r#"a"b"#), r#""a\"b""#);
        assert_eq!(quote_windows_arg(r#"C:\My Dir\"#), r#""C:\My Dir\\""#);
        assert_eq!(quote_windows_arg(r#"a\"b"#), r#""a\\\"b""#);
    }

    #[test]
    fn build_relaunch_params_preserves_caller_args_and_appends_guard() {
        let args = vec![
            OsString::from(r"C:\Program Files\Voicebox\voicebox.exe"),
            OsString::from("--data-dir"),
            OsString::from(r"C:\My Data\voicebox"),
        ];
        assert_eq!(
            build_relaunch_params(&args),
            format!(r#"--data-dir "C:\My Data\voicebox" {RELAUNCH_GUARD_ARG}"#)
        );

        let empty_args = vec![OsString::from("voicebox.exe")];
        assert_eq!(build_relaunch_params(&empty_args), RELAUNCH_GUARD_ARG);
    }

    #[cfg(windows)]
    #[test]
    fn normal_test_process_is_not_redirection_trust_enforced() {
        // Standard dev/CI test runs are spawned outside msiexec.
        assert!(!is_redirection_trust_enforced());
    }
}
