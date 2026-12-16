<!-- This file is compiled automatically during the release workflow. -->
<!-- Do not edit manually — your changes will be overwritten. -->
<!-- To update the draft: ask the agent to use the draft-release-notes skill. -->
<!-- To finalize a release: ask the agent to use the release-bump skill. -->

# Changelog

## [Unreleased]

## [0.8.0] - 2026-12-08

**Find everything.** This release is about reaching what Voicebox already does. Ctrl/Cmd+K opens a command palette for common actions, navigation, voices and recent takes. The app opens on a Home page, and the rail can carry labels. The Generate box shows only what the selected model can do and queues takes while one renders. Designed voices start from 13 presets with a live Details summary, and transcripts carry timestamps and export as SRT or VTT. Dubbing arrives as a preview: import a video, translate its lines and hear them back in a cloned voice. A voice profile can pin a model size, and readiness notices follow the app language. GPU detection is also stricter, so ROCm and CUDA builds fall back to CPU before a GPU that can't run them crashes the server, and frozen builds keep using a working system CA file instead of always switching to the bundled one.

### Dubbing (Preview)

- **A Dubbing page.** Dubbing in the sidebar lists your dub projects. New dub imports a video or audio file (picked, dropped or uploaded to a remote server), asks for consent to clone the voice, and lets you pick target languages, a cloned or library voice, and whether to keep the background. The editor plays the video beside its lines; each line shows the source, an editable translation, its take and how well it fits its slot, with Generate, Lock and Shorten per line, a filter for lines that need fixing, Paste and subtitle import with a preview of what changes, and keyboard shortcuts for playback. Export writes MP4, WAV, SRT, VTT or TXT. The page is in English for now; the other ten languages show the English text until translations land. Independent implementation; it mirrors VoiceStudio's behaviour only. ([#1390](https://github.com/jamiepine/voicebox/pull/1390))
- **The desktop app ships its own FFmpeg.** Installers now carry an LGPL build of ffmpeg and ffprobe, built from source by `scripts/fetch_ffmpeg.py`, so dubbing, MP3 and M4B exports (chapters included) and video previews work without installing FFmpeg yourself. The Linux build includes libvpx for the dubbing editor's preview copies. To use your own build, set `VOICEBOX_FFMPEG_DIR` to its folder; the app keeps that setting. `just build` and `bun run build` build the sidecars too. ([#1389](https://github.com/jamiepine/voicebox/pull/1389))
- **Agents can dub a video over MCP.** Four tools cover the whole flow: `voicebox_dub_start` (a local file, target languages and consent; `auto_generate` runs everything), `voicebox_dub_status` (stage, progress, per-language takes and issues, readiness problems with a fix, every exported file, and one job by `job_id`), `voicebox_dub_get_lines` (JSON or SRT) and `voicebox_dub_export` (MP4, WAV, SRT, VTT or TXT). Regional language tags such as `pt-BR` match however they are spelled. ([#1388](https://github.com/jamiepine/voicebox/pull/1388))
- **Dub a video into another language in one voice.** Generate voices each translated line with a clone of the speaker, built from the clearest few seconds of their own speech (or a voice from your library), fits each take to its time slot by trimming long pauses and speeding up by at most 1.35×, offers a shorter translation for lines that still don't fit, and mixes the dub over the separated background, or ducked under the original for a voice-over, with a true-peak limiter. Only lines whose text, voice or engine changed are generated again, and an export refuses lines whose take no longer matches the text unless you skip them. Export writes an MP4 with the video copied untouched and the dub as a new default audio track (optionally keeping the original), a 24-bit WAV, or SRT, VTT and TXT subtitles, and never replaces a file unless you ask. Voice models are never downloaded during a dub; Generate asks you to install one. Backed by `POST /dub/projects/{id}/generate`, `GET /dub/projects/{id}/plan`, the speakers routes and `POST /dub/projects/{id}/export`. ([#1387](https://github.com/jamiepine/voicebox/pull/1387))
- **Dubbing lines translate with your LLM, or with pasted text and subtitles.** A dub project's lines translate in batches of 20 with the lines around them as context, a character budget from each line's time slot, and a glossary of fixed terms and names to keep. It uses the LLM set up in Settings, or downloads nothing and falls back to the built-in Qwen3 model when that's installed, with a notice. Each reply must echo the start of its source line, so a model that shifts answers between lines is caught and the line is asked again on its own. A line you edit or lock while a translation runs keeps your edit. Shorten asks for a version that fits the slot and never offers one longer than the current text. You can also paste a translation (an SRT or VTT, numbered lines, or one line per line) or import a target-language subtitle file; a preview shows which lines each one changes before anything is saved, and each subtitle cue goes to the line it overlaps most. Backed by `POST /dub/projects/{id}/translate`, `/shorten` and `/paste`. ([#1386](https://github.com/jamiepine/voicebox/pull/1386))
- **Dub projects: import a video or audio file and get timed lines.** A dub project starts from a local file or an upload (up to 8 GB). Uploads are stored in the project; a local file stays where it is unless you ask for a copy (`copy_source`), and can be relinked if it moves (only to the same file). Analysis extracts the audio, separates the voice from the background with a checksum-verified UVR model you install from Models (credit required), and transcribes with Whisper into lines split at natural pauses; or import an SRT or VTT and skip transcription, with a preview of what it replaces first. Long work runs as jobs that report progress over `GET /dub/events`, survive a restart as interrupted and resume from the step they stopped in. Backed by the `/dub` routes documented in `backend/README.md`. ([#1384](https://github.com/jamiepine/voicebox/pull/1384), [#1385](https://github.com/jamiepine/voicebox/pull/1385))

### Navigation and shortcuts

- **A Home page and a labelled sidebar.** The app now opens on Home instead of Generate. Home has three large cards (Generate, New voice, Dictate), three small ones (Stories, Effects, Agents & MCP), your last five takes with inline play and Open, and the six voices you used most recently with a **Use** button that opens Generate with that voice selected. With no voices it shows "Create your first voice"; with no takes, "Your generations will appear here". Hovering or tabbing to a rail icon, Dubbing included, shows its name, and Voices and Settings list their sub-pages there (All voices, New clone, Describe a voice; each Settings tab). Settings → General → **Show labels**, or the button at the bottom of the rail, widens the rail into a 200 px sidebar with names. It's on by default in windows 1280 px or wider, and your choice is remembered. Generate moved to `/generate`; finishing first-run setup still lands there with the starter voice selected, and skipping it lands on Home. ([#1370](https://github.com/jamiepine/voicebox/pull/1370))
- **A command palette, keyboard shortcuts and a settings search box.** Press Ctrl+K (⌘K on macOS) anywhere to open the palette. It lists Actions (generate speech, new voice, describe a voice, start dictation, download a model, switch theme, open settings, open logs, keyboard shortcuts), Go to (every page and settings section, taken from the router so a new page shows up on its own), Voices (pick one and Generate opens with it ready to type) and Recent takes (Enter plays one). Matching is fuzzy and knows synonyms, so "gen", "tts" and "speak" all find Generate. Ctrl+Enter (⌘↵) generates from any field in the Generate box and the hint shows on the button, Ctrl+, (⌘,) opens Settings, and `?` opens a cheatsheet of the shortcuts that are bound, except while you're typing in a text field. Settings has a search box that filters its sections and rows and, when the current section has no match, points to the sections that do. The palette strings are in all eleven languages; the non-English wording is a first draft. ([#1374](https://github.com/jamiepine/voicebox/pull/1374))

### Transcription

- **Transcripts now carry timestamps, and captures export as SRT or VTT subtitles.** Whisper's segment times, and word times when you ask for them, now come back from both the MLX path (Apple Silicon) and the PyTorch path (Windows, Linux, Intel Macs). In Captures, Export gains Subtitles (SRT) and Subtitles (VTT); captures made before this release export as one cue spanning the clip. `POST /transcribe` accepts `timestamps` (`none`, `segments` or `words`) and `format` (`json`, `srt`, `vtt` or `txt`), and `GET /captures/{id}/transcript` returns a capture's timed transcript in the same formats. `POST /v1/audio/transcriptions` now fills `verbose_json`, `srt` and `vtt` with real segments instead of one cue for the whole clip, and honours `timestamp_granularities[]=word`. The MCP `voicebox_transcribe` tool takes an optional `format` (`text`, `json`, `srt` or `vtt`). Windows still decode on their own, so long audio doesn't loop. This is the first step toward dubbing. ([#1376](https://github.com/jamiepine/voicebox/pull/1376))

### Voice design

- **Starting points and a live Details summary for designed voices.** "Describe a voice" now opens with 13 starting points (Narrator, Newsreader, Bedtime story, Whisper, Old sage, Hype, Kid, Villain, Helpdesk, Meditation, Late-night radio, Professor, Streamer). Each fills the description with a voice that differs from the others in at least two of gender, age, pitch, pace and accent. Under the box, a Details summary shows the gender, age, pitch, pace, accent and tone that Voicebox reads from the description. The server reads it from the exact text the form saves, so editing the text updates the summary and the two can't disagree. Editing a designed voice shows the same summary. Backed by `GET /profiles/design/starting-points` and `POST /profiles/design/describe`. ([#1372](https://github.com/jamiepine/voicebox/pull/1372))

### Generation

- **The Generate box shows the model size in narrow windows.** The engine pill under the text box now reads a short name with its size, such as "Qwen 0.6B" or "CustomVoice 0.6B", instead of cutting off after "Qwen". The licence badge stays there for non-commercial models. ([#1426](https://github.com/jamiepine/voicebox/pull/1426))
- **Voices made outside the app show up when you come back to it.** A voice created through the API, MCP or an agent appears in Generate's voice list when the Voicebox window regains focus, without a restart. ([#1426](https://github.com/jamiepine/voicebox/pull/1426))
- **A voice profile can pin a model size.** Next to its default engine, a profile now stores a variant (Qwen 0.6B or 1.7B, TADA 1B or 3B). Generate, `/speak`, MCP `speak` and the OpenAI-compatible endpoints use the pin when a request names no size, and the pin outranks the small-GPU 0.6B default. Sizes an engine doesn't ship are refused. ([#1415](https://github.com/jamiepine/voicebox/pull/1415) by @nandinhos)
- **The composer only offers what the selected model can do.** Delivery instructions are disabled with the reason on models that don't follow them (Kokoro, Chatterbox, LuxTTS and the other cloning engines), and the reason links to the Models page filtered to the models that do. The tag menu marks tags the model can't perform as "would be read aloud", and the composer warns before you send text with such tags. Kokoro and Qwen CustomVoice show a built-in voice picker instead of cloned profiles, and the language list follows the selected model size. The server refuses the same combinations with a 400 that names the fix, instead of silently ignoring a control. Backed by `GET /engines`. ([#1373](https://github.com/jamiepine/voicebox/pull/1373))
- **Queue more takes while one renders.** The Generate button reads "Add to queue (N in progress)" while jobs run, and a queue pill above the composer lists them with Cancel per take and Clear finished. A take stays in the queue if a status check fails briefly, and leaves it only when the take no longer exists. ([#1373](https://github.com/jamiepine/voicebox/pull/1373))
- **Every take shows how it was rendered.** History rows show the audio length, how long the render took and the sample rate, for example "4.2s · rendered in 12s · 24 kHz", with the real-time factor on hover. New takes record their sample rate. ([#1373](https://github.com/jamiepine/voicebox/pull/1373))

### Fixes

- **Readiness notices follow the app language.** The banners on Generate, Stories and Captures and the reasons on the disabled Generate and Dictate buttons are now built in the UI instead of shown in server English, in all 11 locales (Vietnamese and Bengali gain their full readiness strings). The server's detail for errors and setup problems stays visible under the banner. ([#1416](https://github.com/jamiepine/voicebox/pull/1416) by @nandinhos)
- **Frozen builds only fall back to the bundled CA certificates when they need to.** The 0.7.3 fix made packaged builds use certifi's CA bundle; they now switch to it only when OpenSSL's default CA file is missing, empty or has no loadable certificate, so a working system bundle is still used. Setting `SSL_CERT_FILE` or `SSL_CERT_DIR` yourself still wins. ([#1424](https://github.com/jamiepine/voicebox/pull/1424))
- **ROCm builds only count a generic GPU target for the GPUs it covers.** The pre-launch guard that keeps RDNA 1 cards off ROCm accepted any `gfx*-generic` entry in the build's target list, so an RX 5000-series card on a build that only ships `gfx11-generic` still reached the crash the guard exists to prevent. Each generic target now covers only the GPU generations LLVM lists for it, and a target that sets a feature mode (`xnack`, `sramecc`) only counts for a device in that mode. A generic target Voicebox doesn't know yet is still accepted, so a newer ROCm build doesn't push a supported GPU to CPU. ([#1413](https://github.com/jamiepine/voicebox/pull/1413))
- **The CUDA architecture check actually runs.** It called a private PyTorch function that no longer exists, so the startup warning and the GPU self-test never flagged anything. They now read PyTorch's public architecture list, count PTX and same-major SASS as coverage (an RTX 40-series card on a build with `sm_86` is fine), and treat arch-specific entries such as `sm_90a` as matching only that GPU. A GPU the build can't run now falls back to CPU with a clear message, and the warning no longer tells packaged-app users to `pip install` a nightly PyTorch. ([#1414](https://github.com/jamiepine/voicebox/pull/1414))
- **A ROCm GPU that crashes at startup now falls back to CPU.** Voicebox starts the GPU runtime in a child process first, so a native crash (such as the one RDNA 1 and some other cards hit) no longer takes the server down with it: the app falls back to CPU, and the startup error screen offers a Start on CPU button. A sidecar that failed to start is now forgotten so a retry starts cleanly. ([#1463](https://github.com/jamiepine/voicebox/issues/1463), [#1465](https://github.com/jamiepine/voicebox/pull/1465))
- **Startup reports confirmed port conflicts without waiting.** If `/health` identifies the listener on Voicebox's port as something other than Voicebox, the startup screen shows a port-conflict error instead of polling for two minutes. If the probe gets no decisive answer, Voicebox keeps polling so a slow server, such as a starting Docker container, has time to come up. ([#1412](https://github.com/jamiepine/voicebox/pull/1412))
- **OmniVoice loads on transformers 4.57.** Models that use transformers 5.x's `rope_parameters` now get their RoPE settings promoted on 4.57.x, and the model is only published after the repair. Thanks to Som Samantray. ([#1421](https://github.com/jamiepine/voicebox/pull/1421))

_Voicebox is free and open source, built with [Capy](https://capy.ai?utm_source=voicebox&utm_medium=changelog&utm_campaign=built-with-capy)._

## [0.7.3] - 2026-12-05

Seven fixes for problems reported against 0.7.2, led by MP3 export on Linux: it no longer fails with "GLIBC_2.42 not found" on distros with an older glibc. The rest: LuxTTS generates on NVIDIA GPUs again after a CPU session, model download errors say why Hugging Face couldn't be reached, RX 5000-series (RDNA 1) GPUs fall back to CPU instead of crashing the ROCm backend, the app no longer risks crashing at launch when a server is already running, builds no longer pull in an OpenTelemetry release that breaks fastapi, and first-run setup no longer reports some Macs as offline.

### Fixes

- **MP3 export works with the system ffmpeg on Linux.** Voicebox ran `/usr/bin/ffmpeg` with its own bundled libraries on the library path, so on Linux Mint 22 and other distros with an older glibc, ffmpeg failed with "GLIBC_2.42 not found". ffmpeg now runs with your system's libraries. This also fixes mp3, aac and opus from the OpenAI-compatible speech endpoint. Thanks to @epchile1 for the report. ([#1400](https://github.com/jamiepine/voicebox/issues/1400), [#1405](https://github.com/jamiepine/voicebox/pull/1405))
- **LuxTTS generates on NVIDIA GPUs again after a CPU session.** A voice prompt prepared while LuxTTS ran on the CPU was reused with its CPU data once the model loaded on the GPU, and generation failed with "Expected all tensors to be on the same device". LuxTTS now moves the prompt to the GPU first. Thanks to @notanewbie for the report. ([#1403](https://github.com/jamiepine/voicebox/issues/1403), [#1404](https://github.com/jamiepine/voicebox/pull/1404))
- **Model download errors say why Hugging Face couldn't be reached.** "We couldn't connect to huggingface.co" now ends with the underlying cause (connection refused, proxy, TLS or timeout errors, or offline mode). When a model that looked downloaded fails and Voicebox retries online, you see the online attempt's error instead of the offline one. Thanks to @rocdrive1 for the report. ([#1379](https://github.com/jamiepine/voicebox/issues/1379), [#1406](https://github.com/jamiepine/voicebox/pull/1406))
- **RX 5000-series (RDNA 1) GPUs run on CPU instead of crashing the ROCm backend.** Voicebox no longer forces `HSA_OVERRIDE_GFX_VERSION=10.3.0` on RDNA 1 cards or on machines with an RDNA 3/4 GPU. The GPU self-test now checks the card against the ROCm build's supported list before running anything on it, so an unsupported AMD GPU falls back to CPU with a clear message instead of a memory-access crash. The GPU docs say RDNA 1 is unsupported. Thanks to @5y3b for the report. ([#1398](https://github.com/jamiepine/voicebox/issues/1398), [#1123](https://github.com/jamiepine/voicebox/issues/1123), [#1407](https://github.com/jamiepine/voicebox/pull/1407))
- **Fewer surprises when a server is already running at startup.** Checking whether an external server is a Voicebox server can no longer crash the app on launch (the same fix covers stopping the server on Windows). When a server from another version is found, Voicebox stops it only if its program is named like one of Voicebox's own servers (`voicebox-server`, `voicebox-server-cuda` or `voicebox-server-rocm`); any other server is reused only if its health check answers like a Voicebox server, and otherwise startup reports the port as in use. ([#1408](https://github.com/jamiepine/voicebox/pull/1408))
- **Builds no longer pick up the OpenTelemetry release that breaks the server.** `opentelemetry-api` 1.46.0 broke fastapi 0.165's telemetry (`get_logger() takes 1 positional argument but 3 were given`), so the backend requirements now pin it below 1.46. ([#1401](https://github.com/jamiepine/voicebox/pull/1401))
- **First-run setup no longer says "Can't reach huggingface.co" on a working connection.** The bundled OpenSSL looked for CA certificates at the build machine's path, which doesn't exist on most Macs, so the setup check failed with `CERTIFICATE_VERIFY_FAILED` and disabled the starter voices. Frozen builds now use the CA bundle that ships with the server, unless you set `SSL_CERT_FILE` or `SSL_CERT_DIR` yourself. Thanks to @momysnow for the fix. ([#1418](https://github.com/jamiepine/voicebox/issues/1418), [#1420](https://github.com/jamiepine/voicebox/pull/1420))

_Voicebox is free and open source, built with [Capy](https://capy.ai?utm_source=voicebox&utm_medium=changelog&utm_campaign=built-with-capy)._

## [0.7.2] - 2026-12-04

Two fixes lead this patch. MCP tools no longer fail with "Error -3 while decompressing data" after an update when "Keep server running on close" is on, and Kokoro runs on the GPU again on the Linux CUDA backend. The rest is small: Windows machines whose driver reports AMD under its long name now get the ROCm download, 4 GB GPUs start on Qwen 0.6B, Intel Arc is detected with current PyTorch, the Linux dictate pill paints fully again, and every installer and backend archive now carries the GPL-3.0 text and a source offer.

### Fixes

- **MCP tools work again after an update when the server was kept running.** With "Keep server running on close" on, the server from the previous version stayed up through the update and the new app kept using it. Its program files had been replaced underneath it, so the first MCP tool call failed with "Error -3 while decompressing data: incorrect header check" and restarting Voicebox didn't clear it. The app now checks the running server's version at startup and replaces a server from another version. Thanks to @OK100000 for the report. ([#1392](https://github.com/jamiepine/voicebox/issues/1392), [#1394](https://github.com/jamiepine/voicebox/pull/1394))
- **The Linux CUDA backend can run Kokoro again.** The 0.7.x Linux CUDA backend shipped without `libnvrtc-builtins.so.12.8`, so Kokoro, and any other op that PyTorch compiles at runtime, failed with "failed to open libnvrtc-builtins.so.12.8". The library now ships in the CUDA server download, so existing installs pick it up with the update. ([#1377](https://github.com/jamiepine/voicebox/issues/1377), [#1396](https://github.com/jamiepine/voicebox/pull/1396))
- **The ROCm download appears for more AMD GPUs on Windows.** Windows only offered the ROCm backend when the driver reported its maker as "AMD". Many drivers report "Advanced Micro Devices, Inc.", and those systems (for example an RX 9070 XT) now see it in Settings → GPU. Thanks to @Ha1baraA11 for the report and the fix. ([#1380](https://github.com/jamiepine/voicebox/issues/1380), [#1381](https://github.com/jamiepine/voicebox/pull/1381), [#1393](https://github.com/jamiepine/voicebox/pull/1393))
- **4 GB GPUs start on Qwen 0.6B.** On an NVIDIA or AMD GPU with less than about 5.5 GB of memory, Generate defaults Qwen to 0.6B, and the model picker marks the 1.7B models with "Needs about 6 GB of GPU memory; this GPU has 3.7 GB" before you load one. If you pick 1.7B, it stays picked. ([#1358](https://github.com/jamiepine/voicebox/issues/1358), [#1395](https://github.com/jamiepine/voicebox/pull/1395))
- **Intel Arc is detected with current PyTorch, and the docs say where it works.** Voicebox only looked for an Intel GPU if Intel Extension for PyTorch (IPEX) was installed, so a from-source install with PyTorch's built-in XPU support (2.5 and newer; Voicebox needs 2.10 or newer) never saw the card and ran on CPU. IPEX is now optional. The README and GPU docs also said Arc and DirectML worked with the standard install; the installers ship CPU, CUDA and Linux ROCm builds only, so on Arc or DirectML hardware Voicebox runs on the CPU unless you run from source with an XPU build of PyTorch (or the `torch-directml` package). Thanks to the reporter of [#1369](https://github.com/jamiepine/voicebox/issues/1369).
- **The dictate pill paints fully on Linux again.** With WebKitGTK 2.54 and the shared-memory renderer that Voicebox uses by default on Linux, the transparent pill showed only its animated bars and, now and then, the timer. The capsule, status dot and "Speaking" or "Recording" label never appeared. WebKit was repainting only the parts of the window that changed each frame and clearing the rest. The pill now runs an invisible animation that makes WebKit repaint the whole window each frame. The renderer defaults stay as they are, so the 0.7.0 fixes for NVIDIA and Fedora still apply. Thanks to @MAST1999 for the report and the diagnosis. ([#1365](https://github.com/jamiepine/voicebox/issues/1365), [#1368](https://github.com/jamiepine/voicebox/pull/1368))

### Licensing

- **GPL-3.0 notices and a source offer now ship with every installer.** The desktop installers and server archives bundle GPL-3.0 components (pedalboard, espeak-ng, phonemizer-fork, pykakasi, piper_phonemize), so the binaries are distributed under GPL-3.0 while the source stays MIT. Every installer and CUDA/ROCm backend archive carries the GPL-3.0 text, `THIRD_PARTY_NOTICES.md` and a source offer, Settings > About shows them, and each release attaches the exact source of the GPL-3.0 components as `gpl-sources-*.tar.gz`. (FAN-16470; [#1382](https://github.com/jamiepine/voicebox/pull/1382))

_Voicebox is free and open source, built with [Capy](https://capy.ai?utm_source=voicebox&utm_medium=changelog&utm_campaign=built-with-capy)._

## [0.7.1] - 2026-12-02

Long transcriptions come first: on Apple Silicon, audio over about 30 seconds no longer loops or ends in garbage or the wrong script, and it transcribes faster, up to about 12x on the worst files. The rest of the release is about the first five minutes. A fresh install opens a four-step setup that checks your machine, downloads a starter voice and plays a welcome line, and every page now says whether Speech, Dictation, Transcription and Writing help can run and offers a one-click fix when they can't. Generate also stops starting multi-GB model downloads silently. The Linux download links and install docs now match the AppImage and deb that shipped in 0.7.0, and the web bundle and desktop app pick up patched dependencies for several security advisories. Windows builds also load soxr again, which fixes the "DLL load failed while importing soxr_ext" error that broke Qwen downloads and adding voice samples. On Linux, the AppImage plays audio again and no longer freezes on Fedora.

### Transcription

- **Long transcriptions on Apple Silicon no longer loop or end in garbage, and they're faster.** On Apple Silicon, where Whisper runs on MLX, audio longer than about 30 seconds could end in a repeating loop ("I know. I know. I know..." dozens of times), random text, or text in the wrong script. Whisper decodes in 30-second windows, and the MLX path fed each window the text of the one before it, so the short, silence-padded last window was primed to repeat it, and the temperature fallback then climbed until it produced garbage. The MLX path now decodes each window on its own. The PyTorch path (Windows, Linux, Intel Macs) wasn't affected; it now pins the same setting as a guard. Turbo stays the default model; in testing on real voice memos every loop was gone and the worst files transcribed up to about 12x faster. Thanks to Jamie for the investigation that found the cause. (FAN-15784; [#1350](https://github.com/jamiepine/voicebox/pull/1350))
- Some transcripts on Apple Silicon may now come back lowercase and without periods, a known side effect of decoding each window on its own.

### Fixes

- **Windows builds load soxr again.** v0.7.0's frozen Windows backend (CPU, CUDA and ROCm) failed with `DLL load failed while importing soxr_ext`, which broke Qwen model downloads and loads and adding voice samples. The wheel keeps soxr's DLL in a sibling `soxr.libs` directory that PyInstaller did not collect; a new `pyi_hooks/hook-soxr.py` bundles it, the same way `hook-onnx.py` already does for `onnx.libs`. — @Ha1baraA11 ([#1355](https://github.com/jamiepine/voicebox/pull/1355), [#1352](https://github.com/jamiepine/voicebox/issues/1352), [#1353](https://github.com/jamiepine/voicebox/issues/1353), [#1354](https://github.com/jamiepine/voicebox/issues/1354), [#1360](https://github.com/jamiepine/voicebox/issues/1360))
- **Out-of-memory failures on small GPUs now say what to do.** When a generation runs out of GPU memory, for example loading Qwen 1.7B on a 4 GB card, the failed generation now suggests the 0.6B model (or a smaller model, closing other GPU apps, or CPU mode) instead of only showing the raw CUDA error. Thanks to @epsteinchile for the report. ([#1358](https://github.com/jamiepine/voicebox/issues/1358), [#1361](https://github.com/jamiepine/voicebox/pull/1361))
- **The Linux AppImage no longer freezes on Fedora and plays audio.** 0.7.0's AppImage bundled GStreamer without any of its plugins and told it to look only inside the AppImage, so on every distribution WebKit logged "GStreamer element autoaudiosink not found" when the app started and played nothing. On Fedora 44 the window then stopped updating on its loading spinner. The AppImage now bundles the GStreamer plugins that match its own GStreamer (playback and decoding, PulseAudio/PipeWire and ALSA output, Opus/WebM recording), and the release build fails if they go missing. With NVIDIA's proprietary driver loaded, the app also turns off WebKit's accelerated compositing, which the reporter needed on KDE Wayland. Thanks to @elmonster213 for the report. ([#1359](https://github.com/jamiepine/voicebox/issues/1359), [#1364](https://github.com/jamiepine/voicebox/pull/1364))

### Documentation

- **Linux download links point at the AppImage and deb.** The README download table, the docs home and Installation now link Linux users to the latest release's `Voicebox_<version>_amd64.AppImage` and `.deb`, with install steps (both update from inside the app; a deb update asks for your password through `pkexec`), instead of saying Linux builds are coming soon. The GPU page says the Linux CUDA and ROCm backends download from Settings → GPU. The Linux data folder is corrected to `~/.local/share/sh.voicebox.app/`. Building from source is still linked. ([#1344](https://github.com/jamiepine/voicebox/pull/1344)), ([#1345](https://github.com/jamiepine/voicebox/pull/1345))

### First run

- **First-run setup that ends with a voice you can hear.** A fresh install opens a four-step setup before the main window: Check (system, memory, free disk, model folder, GPU or CPU, model host reachability, with Re-check), Starter voice (Light = Kokoro 82M, Balanced = Qwen CustomVoice 0.6B, Best = Qwen CustomVoice 1.7B, preselected from the check, each with sizes and licence badges and one Download button with %, MB, MB/s, ETA and Cancel), Privacy, and Try it, which renders a welcome line with the starter voice and plays it as soon as it's ready. On a CPU-only machine first audio takes three clicks, and every starter model is commercially licensed. Every step can be skipped; download failures show the error with Retry, Change folder and Open logs; tiers that don't fit the disk or need a download while offline are disabled with the reason. Installs that already have voices, generations or captures never see it, and Settings → General → Run setup again reopens it. The GPU row uses the accelerator self-test when the server has it. Backed by `GET /setup/status`, `GET /setup/check`, `POST /setup/starter-profile` and `POST /setup/complete`. ([#1336](https://github.com/jamiepine/voicebox/pull/1336))

### Engine readiness

- **Every capability says whether it can run, and how to fix it if not.** Speech, Dictation, Transcription and Writing help each report one state (ready, not downloaded, downloading, loading, needs setup or error) from the new `GET /system/readiness`. A banner at the top of the Generate, Stories and Captures pages names what's missing ("Speech isn't ready: Kokoro 82M isn't downloaded (350 MB)") with **Download** and **Choose another**. It turns into inline progress while the model downloads and disappears when the model is ready. A status dot on the rail opens a list of every capability and its model, and a row opens the page that fixes it. Generate and Dictate stay visible but disabled, with the reason as their tooltip. Generate no longer starts a multi-GB download silently: the app sends `require_downloaded` and the server answers `409` instead of fetching. Deleting a model refreshes readiness at once. When the backend can't be reached, every page shows "The Voicebox engine isn't running" with **Retry** and **Open logs**. (FAN-15434; [#1335](https://github.com/jamiepine/voicebox/pull/1335))

### Security

- **Patched `seroval` and other dependencies with security advisories.** The web bundle now ships `seroval` 1.8.3, replacing 1.5.3 (GHSA-p6vx-979v-rg4c and four more), and the desktop app's Rust dependencies (OpenSSL, rustls, quinn-proto, h2, quick-xml, bytes, cookie, url) move to patched versions. (FAN-15765, #1349)

_Voicebox is free and open source, built with [Capy](https://capy.ai?utm_source=voicebox&utm_medium=changelog&utm_campaign=built-with-capy)._

## [0.7.0] - 2026-11-30

**The reach release.** 0.6 made Voicebox hold up; 0.7 takes it further out. You can now describe a voice in words and get a profile back, try OmniVoice's zero-shot cloning and attribute-based design across 23 languages, point any OpenAI client at Voicebox for speech, voices and transcription by changing one base URL, and give any MCP-aware agent eleven tools that can find, design and clone voices as well as speak. Dictation refinement and personalities can go to the LLM server of your choice, Linux gets a desktop app (AppImage and deb) and the CUDA and ROCm backends run natively there, and stories export as chaptered M4B audiobooks. Every model now shows its licence, and the interface speaks Bengali and Vietnamese.

Most of this is opt-in: nothing changes for an existing setup until you use it. Two changes apply on their own. Voicebox now tests each GPU at startup and loads engines on CPU instead of crashing when one is unusable, and text that agents send to `/speak`, MCP `voicebox_speak` or `/v1/audio/speech` has its markdown turned into speakable text first.

Underneath, the local API is harder to reach from places it shouldn't be. Requests that arrive over loopback must name a loopback host, browser requests must come from an allowed origin, every response carries `nosniff`, and API keys, tokens and credentials in URLs are scrubbed from every log line and error. Most setups notice nothing, but if you reach Voicebox through a reverse proxy, a LAN hostname or a Docker port mapping, read the Security section before you upgrade. 0.7 is also the last release with an Intel macOS build.

### Linux desktop app

- **Linux desktop app: AppImage and deb.** Releases now include `Voicebox_<version>_amd64.AppImage` and `Voicebox_<version>_amd64.deb` for x86_64. Both bundle the CPU server, and the CUDA and ROCm backends download from Settings → GPU as on Windows. They are built on Ubuntu 22.04, so they run on glibc 2.35 and newer, including Fedora 43 and Arch. The AppImage updates itself through the in-app updater. A deb install updates from inside the app too; it installs the new `.deb` with `dpkg`, asking for your password through `pkexec`. The AppImage uses the system's libwayland instead of bundling Ubuntu's, because the bundled copy made WebKit abort with `EGL_BAD_PARAMETER` on current distributions. The deb depends on `libasound2` and `libssl3`. The window uses WebKitGTK's shared-memory renderer unless `WEBKIT_DISABLE_DMABUF_RENDERER` is already set, because the DMA-BUF renderer shows a blank or frozen window under NVIDIA's proprietary driver and on machines without GPU acceleration. Builds on [#1172](https://github.com/jamiepine/voicebox/pull/1172).
- **Why Linux release builds used to hang.** The rpm target hashed the whole remaining sidecar on every partial write. Packing the 750 MB server therefore took over an hour, and the March and April 2026 Linux jobs stalled in the bundle step. The Linux job builds no rpm, downloads every AppImage tool with a timeout before it bundles, and gives every step its own timeout. It also clears the executable-stack flag on the libraries the server bundles, because glibc 2.41 and newer refuse to load a library that asks for one.

### Voice design

- **Design a voice from a written description.** The profile form gains a third source, "Describe a voice", next to clone-from-audio and built-in voice: write the voice you want ("a warm, gravelly older man with a slow Scottish lilt") and the profile is created as a `designed` voice backed by the new `qwen_voice_design` engine (Qwen3-TTS-12Hz-1.7B-VoiceDesign, 10 languages, local, Apache-2.0 weights). Designed profiles work everywhere a profile does: `/generate`, `/speak`, MCP `voicebox_speak`, stories, and dictation TTS. A per-generation instruct layers onto the description instead of replacing it. — @Lvigentini ([#1012](https://github.com/jamiepine/voicebox/pull/1012))
- **Edits to a designed voice's description are saved.** `PUT /profiles/{id}` used to validate against the stored `design_prompt` and return 200 with the old text. It now saves the supplied description after the same validation, rejects a blank one with 400, and keeps the stored value when the field is omitted. The profile edit form now shows a designed voice's description in an editable field and saves it, instead of displaying it read-only. — @zhangkom ([#1268](https://github.com/jamiepine/voicebox/pull/1268); fixes [#1262](https://github.com/jamiepine/voicebox/issues/1262))

### OmniVoice (non-commercial)

- **OmniVoice TTS engine (non-commercial).** Adds k2-fsa/OmniVoice as an opt-in engine: zero-shot cloning and attribute-based voice design (gender, age, pitch, accent) across the 23 languages Voicebox already lists, 24 kHz output. Its `HiggsAudioV2` codec only exists in transformers 5.x, so the modelling code is vendored under `backend/vendor/` and grafted onto the pinned 4.57 at load time; `omnivoice` installs `--no-deps` like Chatterbox and TADA. The weights are CC-BY-NC, so the engine is labelled non-commercial in the engine picker and model manager and is never a default. — @pippo73 ([#1062](https://github.com/jamiepine/voicebox/pull/1062); fixes [#380](https://github.com/jamiepine/voicebox/issues/380), [#517](https://github.com/jamiepine/voicebox/issues/517), [#791](https://github.com/jamiepine/voicebox/issues/791))

### OpenAI-compatible API

- **OpenAI-compatible text-to-speech API.** `POST /v1/audio/speech` and `GET /v1/models` accept OpenAI's request shape, so the official `openai` SDKs, Open WebUI, Home Assistant and any other OpenAI TTS client become a local, offline TTS by changing only the base URL. `voice` is a Voicebox profile (name or id, falling back to the per-client binding and default voice like `/speak`); `model` is a Voicebox engine or model variant, with `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` accepted as aliases for the profile's configured engine; `response_format` supports `wav`, `mp3`, `flac`, `opus`, `pcm` and (with ffmpeg) `aac`; `speed` is a pitch-preserving time stretch; `instructions` feeds the engine's instruct prompt. Errors use OpenAI's `{"error": {...}}` body, and the endpoint is documented on the MCP Server page. — @neuron-tech-ai ([#1170](https://github.com/jamiepine/voicebox/pull/1170), from [#656](https://github.com/jamiepine/voicebox/pull/656); fixes [#10](https://github.com/jamiepine/voicebox/issues/10))
- **OpenAI-compatible voices, transcriptions and capability discovery.** `GET /v1/audio/voices` lists saved voice profiles and every built-in preset voice, and each returned id works as `voice` in `POST /v1/audio/speech`, which now also accepts presets as `<engine>:<voice_id>` (`kokoro:af_heart`). `POST /v1/audio/transcriptions` follows OpenAI's multipart contract on the local Whisper (`whisper-1` or a size such as `turbo`; `json`, `text`, `srt`, `vtt` and `verbose_json`), so the official `openai` SDK transcribes without code changes. `GET /.well-known/voicebox` returns a capability document with the `/v1` endpoints, the MCP URL, the auth mode and the supported formats. Every error under `/v1`, including unknown paths, wrong methods and Host/Origin rejections, now uses OpenAI's `{"error": {...}}` body, and the messages name the valid choices.

### Agents and MCP

- **Seven new MCP tools and a history resource.** Agents can now list every usable voice (`voicebox_list_voices`) and language (`voicebox_list_languages`), check readiness (`voicebox_health`, with version, device and TTS/STT/LLM readiness plus a hint for what to download) and read the capability document (`voicebox_capabilities`). They can also preview how a description is read (`voicebox_describe_voice`) and create voices from a description (`voicebox_design_voice`) or a reference clip (`voicebox_clone_voice`; Whisper fills in the transcript when `ref_text` is omitted). The `history://recent` resource returns the last 20 generations. The new tools return OpenAI-style error JSON with the same codes as the `/v1` routes; the original four tools are unchanged.
- **Agent speech skips the markdown.** `POST /speak`, the MCP `voicebox_speak` tool and the OpenAI-compatible `POST /v1/audio/speech` now turn markdown into speakable text before synthesis: emphasis, inline-code backticks, heading and list markers, blockquotes and HTML tags are removed, links and images read as their text, bare URLs read as their host, table rows become sentences and fenced code blocks are skipped. Plain text passes through unchanged apart from whitespace, and `POST /generate` from the app is untouched.
- **The MCP stdio shim reconnects after the Voicebox server restarts.** `voicebox-mcp` kept its first MCP session id forever, so once the server restarted every call failed with `Session not found` until the MCP client was restarted too. On a 404 for an unknown session, or a connection error, the shim now opens a new session by replaying the client's `initialize` handshake (its response is not passed on), then retries the request once; if that retry fails too, the client gets one JSON-RPC error for that request.

### Bring your own LLM

- **Bring your own LLM for refinement and personalities.** Settings → Captures → Refinement gains a *Custom LLM endpoint (advanced)* section: point it at any server that speaks OpenAI's `/v1/chat/completions` (llama.cpp, vLLM, LM Studio, LocalAI, Ollama's OpenAI shim, OpenRouter, or OpenAI itself) with a model name and an optional API key, and dictation refinement and personality compose/rewrite go there instead of the bundled Qwen3. Leave the endpoint blank and nothing changes. The key is write-only: the settings API reports only whether one is stored. The dictation readiness checklist treats a configured endpoint as ready, the Models page keeps managing the on-device Qwen regardless, and a failing endpoint surfaces as a clear error naming the URL and status. — @ext-sakamoro ([#947](https://github.com/jamiepine/voicebox/pull/947))

### Native Linux GPU

- **Installing the CUDA or ROCm backend on Linux downloads a native Linux binary.** The GPU server release assets are now platform-qualified (`voicebox-server-{cuda,rocm}-<platform>.tar.gz`, `{cuda,rocm}-libs-<platform>-<version>.tar.gz`) and a `build-gpu-linux` release job builds the Linux CUDA and ROCm bundles alongside the Windows ones, so Linux no longer fetches a Windows `.exe` and silently falls back to CPU. The ROCm download is offered on Linux hosts with an AMD ROCm driver (`/dev/kfd`), and the CUDA download gate from 0.6 now refuses only platforms without a published asset (macOS, Linux arm64). — @1337hero, @smendola ([#851](https://github.com/jamiepine/voicebox/pull/851), [#561](https://github.com/jamiepine/voicebox/pull/561); fixes [#767](https://github.com/jamiepine/voicebox/issues/767))
- **GPU libraries over 2 GiB are published in parts.** GitHub rejects release assets of 2 GiB or more, and the Linux CUDA libs (2.6 GiB) and ROCm libs (5.1 GiB) archives are larger than that, so the release could not publish them and the Linux GPU download had nothing to fetch ([#1312](https://github.com/jamiepine/voicebox/issues/1312)). The packaging scripts now split any archive over 1900 MiB into `<archive>.part001`, `.part002`, …, and the CUDA and ROCm downloaders join the parts in order before they check the whole archive's `.sha256`. Releases without parts download as before.

### GPU self-test

- **GPU self-test with automatic CPU fallback.** At startup Voicebox now tests each GPU it can see (CUDA, ROCm, Intel XPU, DirectML, Apple MPS or MLX): it checks the compute capability against the arch list the installed build was compiled for, reads bf16 support and free VRAM, and runs a tiny matmul under a 30-second timeout. A GPU that fails (no driver, an unsupported architecture, out of memory on the probe, a kernel error, a wrong result, or a hang) is skipped and engines load on CPU instead of crashing at generation time. The result, with a plain reason and a suggested fix, is in `/health` (`accelerator`), `GET /system/accelerator` and `POST /system/accelerator/self-test`, and Settings → GPU shows it on one line. Force a device with `VOICEBOX_DEVICE=auto|cpu|cuda|xpu|directml|mps|mlx` or the new `device_preference` generation setting; `VOICEBOX_FORCE_CPU=1` still wins over both. (FAN-5205)
- **`/health` answers while the GPU self-test is running.** It returns at once with `accelerator.status: "pending"` and names the detected GPU instead of waiting for the probe; MCP `voicebox_health` does the same. It no longer runs on the event loop.
- **Choosing CPU in the device setting takes effect at once.** The server reports CPU, the GPU page's Active badge turns off, and loaded models are unloaded as soon as no request is using them, so the next load runs on CPU and an in-flight generation or transcription finishes first.

### Audiobook export

- **Stories export as M4B audiobooks or MP3 with chapter markers, and single generations export as MP3.** `GET /stories/{id}/export-audio` takes `format=wav|m4b|mp3` and `chapters=none|auto`; `auto` writes one chapter per story item titled from its first sentence (CJK aware, multi-track items deduped), so the export navigates like a real audiobook in Apple Books and Plex. `GET /history/{id}/export-audio?format=mp3` transcodes a single generation. The Stories "Export Audio" button is now a WAV / MP3 / Audiobook (M4B) menu and the history row menu gains "Export Audio (MP3)". WAV stays the default everywhere, so existing callers get the same bytes. Encoding shells out to ffmpeg (Homebrew, MacPorts and WinGet paths are searched even when the sidecar's PATH is minimal; `VOICEBOX_FFMPEG_DIR` overrides) and a missing ffmpeg returns a 503 with install instructions instead of an empty download. — @suifeng156, @joneldiablo ([#787](https://github.com/jamiepine/voicebox/pull/787), MP3 export from [#1048](https://github.com/jamiepine/voicebox/pull/1048); addresses [#165](https://github.com/jamiepine/voicebox/issues/165), [#270](https://github.com/jamiepine/voicebox/issues/270))

### Model licences

- **Licence badges for every model.** The Models page, the model detail dialog and the engine picker show each model's weights licence (Apache-2.0, MIT, Llama-3.2, CC-BY-NC) as a badge, and non-commercial models such as OmniVoice get an amber "Non-commercial" badge. The licence comes from the backend model registry through `GET /models/status` (`licence`, `commercial_use`), and README gains a "Model licences" table that a test keeps in step with it.

### Languages

- **Bengali interface.** বাংলা is now in the language picker, with every interface string translated. — @youtsuhodev ([#1093](https://github.com/jamiepine/voicebox/pull/1093); fixes [#1089](https://github.com/jamiepine/voicebox/issues/1089))
- **Vietnamese interface.** Tiếng Việt is now in the language picker, with every interface string translated. — @nguyenquocanhz ([#1090](https://github.com/jamiepine/voicebox/pull/1090))

### Interface

- **Delete several generations at once.** A Select button above the history list turns on checkboxes; select rows one by one or with "Select all shown", then delete them together after one confirmation. Rows that are still generating can't be selected. — @mansoour ([#1244](https://github.com/jamiepine/voicebox/pull/1244); fixes [#534](https://github.com/jamiepine/voicebox/issues/534))
- **Waiting generations show their place in the queue.** Generations run one at a time; a waiting one now reads "Queued, 2 ahead" instead of "Generating...", and only the running one animates. `GET /history` and `GET /history/{id}` return the new `queue_position` field (0 while running), and the list refreshes every few seconds while anything is waiting. — @mansoour ([#1243](https://github.com/jamiepine/voicebox/pull/1243))
- **History shows how long each generation took.** Finished generations show the time next to their timestamp ("2:45 PM · took 1m 20s"), measured from leaving the queue to saved audio, including any model load. The new `generation_seconds` field is returned by `GET /history` and `GET /history/{id}`; generations made before this release show only the timestamp. — @mansoour ([#1242](https://github.com/jamiepine/voicebox/pull/1242))
- **The sidebar logo goes to the home page.** The Voicebox logo at the top of the sidebar looked clickable but did nothing; it is now a link to the Generate page, labelled for screen readers. — @mansoour ([#1241](https://github.com/jamiepine/voicebox/pull/1241))

### Security

- **API keys and tokens no longer reach the backend log.** Every log record, from Voicebox, uvicorn or any library, has OpenAI/Anthropic `sk-` keys, Google `AIza` keys, AWS access key ids, GitHub tokens, JWTs, Hugging Face `hf_` tokens and `Bearer` credentials replaced with `REDACTED` in the message, its arguments, exception tracebacks and stack traces, on top of the existing URL credential redaction.
- **Web pages can no longer drive the local API through DNS rebinding or cross-site requests.** A request that reaches the server over loopback must name `localhost`, `127.0.0.1` or `[::1]` (any port) as its `Host`, and a request carrying an `Origin` header must come from the desktop app, the Vite dev server, the server's own address, or `VOICEBOX_CORS_ORIGINS`. Anything else gets a `403` and a `Rejected ...` log line naming the `Host` or `Origin` that failed. `Origin: null` is rejected. Requests without `Origin` (curl, the `openai` SDK, MCP clients) are unaffected. ([#1284](https://github.com/jamiepine/voicebox/pull/1284))
- **Reverse-proxy, LAN and Docker users reached through a non-localhost hostname: set `VOICEBOX_ALLOWED_HOSTS`.** If you open Voicebox at a name such as `voicebox.example.com` or `voicebox.lan` and the request reaches the server over loopback (the usual case for nginx, Caddy or Traefik on the same machine with `proxy_set_header Host $host`), the server answers `403 Host '...' is not allowed` until you add that name: `VOICEBOX_ALLOWED_HOSTS=voicebox.example.com` (comma-separated). Once the variable is set, the `Host` check applies to every connection, not only loopback ones, so list every name and address you use, including a LAN IP. `*` turns the `Host` check off. Connections that arrive on a non-loopback address are accepted with any `Host` while the variable is unset, so plain LAN access by IP and the default Docker compose file keep working. A browser page served from a different origin than the API also needs that origin in `VOICEBOX_CORS_ORIGINS`. See Remote Mode → Host and Origin checks.
- **Every response carries `X-Content-Type-Options: nosniff`**, including the `403` from the checks above, so a browser never guesses a different content type for an API response or an uploaded file. ([#1284](https://github.com/jamiepine/voicebox/pull/1284))
- **Credentials in a custom LLM endpoint URL no longer reach logs or error messages.** A user:password in the endpoint URL is dropped, and secret-looking query parameters (`api_key`, `key`, `token`, `access_token`, `sig`, `signature`, `secret`, `password`, `X-Amz-Signature`/`X-Amz-Credential`/`X-Amz-Security-Token` and similar, any case) show as `REDACTED`, in the backend log, in the error the settings UI and dictation pill display, and in URLs that an httpx error or the endpoint's error body echoes back. The request itself still goes to the full URL. ([#1282](https://github.com/jamiepine/voicebox/pull/1282))
- **Avatar uploads are capped at 10 MB and limited to image extensions.** `POST /profiles/{id}/avatar` read the whole upload into memory with no size check; it now streams the file in 1 MB chunks and returns a `413` past 10 MB, the same way sample uploads enforce their 50 MB cap, and rejects non-image extensions such as `.php` or `.exe` with a `400` before reading. — @neuron-tech-ai ([#658](https://github.com/jamiepine/voicebox/pull/658))

### macOS

- **0.7 is the last release with an Intel macOS build.** Later releases ship for Apple Silicon only. Intel Macs stay on PyTorch 2.2.2, the last x86_64 macOS wheel PyTorch published, so the CVE-2026-24747 caveat still applies there: only load models from sources you trust. Apple Silicon is on PyTorch 2.10 or newer and is not affected. ([CVE-2026-24747](https://nvd.nist.gov/vuln/detail/CVE-2026-24747))
- **OmniVoice is disabled on Intel Macs.** Its bundled Higgs Audio V2 codec needs PyTorch 2.5 or newer, which Intel Macs can't install. On Intel macOS, `/models/status` reports OmniVoice with `available: false` and an `unavailable_reason`, and generating with, loading or downloading OmniVoice returns a 400 with that reason instead of starting a download that can't load. The engine picker, the profile default-engine picker and the Models page show OmniVoice greyed out with the reason. Apple Silicon, Windows and Linux are unchanged. ([#1283](https://github.com/jamiepine/voicebox/pull/1283))

### Generation and playback fixes

- **A 30-second voice sample is no longer rejected as too long.** Decoders and the WebM-to-WAV conversion can report a clip trimmed or recorded to exactly 30 s as slightly longer, and the strict `> 30` check then showed "0:30 is too long, max 0:30". The profile form and `validate_and_load_reference_audio` now accept up to 30.5 s, and the error shows one decimal place ("Audio is too long (30.8 s). Maximum duration is 30 s."), translated in all 9 locales. The limit, tolerance and recorder auto-stop now come from one shared constant on each side.
- **Long pauses no longer cut off the rest of a generation.** `trim_tts_output` cut Chatterbox output at the first internal silence over one second and discarded everything after it, so an expressive pause or a `[sigh]` could drop most of a line from a generation that still reported success. A long pause is now cut only when less than 1.5 seconds of speech follows it, so short hallucinated noise tails are still removed. — @Ha1baraA11 ([#1184](https://github.com/jamiepine/voicebox/pull/1184); fixes [#1108](https://github.com/jamiepine/voicebox/issues/1108))
- **The audio player no longer shows "Failed to load audio" over a clip that is playing.** Starting a new load aborts the previous one, and that abort reached the earlier load's error handler after the new clip had started, so clicking a second clip before the first finished loading, or a generation auto-playing while another clip loaded, showed "signal is aborted without reason". Each load now carries an id: errors from a superseded load and `AbortError` rejections are ignored, and a real failure of the current clip is still reported. — @mansoour ([#1238](https://github.com/jamiepine/voicebox/pull/1238))
- **Chatterbox Multilingual chunks long non-Latin text by UTF-8 bytes.** Long-text chunking counted characters, so Hindi, Arabic and other non-Latin scripts produced chunks far larger than the engine handles, and sentence splitting only recognised `.!?` and CJK punctuation. Chatterbox now measures `max_chunk_chars` in UTF-8 bytes (other engines keep counting characters), sentence boundaries include the Devanagari danda and Arabic and full-width marks, bracket tags stay whole when a chunk is hard-cut, and queued, sync and streaming generation all use the same engine-aware chunker. — @ousamabenyounes ([#1082](https://github.com/jamiepine/voicebox/pull/1082); fixes [#1066](https://github.com/jamiepine/voicebox/issues/1066))
- **Generate is disabled when the selected voice profile can't be used with the selected model.** The profile list greys out incompatible voices, but a profile picked earlier stayed selected after a model switch (for example a Kokoro preset voice with TADA chosen), and generating then failed on the server. The button and Enter-to-submit are now blocked in that state, and the tooltip reads "This voice profile can't be used with the selected model", translated in all 9 locales. — @procdeveloper ([#1248](https://github.com/jamiepine/voicebox/pull/1248))
- **Generate works while the computer is offline.** TanStack Query pauses requests while the browser reports offline, so with Wi-Fi off Generate spun forever and `POST /generate` was sent only once the network came back, although the backend is a local sidecar. Queries and mutations now use `networkMode: 'always'`, and the desktop and web entry points use the app's single shared `QueryClient`, so changing the server URL now invalidates the client that renders. In remote-server mode, a request made while the browser reports offline now fails fast with an error instead of pausing until the network returns. — @vincentfranstyo ([#1208](https://github.com/jamiepine/voicebox/pull/1208); fixes [#1085](https://github.com/jamiepine/voicebox/issues/1085))
- **LuxTTS explains when the text is too short.** A short input such as "This is a test" gives fewer feature frames than the Vocos vocoder's kernel, and the generation failed with torch's raw `Kernel size can't be greater than actual input size` error. LuxTTS now reports "Text is too short for LuxTTS. Try a longer sentence or another engine." and passes every other error through unchanged. — @vincentfranstyo ([#1199](https://github.com/jamiepine/voicebox/pull/1199); fixes [#1046](https://github.com/jamiepine/voicebox/issues/1046))
- **Japanese Chatterbox generation works in packaged builds.** The bundled server now collects `pykakasi` and its dictionary data (`--collect-all pykakasi` in `build_binary.py` and the committed `voicebox-server.spec`), so Japanese text no longer fails on missing pykakasi files in the frozen binary. — @stein3 ([#1228](https://github.com/jamiepine/voicebox/pull/1228); fixes [#922](https://github.com/jamiepine/voicebox/issues/922))

### Dictation, captures and agent fixes

- **The MCP stdio shim keeps non-ASCII text intact on Windows.** `voicebox-mcp` read and wrote JSON-RPC through the Windows ANSI code page, so `ação` sent by a stdio MCP client was stored and spoken as `aÃ§Ã£o`. The shim now switches stdin and stdout to UTF-8 before it reads the first message; the PyInstaller build ignores `PYTHONUTF8`, so this had to happen in code. — @Ha1baraA11 ([#1223](https://github.com/jamiepine/voicebox/pull/1223); fixes [#1221](https://github.com/jamiepine/voicebox/issues/1221))
- **The Claude Code command in Settings → MCP works.** `claude mcp add` takes the server URL as a positional argument and rejects `--url`, so the copied command failed with `unknown option '--url'`. The Settings → MCP snippet, the README, the MCP server README and the MCP setup guide now use `claude mcp add --transport http voicebox <url> --header "X-Voicebox-Client-Id: claude-code"`. — @David-the-happy-piglet ([#1246](https://github.com/jamiepine/voicebox/pull/1246); fixes [#1236](https://github.com/jamiepine/voicebox/issues/1236))
- **Speak-in-character and compose use the refinement model size you selected.** `/generate` with `personality` and `/profiles/{id}/compose` called the personality LLM without a model size, so it fell back to whichever Qwen3 size was last loaded (usually 0.6B) instead of the one chosen in Settings. Both now read `capture_settings.llm_model`, the same way capture refinement already does. — @singlaamitesh ([#830](https://github.com/jamiepine/voicebox/pull/830); fixes [#711](https://github.com/jamiepine/voicebox/issues/711))
- **Generations from MCP and `POST /speak` no longer autoplay in the main window.** `generate_speech` stored every generation as `manual`, so the app's check that leaves agent speech to the floating pill never matched and the main window played it too, even with autoplay off. MCP `voicebox_speak` and `POST /speak` now record `mcp` and `rest` as the generation's source, speak-in-character keeps that source instead of replacing it with `personality_speak`, and the source is no longer a field clients can set on `/generate`. — @depopry ([#637](https://github.com/jamiepine/voicebox/pull/637); fixes [#635](https://github.com/jamiepine/voicebox/issues/635))
- **Uploaded audio files show their real decode error.** Any "could not decode" or "empty or corrupt" error from a capture upload was shown as "Recording too short", even for an uploaded file in a format the server couldn't read. That notice now applies only to dictation recordings; file and recording uploads show the server's actual message. — @FelixKruger ([#1219](https://github.com/jamiepine/voicebox/pull/1219))
- **Capture retranscribe accepts every profile language.** `CaptureRetranscribeRequest.language` still used the original ten-language pattern, so `POST /captures/{id}/retranscribe` returned a `422` for Polish and the other languages added since, even though profiles, generation and Whisper handle them. It now shares the 23-language pattern used by profiles and `/generate`, and so does the unused `TranscriptionRequest` model. — @vincentfranstyo ([#1198](https://github.com/jamiepine/voicebox/pull/1198); fixes [#1095](https://github.com/jamiepine/voicebox/issues/1095))

### Server and model fixes

- **Unknown API paths return 404 instead of the web app.** When the server also serves the built frontend (Docker and web deployments), its catch-all returned `index.html` with a `200` for any path that wasn't a route, so a client calling something like `GET /generations/<id>/audio` got HTML and no error. The catch-all now serves the app only when the request's `Accept` header includes `text/html`, as a browser opening a page does; every other request gets FastAPI's usual `404 {"detail": "Not Found"}`. Real routes and static files are unchanged. — @sundarshahi ([#1234](https://github.com/jamiepine/voicebox/pull/1234); fixes [#1083](https://github.com/jamiepine/voicebox/issues/1083))
- **Downloading a model works after a cached model was loaded.** huggingface_hub caches one HTTP session per worker thread, and a session created while Voicebox forced offline mode for a cached model kept its offline adapter. A later download of an uncached model on the same thread then failed with `OfflineModeIsEnabled`. The offline guard now clears those cached sessions when it enters and leaves offline mode. — @nandinhos ([#1254](https://github.com/jamiepine/voicebox/pull/1254))
- **Rejected voice-sample uploads return 413 on Windows.** A sample over the 50 MB cap deleted its temp file while the file was still open, which Windows refuses, so the upload failed with a `500` and left the partial file on disk. The file is now closed before it is removed, and the `413` reaches the client. ([#1307](https://github.com/jamiepine/voicebox/pull/1307))

### Export fixes

- **Capture exports work in the web app.** Exporting a capture's audio, transcript or Markdown called the Tauri dialog and fs plugins directly, which threw in the browser build. The exports now go through the platform filesystem: the web app downloads the file, and the desktop app still opens the save dialog first and fetches the audio only after a path is picked. — @xunguangzlj-cloud ([#1249](https://github.com/jamiepine/voicebox/pull/1249); fixes [#1235](https://github.com/jamiepine/voicebox/issues/1235))
- **Exported file names keep non-Latin text.** Generation audio, generation packages, voice profiles and story audio built their download names with an ASCII-only pattern, so Arabic, Chinese, Cyrillic or Devanagari text became a name made only of dashes. Letters, combining marks and digits in any script are now kept, and profile export names are capped at 50 characters (like story names) so a long non-Latin name still fits the 255-byte file name limit; other names for Latin text are unchanged. — @mansoour ([#1239](https://github.com/jamiepine/voicebox/pull/1239))

### Linux fixes

- **Closing the window quits the app.** With "Keep server running" off, closing the main window on Linux left the Tauri process alive after the backend had stopped (the hidden dictation pill window kept it running), and its speak monitor retried `/events/speak` every 30 seconds forever. On Linux the close flow now exits the application once the frontend finishes its cleanup, or after the 5-second timeout; macOS and Windows keep their existing close behaviour. — @Fulminao ([#1040](https://github.com/jamiepine/voicebox/pull/1040))
- **`just build-server-cuda` works on Linux.** The recipe builds the CUDA backend with `build_binary.py --cuda` and installs it into `$XDG_DATA_HOME/sh.voicebox.app/backends/cuda` (default `~/.local/share`), matching the Windows recipe. — @Fulminao ([#1044](https://github.com/jamiepine/voicebox/pull/1044))

### Documentation

- **README brought up to date for 0.7.** The engine count and tables now include OmniVoice (nine engines), a "What's new in 0.7" block sits near the top, the `/transcribe` example uses the real `file` and `model=turbo` form fields, the GPU table reflects the native Linux CUDA and ROCm backends, shipped Voice Design is off the roadmap, and the README and docs link the community Discord (discord.gg/StkzQasqPS) instead of a dead invite.

### Developer experience

- **Draft GitHub releases get their notes from CHANGELOG.md.** The 0.6.0 and 0.6.1 drafts came out with an empty body, because a GPU job's upload step could create the draft release first and neither it nor tauri-action fills in the body of a release that already exists. A final `release-notes` job in the release workflow now waits for every build, then writes the `## [X.Y.Z]` section for the version in `tauri.conf.json` into the draft; the release stays a draft, and an already published release is left alone. The section is read by a new `scripts/changelog-section.sh`, which the tauri-action step also uses for the `notes` field of `latest.json`.

_Voicebox is free and open source, built with [Capy](https://capy.ai?utm_source=voicebox&utm_medium=changelog&utm_campaign=built-with-capy)._

## [0.6.1] - 2026-11-24

A security and bug-fix release on top of 0.6.0. It raises the PyTorch floor for CVE-2026-24747, narrows the desktop app's shell and filesystem permissions, and fixes partial model downloads, a Windows CUDA DLL load failure in Chatterbox Turbo, and the dead end after denying microphone access.

### Fixes

- **PyTorch 2.10 is now the minimum, closing CVE-2026-24747.** Before 2.10, a crafted checkpoint could run code during `torch.load` even with `weights_only=True`. `torch` and `torchaudio` now require 2.10 or newer on every platform with 2.10 wheels, and the Docker ROCm image and `just setup` on Linux AMD hosts now default to the PyTorch ROCm 7.2 wheels, because the ROCm 6.x indexes stop at 2.9.1 (set `ROCM_VERSION` / `VOICEBOX_ROCM_VERSION` to override). Two platforms cannot reach 2.10 yet and stay on their current torch: **Intel macOS** stays on 2.2.2, the last x86_64 macOS wheel PyTorch published, and **Windows ROCm** stays on AMD's 2.9.1+rocm7.2.1, the newest stable Windows ROCm wheel. On those two platforms, only load models from sources you trust. ([CVE-2026-24747](https://nvd.nist.gov/vuln/detail/CVE-2026-24747))
- **The desktop app's shell and filesystem permissions are narrowed to what it uses.** The webview's shell `open` scope accepts only `http(s)://` and `mailto:` URLs instead of any string, the shell `execute`/`spawn` and blanket `fs` read/write grants are gone (exports write only to the file picked in the save dialog), and the capability no longer extends IPC to any page served from `http://localhost:*`. The Open folder buttons for generations, captures and models now call a new `reveal_app_folder` command that resolves the folder in Rust and checks it stays inside the app data directory or the configured models directory, instead of opening whatever path the server returned. (security hardening)
- **A model is shown as downloaded only once every file it needs is on disk.** Voicebox writes an in-progress marker into the model's HuggingFace cache before a download starts and, once the model loads successfully from any path (generation, transcription and dictation, refinement and personalities, MCP, or the Models page), records the snapshot's file list in its place; `/models/status` and every engine's cache check now require all recorded files, and a marked model never runs in forced-offline mode. Previously any weights file was enough, so a download that failed after `model.safetensors` left the model marked *Downloaded* and every load failed with a misleading "couldn't connect to huggingface.co" error. Clicking Download again on such a model now fetches the missing files instead of being skipped, reloading it from disk if it is already in memory. Models downloaded by earlier versions keep working and get recorded on their next successful load. ([#1261](https://github.com/jamiepine/voicebox/issues/1261))
- **Chatterbox Turbo loads on the Windows CUDA backend without a prior sample upload.** The frozen build now bundles the `onnx.libs` folder from onnx's Windows wheel through a new `pyi_hooks/hook-onnx.py`, so `onnx_cpp2py_export.pyd` finds its `msvcp140-<hash>.dll` via onnx's own `os.add_dll_directory` call instead of failing with "DLL load failed" unless pandas had already loaded an identical copy. ([#1264](https://github.com/jamiepine/voicebox/issues/1264))
- **Microphone access can be recovered after denying the permission prompt.** Voice profile recording, captures and dictation now detect a blocked microphone and open one shared dialog that explains how to re-enable it, with a Try again button and, on Windows and macOS, an Open privacy settings button that jumps to the OS microphone pane. On Windows the app also grants its own origin up front, so WebView2 no longer remembers an accidental "Block" forever and only the Windows privacy toggle can still deny access. ([#1267](https://github.com/jamiepine/voicebox/issues/1267))

## [0.6.0] - 2026-10-04

**The stability release.** 0.5 made Voicebox a dictation and agent-voice studio; 0.6 makes it hold up. Sixty-plus contributor pull requests landed since 0.5 and most of them fix something that used to go wrong in daily use: MLX crashed with `There is no Stream(gpu, 1) in current thread` when a model was loaded on one thread and used on another, memory grew with every generation and never came back on unload, a fully-cached model retried HuggingFace five times per file before it would load offline, the Docker image could not write its own data volume, dictation refused to arm without an LLM it was never going to call, and the backend test suite would not even collect. All of that is fixed. The headline features ride on top: native AMD ROCm on Windows and in Docker, five new interface languages, and Chatterbox multilingual running on Apple Silicon through MLX.

One change is breaking for existing MCP configs: the four MCP tools are renamed from dotted to underscore names (`voicebox.speak` → `voicebox_speak`, and so on) because Claude Desktop rejects dots in tool names. See the MCP section below.

### Stability and reliability

- **Every MLX op runs on one worker thread.** MLX's Metal stream registry is thread-local and `asyncio.to_thread` hands successive calls to different pool threads, so loading a model on one thread and generating on another raised `There is no Stream(gpu, 1) in current thread` and killed the request. All MLX load, generate, transcribe and Qwen3 LLM calls (TTS, STT, personality compose and rewrite, dictation refinement) now go through a single-worker executor, reload and inference are folded into one submission so an unload cannot land between them, and `unload_model()` stays off the worker so `/models/unload` cannot stall the event loop behind an in-flight generation. Reproduced and verified on an M2 Ultra; a regression test locks the single-thread guarantee without needing `mlx` installed. — @Rdbi-The-Ai, @shsunmoonlee, @davidstrouk ([#1154](https://github.com/jamiepine/voicebox/pull/1154), from [#989](https://github.com/jamiepine/voicebox/pull/989), [#909](https://github.com/jamiepine/voicebox/pull/909), [#789](https://github.com/jamiepine/voicebox/pull/789); fixes [#699](https://github.com/jamiepine/voicebox/issues/699))
- **MLX models release their memory on unload.** Unloading an MLX model dropped the Python reference but left the Metal allocator holding the weights, so switching models on Apple Silicon only ever grew. Unload now clears the prompt cache and the allocator, and a failing op's traceback can no longer pin the model binding alive. — @byevanli ([#1161](https://github.com/jamiepine/voicebox/pull/1161), from [#1074](https://github.com/jamiepine/voicebox/pull/1074))
- **No more memory growth across generations.** Consecutive TTS generations accumulated tensors and cache that were never freed. Post-generation cleanup now runs after every generation, including `/generate/stream`, and is best-effort so a cleanup failure cannot fail the request that just succeeded. — @devangkantharia ([#1149](https://github.com/jamiepine/voicebox/pull/1149), from [#1032](https://github.com/jamiepine/voicebox/pull/1032); fixes [#923](https://github.com/jamiepine/voicebox/issues/923))
- **TADA voice-prompt encode runs under `torch.inference_mode`**, so cloning no longer builds autograd graphs it never uses. — @fooSynaptic ([#955](https://github.com/jamiepine/voicebox/pull/955))
- **Runaway MLX Qwen generations are caught and retried.** A generation that keeps emitting audio chunks past its text is detected and retried instead of producing minutes of noise; when a retry cannot split the text further, the trimmed clip is kept rather than failing. — @AirHua-byte ([#964](https://github.com/jamiepine/voicebox/pull/964))
- **Kokoro trims trailing silence and run-on noise** on short prompts, trimming only the clip edges so inter-segment gaps are preserved. — @devangkantharia ([#1150](https://github.com/jamiepine/voicebox/pull/1150), from [#1030](https://github.com/jamiepine/voicebox/pull/1030); fixes [#960](https://github.com/jamiepine/voicebox/issues/960))
- **Cached models load offline without retrying HuggingFace.** Loading a fully-downloaded model now forces offline mode for the duration of the load, so it skips the network HEAD request (and its 5-retry backoff) for every config file instead of retrying each one in sequence before the app becomes ready. This reinstates the load-time `force_offline_if_cached` guard that 0.4.5 ([#530](https://github.com/jamiepine/voicebox/pull/530)) removed as a hotfix for the `_patch_mistral_regex` crash ([#526](https://github.com/jamiepine/voicebox/issues/526)); the wrapper installed in that release catches the crash at the source, so the guard no longer trips it. Because a load now fails hard offline when any file is missing, the Chatterbox, Chatterbox Turbo and TADA cache checks were extended to the small files their loaders also read (tokenizer files, `conds.pt`, TADA's Llama tokenizer mirror) so a snapshot missing one of them reports "not cached" and downloads online instead. — @alter ([#1130](https://github.com/jamiepine/voicebox/pull/1130), from [#1112](https://github.com/jamiepine/voicebox/pull/1112); fixes [#434](https://github.com/jamiepine/voicebox/issues/434))
- **Qwen3 LLM loads no longer flip the whole process offline.** The refinement model's loader set a process-global offline guard that then broke every other engine's downloads. — @dknoodle ([#924](https://github.com/jamiepine/voicebox/pull/924))
- **Download state is honest.** `/models/status` no longer reports an errored download as still in progress, and an orphaned `.incomplete` blob left by a killed download no longer counts as one either. — @dknoodle, @alealv ([#926](https://github.com/jamiepine/voicebox/pull/926), [#1133](https://github.com/jamiepine/voicebox/pull/1133) from [#967](https://github.com/jamiepine/voicebox/pull/967))
- **The server keeps serving after the app's stdout pipe closes.** When the desktop app's log pipe went away, every log write raised and took the request down with it; writes now go through a pipe-safe path. — @suardim ([#1141](https://github.com/jamiepine/voicebox/pull/1141), from [#1124](https://github.com/jamiepine/voicebox/pull/1124))
- **Deleting a voice deletes its generations instead of orphaning them**, the whole delete cascade commits once, a locked version file no longer aborts it, and the delete dialog says what goes. — @SEPURI-SAI-KRISHNA ([#1148](https://github.com/jamiepine/voicebox/pull/1148), from [#984](https://github.com/jamiepine/voicebox/pull/984))
- **SQLite runs in WAL mode with a 5 s busy timeout**, set from a connect hook so every connection gets it, and hot foreign keys and sort columns are indexed. — @neuron-tech-ai ([#1136](https://github.com/jamiepine/voicebox/pull/1136) from [#667](https://github.com/jamiepine/voicebox/pull/667), [#1139](https://github.com/jamiepine/voicebox/pull/1139) from [#666](https://github.com/jamiepine/voicebox/pull/666))
- **N+1 queries removed** from the history listing and from story item counts. — @youtsuhodev, @neuron-tech-ai ([#1143](https://github.com/jamiepine/voicebox/pull/1143) from [#1087](https://github.com/jamiepine/voicebox/pull/1087), [#663](https://github.com/jamiepine/voicebox/pull/663))
- **Requests honour what you asked for.** `VOICEBOX_FORCE_CPU` is respected in device selection and logged when it applies; `/models/load` and `/models/unload` act on the `model_name` you pass instead of always loading Qwen; a generation request that omits `engine` uses the profile's configured engine instead of silently defaulting to Qwen. — @ousamabenyounes, @SEPURI-SAI-KRISHNA, @nikhiljangid120 ([#1145](https://github.com/jamiepine/voicebox/pull/1145) from [#1064](https://github.com/jamiepine/voicebox/pull/1064), [#1138](https://github.com/jamiepine/voicebox/pull/1138) from [#988](https://github.com/jamiepine/voicebox/pull/988) fixing [#977](https://github.com/jamiepine/voicebox/issues/977), [#1140](https://github.com/jamiepine/voicebox/pull/1140) from [#1129](https://github.com/jamiepine/voicebox/pull/1129))
- **Smaller fixes**: audio for a failed generation returns 404 instead of 500 (@flowbrix, [#893](https://github.com/jamiepine/voicebox/pull/893)); avatar upload guards against a missing filename (@joj0hq, [#954](https://github.com/jamiepine/voicebox/pull/954)); CUDA library download is refused on platforms that have no CUDA assets instead of failing mid-way (@Bortlesboat, [#770](https://github.com/jamiepine/voicebox/pull/770)); the web API URL works for remote access (@vi-sch, [#550](https://github.com/jamiepine/voicebox/pull/550)); `datetime.utcnow()` is gone throughout (@neuron-tech-ai, [#1146](https://github.com/jamiepine/voicebox/pull/1146) from [#659](https://github.com/jamiepine/voicebox/pull/659)).

### Security

- **seroval upgraded to 1.5.3** (CVE-2026-59940), forced through bun overrides so `@tanstack/router-core` picks it up. — @anupamme ([#1132](https://github.com/jamiepine/voicebox/pull/1132), from [#985](https://github.com/jamiepine/voicebox/pull/985))

### Dictation and transcription

- **Dictation works without an LLM when auto-refine is off.** The readiness gate required the Qwen3 refinement model to be cached before the hotkey would arm, even when refinement was disabled and the model would never be called. The gate, the Captures checklist and the readiness polling now only consider the LLM when auto-refine is on, and toggling it updates the state immediately. — @devangkantharia ([#1147](https://github.com/jamiepine/voicebox/pull/1147), from [#1013](https://github.com/jamiepine/voicebox/pull/1013); fixes [#753](https://github.com/jamiepine/voicebox/issues/753))
- **Long-form Whisper transcription on the PyTorch path.** Clips over 30 s were truncated; language and task are now passed straight to Whisper's generate, long clips go through the long-form path, and clips under 30 s keep the pad-to-30s path. — @NoxDecima ([#1151](https://github.com/jamiepine/voicebox/pull/1151), from [#616](https://github.com/jamiepine/voicebox/pull/616))
- **Uploads are transcoded to WAV before STT**, which fixes WebM dictation in web mode, and the uploaded file's extension is kept so the decoder picks the right container. — @ivancorsetti, @e3o8o ([#957](https://github.com/jamiepine/voicebox/pull/957), [#903](https://github.com/jamiepine/voicebox/pull/903))
- **macOS paste lands in Electron apps.** The synthetic Cmd-V now sets the Command flag on the key-down event, so Slack, VS Code and other Electron apps accept the paste. — @kylebuxton ([#952](https://github.com/jamiepine/voicebox/pull/952))
- **The fn key can be part of a chord on macOS.** — @sridhar-3009 ([#950](https://github.com/jamiepine/voicebox/pull/950))
- **Linux**: the dictate pill no longer crashes at startup (the click-through toggle aborted on an unrealized GTK window), and system-audio capture selects the monitor device by name instead of setting `PULSE_SOURCE`. — @jboero, @sridhar-3009 ([#906](https://github.com/jamiepine/voicebox/pull/906), [#949](https://github.com/jamiepine/voicebox/pull/949))

### AMD ROCm

- **Native AMD GPU acceleration on Windows.** A ROCm backend with its own downloader, packaging (`scripts/package_rocm.py`) and Tauri launcher, shipped as release assets alongside the CUDA ones. — @JuanCMPDev ([#538](https://github.com/jamiepine/voicebox/pull/538); resolves [#531](https://github.com/jamiepine/voicebox/issues/531))
- **ROCm in Docker** via a compose overlay, with MIOpen stability env vars. — @JustInCache, @Xarianne ([#630](https://github.com/jamiepine/voicebox/pull/630), [#865](https://github.com/jamiepine/voicebox/pull/865))
- **ROCm setup on Linux.** Docker ROCm builds keep PyTorch on the ROCm wheel index during dependency installation so later installs do not replace it with CUDA wheels; the compose overlay joins the groups that own the GPU device nodes at startup instead of assuming Ubuntu render/video IDs; native Linux setup picks ROCm wheels for AMD GPUs and CUDA wheels for NVIDIA GPUs before installing. — @1337hero ([#817](https://github.com/jamiepine/voicebox/pull/817))
- **GPU architecture is detected before `HSA_OVERRIDE_GFX_VERSION` is set**, and an empty override is unset before torch loads instead of breaking it. — @singlaamitesh, @Xarianne ([#785](https://github.com/jamiepine/voicebox/pull/785), [#864](https://github.com/jamiepine/voicebox/pull/864))
- **Windows GPU detection** works again: the justfile recipe that read GPU information had a syntax error. — @xorss ([#669](https://github.com/jamiepine/voicebox/pull/669))

### Languages

- **Five new interface languages**: Spanish (@kmikodev, [#798](https://github.com/jamiepine/voicebox/pull/798)), French (@youtsuhodev, [#802](https://github.com/jamiepine/voicebox/pull/802)), Brazilian Portuguese (@Pedro31051, [#810](https://github.com/jamiepine/voicebox/pull/810)), Korean (@TedChang-Lim, [#814](https://github.com/jamiepine/voicebox/pull/814)) and Italian (@albanobattistella, [#904](https://github.com/jamiepine/voicebox/pull/904)). With English, Japanese, Simplified and Traditional Chinese, the app now ships in nine.
- **`voicebox_speak` speaks the profile's language** instead of forcing English. — @Zeptoniator ([#1137](https://github.com/jamiepine/voicebox/pull/1137), from [#1054](https://github.com/jamiepine/voicebox/pull/1054))
- **Four male Mandarin Kokoro voices** that were missing from the voice list. — @sidc124 ([#788](https://github.com/jamiepine/voicebox/pull/788))

### Chatterbox multilingual on Apple Silicon

- **The `chatterbox` engine runs on MLX on Apple Silicon.** It loads `mlx-community/chatterbox-multilingual-v3` through `mlx_audio` instead of the CPU-pinned PyTorch path, keeping zero-shot cloning and all 23 languages, on the shared MLX worker so it cannot hit the cross-thread Stream crash. Measured on an M2 Ultra: a 3.7 s English clip in 2.1 s (RTF 0.56) against 15 s on the PyTorch path, a 3.6 s French clip in 1.4 s against 16.2 s. The runaway-chunk retry covers it, and the S3 tokenizer repo it needs is tracked in model status and removed on delete. — @hassekf ([#1162](https://github.com/jamiepine/voicebox/pull/1162), from [#1039](https://github.com/jamiepine/voicebox/pull/1039))

### MCP

- **Breaking: tool names use underscores.** Claude Desktop rejects tool names containing dots, so the four tools are renamed: `voicebox.speak` → `voicebox_speak`, `voicebox.transcribe` → `voicebox_transcribe`, `voicebox.list_captures` → `voicebox_list_captures`, `voicebox.list_profiles` → `voicebox_list_profiles`. Agents and configs that call the dotted names must be updated; the HTTP endpoint, the stdio shim and the `X-Voicebox-Client-Id` binding are unchanged. — @jashwanth-reddy-g ([#1135](https://github.com/jamiepine/voicebox/pull/1135), from [#808](https://github.com/jamiepine/voicebox/pull/808); fixes [#790](https://github.com/jamiepine/voicebox/issues/790))
- **`voicebox_speak` takes a `model_size` parameter** to pick the Qwen model size per call. — @AhmedIrfan7 ([#895](https://github.com/jamiepine/voicebox/pull/895))
- **Ten missing paralinguistic delivery tags** added to `ParalinguisticInput`, with the active tag row kept in view and the full tag set documented. — @Margalit111 ([#1142](https://github.com/jamiepine/voicebox/pull/1142), from [#1113](https://github.com/jamiepine/voicebox/pull/1113))

### Docker

- **The runtime image works non-root under a mounted data volume.** The default compose left the `voicebox` user unable to write: the `./output` bind mount came up root-owned and the HuggingFace cache mount point did not exist in the image, so startup logged `Permission denied` and downloads and generation both failed. The image now pre-creates the cache and generations directories with the right owner, the entrypoint adopts the uid/gid of a host-owned bind mount instead of chowning host directories and fails fast with a clear message if a required directory is still unwritable, and `sox` is installed because qwen-tts's X-vector extractor shells out to it. — @LaurinceG4N0, @virtuallyunknown, @thiagomargatho, @boessu ([#1152](https://github.com/jamiepine/voicebox/pull/1152), from [#1084](https://github.com/jamiepine/voicebox/pull/1084), [#1017](https://github.com/jamiepine/voicebox/pull/1017), [#945](https://github.com/jamiepine/voicebox/pull/945))
- **No more SIGILL on CPUs without AVX-512.** `pedalboard` is pinned below 0.9.21, whose Linux wheels contain AVX-512 instructions that crash the import on older CPUs. `gcc`/`g++` are in the runtime image so Triton can compile its driver shim on NVIDIA hosts, and the `rocminfo` probe only runs when `/dev/kfd` exists, so CPU and NVIDIA containers stop logging a missing-AMD-GPU warning on every start. — @harryqt ([#1160](https://github.com/jamiepine/voicebox/pull/1160), from [#1114](https://github.com/jamiepine/voicebox/pull/1114))
- **The Docker image runs on Python 3.12.** Both build stages were on `python:3.11-slim` while the backend declares `>=3.12,<3.13`; they now use `python:3.12-slim`, matching the release workflow and the venv pin. ([#1166](https://github.com/jamiepine/voicebox/pull/1166))
- **Windows checkouts build**: CRLF line endings are normalised in the Dockerfile, and `.dockerignore` keeps the ROCm entrypoint. — @sridhar-3009, @shabeervpk ([#951](https://github.com/jamiepine/voicebox/pull/951), [#861](https://github.com/jamiepine/voicebox/pull/861))

### Interface

- **Long error toasts are readable and copyable.** The first line that fits is shown whole, the full original error text is preserved behind a copy button, and clipboard failures are handled. — @hakimio ([#1134](https://github.com/jamiepine/voicebox/pull/1134), from [#1058](https://github.com/jamiepine/voicebox/pull/1058))
- **Selects in the floating generate box open upward** so they are not clipped at the bottom of the window. — @andreolf ([#936](https://github.com/jamiepine/voicebox/pull/936); fixes [#928](https://github.com/jamiepine/voicebox/issues/928))
- **Naive-UTC timestamps are parsed consistently** in absolute dates. — @joj0hq ([#953](https://github.com/jamiepine/voicebox/pull/953))
- **Export filenames carry the generation id**, so two exports of the same text no longer overwrite each other. — @ivancorsetti ([#956](https://github.com/jamiepine/voicebox/pull/956))

### Developer experience

- **The backend test suite collects and runs again.** An `app` ↔ `routes` import cycle aborted collection, and `test_profile_duplicate_names` could not import; both are fixed. — @Zeptoniator, @Lvigentini ([#1131](https://github.com/jamiepine/voicebox/pull/1131), from [#1055](https://github.com/jamiepine/voicebox/pull/1055) and [#1011](https://github.com/jamiepine/voicebox/pull/1011))
- **`just setup` pins the Python venv to 3.12.** Setup preferred `python3.12` when it found one but silently fell back to 3.13 or bare `python3`, which then failed to install dependencies capped below 3.13 (kokoro, misaki, numpy, numba). Setup now requires 3.12, recreates a venv that is on the wrong version or whose pip doesn't run, falls through to the next candidate when one cannot build a working venv (Debian's separate `python3.12-venv`, Homebrew's `pyexpat` on macOS 26), and exits with the install command for your platform if none work. Windows resolves it through the `py -3.12` launcher with a uv fallback. `backend/pyproject.toml` now declares `requires-python = ">=3.12,<3.13"`. — @dhananjaypai08 ([#1144](https://github.com/jamiepine/voicebox/pull/1144), from [#1031](https://github.com/jamiepine/voicebox/pull/1031))
- **Python 3.13**: voice sample validation uses `audioop-lts` where the stdlib module is gone. — @maskedsyntax ([#853](https://github.com/jamiepine/voicebox/pull/853); fixes [#852](https://github.com/jamiepine/voicebox/issues/852))
- **`just setup` installs `mlx-lm` and `mlx-audio` on Apple Silicon** so a dev venv matches the release build. — @flowbrix ([#892](https://github.com/jamiepine/voicebox/pull/892))
- **The `voicebox-mcp` shim sidecar builds on Windows.** — @namuda ([#794](https://github.com/jamiepine/voicebox/pull/794))
- **Dev builds without full Xcode**: an `actool` failure is non-fatal for dev builds and stays fatal, with its full output, for release builds. — @neuron-tech-ai ([#1156](https://github.com/jamiepine/voicebox/pull/1156), from [#664](https://github.com/jamiepine/voicebox/pull/664))
- **macOS-only keyboard-layout symbols are gated behind `cfg`**, clearing dead-code warnings on Linux and Windows. — @youtsuhodev ([#831](https://github.com/jamiepine/voicebox/pull/831))
- **Docs**: the quick-start guide uses the current voice-profile terminology, and CONTRIBUTING names the right app identifier. — @alexgsummer, @jitendra205saini ([#963](https://github.com/jamiepine/voicebox/pull/963), [#863](https://github.com/jamiepine/voicebox/pull/863))

## [0.5.0] - 2026-04-22

**The Capture release.** Voicebox stops being just a voice-cloning studio and becomes a full AI voice studio. Hold a key anywhere on your machine, speak, release — the transcript lands in the focused text field. Flip the primitive around and any MCP-aware agent — Claude Code, Cursor, Spacebot — speaks back through an on-screen pill in one of your cloned voices. A local LLM sits between the two, so transcripts come out clean and voice profiles can carry a personality that reshapes what the agent says before it gets spoken.

### Dictation — speak anywhere, paste anywhere

- **Global hotkey capture.** Hold a customizable chord anywhere on your machine (defaults: right-Cmd + right-Option on macOS, right-Ctrl + right-Shift on Windows), speak, release. A floating on-screen pill walks through recording → transcribing → refining → done with a live elapsed timer. The transcript lands as clean text.
- **Push-to-talk and toggle modes, each with its own chord.** The default toggle chord adds Space to the push-to-talk chord. Holding PTT and tapping Space mid-hold upgrades a hold into a hands-free session without a gap in the recording.
- **Auto-paste into the focused app.** Once transcription finishes, Voicebox synthesizes a paste into whatever text field had focus when you started the chord — not wherever focus drifted while you were talking. Works across Dvorak / AZERTY layouts. Your clipboard is saved before and restored after.
- **Chord picker UI.** Customize either chord from Settings → Captures by holding the keys you want. Left/right modifier badges show whether a key is the left or right variant.
- **Defaults stay out of your way.** macOS defaults avoid left-hand Cmd+Option chords so the system shortcuts they collide with stay yours. Windows defaults route around AltGr collisions on German / French / Spanish layouts.
- **Accessibility permission is scoped.** If macOS Accessibility isn't granted, dictation still runs and transcripts still land in the Captures tab — only synthetic paste is disabled. The permission prompt lives inline next to the auto-paste toggle, not as a global banner.

### Personality — voice profiles that speak for themselves

Voice profiles now carry an optional **personality** — a free-form description of who this voice is, up to 2000 characters. When set, two new controls appear next to the generate button, each powered by a new Qwen3 LLM running entirely locally:

- **Compose** — the shuffle button drops a fresh in-character line into the textarea. Click again for variety, edit before speaking.
- **Speak in character** — the wand toggle runs your input through the personality LLM before TTS, preserving every idea but delivering it in the character's voice.

The same LLM doubles as the refinement model, so there's one local LLM in the app, not two.

**API surface.** `POST /generate`, `POST /speak`, and the MCP `voicebox.speak` tool accept `personality: bool`. `POST /profiles/{id}/compose` powers the shuffle button. MCP client bindings carry a `default_personality: bool` that applies when `personality` isn't passed explicitly.

### Agents — any MCP-aware agent gets a voice

Voicebox ships a built-in **Model Context Protocol** server at `http://127.0.0.1:17493/mcp` so Claude Code, Cursor, Windsurf, Cline, VS Code MCP extensions — any MCP-aware agent — can call into your local Voicebox install. Four tools ship with dotted names:

- **`voicebox.speak`** — speak text in any voice profile, with optional `personality: true` to run through the profile's personality LLM first
- **`voicebox.transcribe`** — Whisper transcription of a base64 blob or an absolute local path. Path mode is restricted to loopback callers so a Voicebox bound on `0.0.0.0` doesn't double as an unauthenticated arbitrary-local-file read primitive.
- **`voicebox.list_captures`** — recent captures with their transcripts
- **`voicebox.list_profiles`** — available voice profiles (cloned + preset)

- **Streamable HTTP as primary transport.** Cursor / Windsurf / VS Code / Claude Code all support it out of the box — drop a `mcpServers` block with the URL and an `X-Voicebox-Client-Id` header.
- **Stdio shim for clients that don't speak HTTP MCP.** A `voicebox-mcp` binary ships inside the app bundle as a Tauri sidecar. The Settings page renders the install snippet with the right absolute path pre-filled.
- **Per-client voice binding.** Pin Claude Code to Morgan, Cursor to Scarlett, Cline to its own voice — the `X-Voicebox-Client-Id` header resolves to a bound voice whenever `speak` is called without an explicit `profile`. Managed in **Settings → MCP**.
- **Profile resolution precedence.** Explicit `profile` arg (name or id, case-insensitive) → per-client binding → global default from `capture_settings.default_playback_voice_id` → error with a pointer to Settings.
- **Speaking pill.** Agent-initiated speech surfaces the same on-screen pill as dictation, in a `speaking` state with the profile name and an elapsed timer. Silent background TTS is a trust hazard — the pill always shows what's coming out of your machine.
- **`POST /speak` REST wrapper.** Same code path and voice resolution for shell scripts, ACP, A2A, GitHub Actions, or anything else that isn't MCP-native.

**Claude Code one-liner:**

```
claude mcp add voicebox --transport http --url http://127.0.0.1:17493/mcp --header "X-Voicebox-Client-Id: claude-code"
```

### Refinement

A clean transcript needs more than Whisper. Each capture flows through a small Qwen3 LLM that strips fillers, fixes punctuation, and optionally rewrites self-corrections — all on-device.

- **Loop-stripping before the LLM sees the transcript.** Whisper's "thanks for watching thanks for watching thanks for watching…" hallucination loops are collapsed at a six-identical-tokens threshold (case-insensitive) so a small refinement model can't echo them back. Coverage spans single-word runs, multi-word phrases, CJK character runs, and Japanese emphasis patterns; legitimate repetition ("no, no, no, no, no") doesn't cross the threshold.
- **Per-capture flag snapshot.** `smart_cleanup`, `self_correction`, and `preserve_technical` are stored on each capture, so refinement can be re-run later with different flags without losing the raw transcript.
- **Model picker** — Qwen3 0.6B (400 MB, very fast), 1.7B (1.1 GB, fast), 4B (2.5 GB, full quality). 0.6B is the default; 1.7B is the sweet spot for transcripts with code identifiers.

### Captures tab + settings

Settings → Captures is now the home for the whole dictation flow:

- **Dictation**: global shortcut toggle, push-to-talk chord picker, toggle chord picker, live pill preview, auto-paste into focused field (with inline accessibility prompt).
- **Transcription**: model picker (Whisper Base / Small / Medium / Large / Turbo), language lock.
- **Refinement**: auto-refine toggle, model picker, smart cleanup, remove self-corrections, preserve technical terms.
- **Playback**: default voice for the Captures tab's "Play as" action — picking a voice from the split-button persists the choice across tab switches and restarts.
- **Storage**: captures folder quick-open.

### Stories — timeline editor

The Stories tab graduates from a TTS sequencer into a real timeline editor. Same generation-row backing, but clips now compose with imported audio, per-clip levels, and a flexible track stack.

- **Import external audio.** Drag a music file onto the story content area or pick one from the new "Import audio" entry in the add-clip popover. Accepted formats: wav / mp3 / flac / ogg / m4a / aac / webm, capped at 200 MB. Imported clips show their filename instead of a profile name and skip the regenerate / version-picker controls — there's nothing to regenerate.
- **Per-clip volume.** A `Volume2` icon in the clip-edit toolbar opens a 0–200% slider. Adjustments apply live and to exports. Split and duplicate carry the volume forward into the new clips.
- **Regenerate** from both the clip's chat-list dropdown and the track-editor toolbar. Re-runs the underlying generation through the same path the History tab uses, with completion tracked in the global pending set.
- **Add empty tracks above or below the timeline** via tiny `+` strips at the top of the topmost label cell and the bottom of the bottommost. Sticky in the label column so they follow horizontal scroll.
- **Zoom bar tracks the project.** Min scope is 10 seconds visible (zoomed in cap), max is the entire project (zoomed out cap), default lands on 60 s. Both the +/− buttons and the scrollbar edge-drag handles clamp to those dynamic bounds.

### Interface

- **Theme selector.** Light / dark / system in **Settings → General**, persisted across sessions. System mode listens for OS-level appearance changes and flips live without a restart.
- **Scrubbable waveform player on captures.** The capture detail card now embeds a WaveSurfer waveform with click-to-seek and a current / total timestamp pair, replacing the static duration label.
- **Capture pill light mode.** The on-screen pill gets a dedicated light palette so it stays legible against bright windows.
- **Readiness checklist in the Captures settings sidebar.** The same six-gate checklist the Captures empty state uses mirrors into Settings → Captures so a red gate can't hide behind a green toggle. Hidden once every gate is green. macOS-only rows (Input Monitoring, Accessibility) hide entirely on Windows and Linux.

### Windows parity

Same dictation flow on Windows. Right-hand default chord (Ctrl+Shift) avoids AltGr collisions on layouts where Ctrl+Alt is the compose key. Focus is captured at chord-start so paste lands in the original field even if focus drifts during transcribe/refine.

## [0.4.5] - 2026-04-22

Second hotfix for the "offline mode is enabled" crash on model load. 0.4.4 reverted the inference-path offline guards but kept the same trap on the load path, so users who updated to 0.4.4 kept hitting the exact error the release was supposed to fix ([#526](https://github.com/jamiepine/voicebox/issues/526)). This release removes the load-path guards and patches the transformers tokenizer load to be robust to HuggingFace metadata failures at the source, so the class of bug can't recur.

### Reliability

- **Load no longer fails with "offline mode is enabled"** ([#530](https://github.com/jamiepine/voicebox/pull/530), fixes [#526](https://github.com/jamiepine/voicebox/issues/526)). transformers 4.57.x added an unconditional `huggingface_hub.model_info()` call inside `AutoTokenizer.from_pretrained` (via `_patch_mistral_regex`) that runs for every non-local repo load, regardless of cache state or whether the target model is actually a Mistral variant. The load-time `HF_HUB_OFFLINE` guard from 0.4.2 turned that into a hard crash for cached online users the moment 0.4.4 removed the inference-path guard that had been masking the problem. Fix wraps `_patch_mistral_regex` so any exception from the HF metadata check is caught and the tokenizer is returned unchanged — matching the success-path behavior for non-Mistral repos. The wrapper installs at `backend.backends` import time so it covers Qwen Base, Qwen CustomVoice, TADA, and every other transformers-backed engine on Windows, Linux, and CUDA alike. The load-time `force_offline_if_cached` guards were removed — with the wrapper in place they provide zero value and only risk re-introducing the same failure mode.
- **No more 30s pause when generating without a network.** The HuggingFace metadata timeout called out as a known caveat in 0.4.4 is covered by the same patch; offline users no longer wait for the check to time out before load completes.

## [0.4.4] - 2026-04-21

Hotfix for a regression in 0.4.3 where generation and transcription could fail outright with "offline mode is enabled" even when the user was online.

### Reliability

- **Inference no longer fails with "offline mode is enabled" while online** ([#524](https://github.com/jamiepine/voicebox/pull/524), reverts the inference-path guards from [#503](https://github.com/jamiepine/voicebox/pull/503)). 0.4.3 wrapped every inference body (`generate`, `transcribe`, `create_voice_clone_prompt`) with a process-wide `HF_HUB_OFFLINE` flip to stop lazy HuggingFace lookups from hanging when the network drops mid-inference ([#462](https://github.com/jamiepine/voicebox/issues/462)). That flag also blocks legitimate metadata calls (e.g. `HfApi().model_info` for revision resolution) so online users started seeing generation fail outright. Inference now runs with the process's default HF state. Load-time offline guards — which weren't the source of the regression — stay in place.

**Known caveat**: users generating without an internet connection may see brief pauses during inference while HuggingFace metadata lookups time out (typically ~30s, after which the library recovers). A proper offline-mode toggle is planned for 0.4.5.

## [0.4.3] - 2026-04-20

A patch focused on two user-impacting reliability fixes: macOS DMG notarization (unblocks `brew install voicebox` on macOS 15 Sequoia and fixes spurious "app isn't signed" Gatekeeper dialogs on older Intel Macs) and Kokoro Japanese voice initialization on fresh installs.

### macOS

- **DMGs are now notarized and stapled** ([#523](https://github.com/jamiepine/voicebox/pull/523)). Tauri's bundler notarizes the `.app` inside the DMG but ships the DMG wrapper itself unnotarized. Gatekeeper rejects that on macOS 15 Sequoia (confirmed by Homebrew Cask CI failing on both arm and intel Sequoia runners) and causes the "the app is not signed" dialog on older Intel Macs when Apple's notarization servers are slow or unreachable ([#509](https://github.com/jamiepine/voicebox/issues/509)). The release workflow now submits each DMG to `notarytool`, staples the ticket, verifies with `spctl`, and overwrites the draft-release asset `tauri-action` uploaded. Adds ~5-10 min per macOS job.

### Backend

- **Kokoro Japanese voices no longer crash on fresh installs** ([#521](https://github.com/jamiepine/voicebox/pull/521), fixes [#514](https://github.com/jamiepine/voicebox/issues/514)). `misaki[ja]` pulls in `fugashi`, which needs a MeCab dictionary on disk. The `unidic` package that was being installed ships no data and expects a ~526MB runtime download that `just setup` doesn't run (and which wouldn't survive PyInstaller anyway). Swapped to `unidic-lite`, which bundles a MeCab-compatible dict inside the wheel (~50MB). Collected in `build_binary.py` so frozen builds pick up `unidic_lite/dicdir/`.

## [0.4.2] - 2026-04-20

This release localizes the entire app. English, Simplified Chinese (zh-CN), Traditional Chinese (zh-TW), and Japanese (ja) are wired up end-to-end across every tab, modal, dialog, and toast — 559 translation keys per locale, parity verified. Plus a batch of reliability fixes: offline-mode now actually stays offline, Chatterbox accepts reference samples it used to reject, MLX Qwen 0.6B points at the right repo, and macOS system audio survives backgrounding.

### Internationalization ([#508](https://github.com/jamiepine/voicebox/pull/508))
- **i18next foundation** with an in-app language switcher that re-renders the tree on change — lazy-loaded components were holding stale strings without an explicit key-bump on the React root.
- **Four locales** at full coverage: English, Simplified Chinese, Traditional Chinese, Japanese. No partial/English-fallback surfaces.
- **Every user-visible surface translated**: Stories (list, content editor, dialogs, toasts), Effects (list, detail, chain editor, built-in preset names), Voices (table, search, inspector, Create/Edit modal, audio sample panels), Audio Channels (list, dialogs, device picker), history + story dropdown menus, ProfileCard / ProfileList / HistoryTable, and the unsupported-model note.
- **Relative dates** localize via `date-fns` locale objects (`3 days ago` → `3 天前` / `3 日前`) — `Intl.RelativeTimeFormat` doesn't produce the phrasing we use in the history table.
- **Dev-build version suffix** (`v0.4.2 (dev)` / `(开发版)` / `(開發版)` / `(開発版)`) is now locale-aware.
- **559 translation keys** across all four locales.

### Reliability
- **`HF_HUB_OFFLINE` now guards every inference path** ([#503](https://github.com/jamiepine/voicebox/pull/503)) — some engines were still attempting a HuggingFace metadata roundtrip on first load when offline mode was enabled, causing hangs on airgapped or flaky networks.
- **Chatterbox reference samples are preprocessed instead of rejected** ([#502](https://github.com/jamiepine/voicebox/pull/502)) — samples outside the expected sample rate or channel layout are resampled to match, rather than failing with an opaque error.
- **MLX Qwen 0.6B repo path fixed** ([#501](https://github.com/jamiepine/voicebox/pull/501)) — now points at the published `mlx-community` repo so the model actually downloads on Apple Silicon.
- **macOS system audio survives backgrounding** ([#486](https://github.com/jamiepine/voicebox/pull/486), closes [#41](https://github.com/jamiepine/voicebox/issues/41)) — WKWebView was tearing down the audio session when the app lost focus, silently killing system-audio capture.
- **MLX backend `miniaudio` dependency pinned** ([#506](https://github.com/jamiepine/voicebox/pull/506)) — `mlx_audio.stt` needs it at runtime and nothing else transitively pulled it in, so `--no-deps` installs were breaking on first use.

### Landing / Docs
- **New `/download` page** ([#487](https://github.com/jamiepine/voicebox/pull/487)) — no more dumping first-time visitors onto the GitHub releases list. The API example snippet on the landing page also got an accuracy pass.
- **Download redirects work behind reverse proxies** ([#498](https://github.com/jamiepine/voicebox/pull/498)) — uses the public origin instead of `localhost` when resolving platform-specific installer URLs.
- **MDX docs audited against the multi-engine backend** ([#484](https://github.com/jamiepine/voicebox/pull/484)) — stale single-engine assumptions removed.
- **Three more tutorials + mobile navbar / hero CTA fixes** ([#483](https://github.com/jamiepine/voicebox/pull/483)).

### Linux
- **Still not shipping.** The re-enable attempt ([#488](https://github.com/jamiepine/voicebox/pull/488)) landed on `main` but CI still hangs in the `tauri-action` bundler step on `ubuntu-22.04` — no output for 25+ minutes after `rpm` bundling, even with `createUpdaterArtifacts: false` and `--bundles deb,rpm`. The matrix entry is disabled again for 0.4.2; the ubuntu-specific setup steps stay in the workflow so re-enabling is a one-line change once we identify the hang. Next release will take another pass.

### New Contributors
- [@shekharyv](https://github.com/shekharyv) — download redirects behind reverse proxies ([#498](https://github.com/jamiepine/voicebox/pull/498))

## [0.4.1] - 2026-04-18

A fast follow-up to 0.4.0 focused on making the new engines actually load in the production binary — plus generation cancellation, Linux system-audio capture, and the repo's first PR-time type check. Five first-time contributors shipped in this release.

0.4.0 introduced three new TTS engines, but the frozen PyInstaller binary tripped over several Python-ecosystem quirks that don't show up in the dev venv: `transformers` opening `.py` sources at runtime, `scipy.stats._distn_infrastructure` hitting a frozen-importer `NameError`, and `chatterbox-multilingual` failing to find its Chinese segmenter dictionary. This release patches all of those in one sweep.

### Frozen-Binary Reliability ([#438](https://github.com/jamiepine/voicebox/pull/438))
- **Kokoro** now bundles `.py` sources alongside `.pyc` via `--collect-all kokoro` so `transformers`' `_can_set_attn_implementation` regex scan can read them — previously `FileNotFoundError: kokoro/modules.py` killed Kokoro loading in production builds
- **Chatterbox Multilingual** now bundles `spacy_pkuseg/dicts/default.pkl` and the package's native `.so` extensions via `--collect-all spacy_pkuseg` — previously the Chinese word segmenter crashed with `FileNotFoundError` on first load
- **scipy.stats._distn_infrastructure** — new runtime hook source-patches the trailing `del obj` (which raises `NameError` under PyInstaller's frozen importer because the preceding list comprehension evaluates empty) to `globals().pop('obj', None)`, unblocking `librosa` → `scipy.signal` → `scipy.stats` for every TTS engine that depends on librosa
- **transformers.masking_utils** — same runtime hook forces `_is_torch_greater_or_equal_than_2_6 = False` so the older `sdpa_mask_older_torch` path is selected; the 2.6+ path uses `TransformGetItemToIndex()`, a real `torch._dynamo` graph transform our permissive stub can't reproduce
- **torch._dynamo** — no-op stub replaces the real module before `transformers` imports it, preventing the `torch._numpy._ufuncs` import crash (`NameError: name 'name' is not defined`) that blocked Kokoro and every engine pulling in `flex_attention`
- `.spec` paths are now repo-relative instead of absolute, so the generated spec is portable across machines and CI

### Generation
- **Cancel queued or running generations** ([#444](https://github.com/jamiepine/voicebox/pull/444)) — new `/generate/{id}/cancel` endpoint and a Stop button on the history row while generating. The serial queue now tracks per-ID state (queued / running / cancelled) so queued jobs are skipped before the worker picks them up and running jobs are `.cancel()`-ed mid-flight; `run_generation` catches `CancelledError` and marks the row `failed` with a "cancelled" error.
- **Legacy `data/` path prefix resolution** ([#440](https://github.com/jamiepine/voicebox/pull/440)) — generations stored with the old `data/` prefix under pre-0.4 installs now resolve correctly after the storage root moved, fixing 404s for historical audio.

### Model Migration
- Migration dialog no longer hangs when the cache is empty ([#439](https://github.com/jamiepine/voicebox/pull/439)) — the backend now emits a completion SSE event even when zero models are moved.
- Storage-change flow surfaces a toast when there's nothing to migrate ([#433](https://github.com/jamiepine/voicebox/pull/433)) instead of proceeding with a no-op move and restarting the server.
- Deleting all generations from a voice profile now deletes the associated version files and DB rows too ([#447](https://github.com/jamiepine/voicebox/pull/447)) — previously orphaned versions accumulated in storage.

### Platform
- **Linux system audio capture** ([#457](https://github.com/jamiepine/voicebox/pull/457)) — `cpal`'s ALSA backend doesn't expose PulseAudio/PipeWire monitor sources by name, so the previous device-name search never matched and silently fell back to the microphone. Detection now uses `pactl get-default-sink` + `pactl list short sources` and routes via `PULSE_SOURCE`, with the name-based search retained as a fallback when `pactl` is absent.

### Frontend CI
- First PR-time quality gate ([#418](https://github.com/jamiepine/voicebox/pull/418)) — new `.github/workflows/ci.yml` runs `bun run typecheck` + `bun run build:web` on every PR. Fixed pre-existing type issues that were being suppressed with `@ts-expect-error`, cleaned up a dep-array typo (`[platform.metadata.isTauricheckOnMountcheckForUpdates]`) in `useAutoUpdater`, and removed 100+ lines of dead `ModelItem` code from `ModelManagement.tsx`.
- Follow-up: widened `apiClient.migrateModels()` return type to include `moved` and `errors` so the storage-change handler typechecks against the real backend response ([#470](https://github.com/jamiepine/voicebox/pull/470)).

### Docs
- Clarified in the Quick Start + README that paralinguistic tags (`[laugh]`, `[sigh]`) only work with Chatterbox Turbo; other engines read them as literal text ([#450](https://github.com/jamiepine/voicebox/pull/450)).

### New Contributors
- [@Bortlesboat](https://github.com/Bortlesboat) — generation cancellation (#444)
- [@gaojulong](https://github.com/gaojulong) — migration dialog hang fix (#439)
- [@fuleinist](https://github.com/fuleinist) — migration no-op toast (#433)
- [@erionjuniordeandrade-a11y](https://github.com/erionjuniordeandrade-a11y) — frontend CI + type hardening (#418)
- [@estefrac](https://github.com/estefrac) — Linux pactl system-audio capture (#457)

## [0.4.0] - 2026-04-16

The biggest Voicebox release yet. Three new TTS engines bring the lineup to **seven** — HumeAI TADA, Kokoro 82M, and Qwen CustomVoice join Qwen3-TTS, LuxTTS, Chatterbox Multilingual, and Chatterbox Turbo. GPU support broadens to Intel Arc (XPU) and NVIDIA Blackwell (RTX 50-series), with runtime diagnostics that warn when your PyTorch build doesn't match your GPU. The CUDA backend is now split into independently versioned server and library archives, so upgrading no longer redownloads 4 GB of PyTorch/CUDA DLLs.

This release also marks a big community moment: **13 new contributors** shipped fixes and features in 0.4.0. Thirty-plus bug fixes target the most-reported issues in the tracker — numpy 2.x TTS crashes, Windows background-server reliability, macOS 11 launch failures, audio playback silence, Stories clip-splitting races, history status staleness, and more.

### New TTS Engines

#### HumeAI TADA — Expressive English & Multilingual ([#296](https://github.com/jamiepine/voicebox/pull/296))
- Added `tada-1b` (English) and `tada-3b-ml` (multilingual) backends
- Replaced `descript-audio-codec` with a lightweight DAC shim to cut dependencies
- Switched audio decoding to `soundfile` to sidestep `torchcodec` bundling issues
- Redirected gated Llama tokenizer lookups to an ungated mirror so model loading works out of the box
- Fixed tokenizer patch that was corrupting `AutoTokenizer` for other engines
- Fixed TorchScript error in frozen builds

#### Kokoro 82M — Fast Lightweight TTS ([#325](https://github.com/jamiepine/voicebox/pull/325))
- Added Kokoro 82M engine with a new voice profile type system that distinguishes preset voices from cloned profiles
- Profile grid now handles engine compatibility directly — removed redundant dropdown filtering
- Tightened Kokoro profile handling so preset voices can't be edited like cloned profiles

#### Qwen CustomVoice ([#328](https://github.com/jamiepine/voicebox/pull/328))
- Added `qwen-custom-voice` preset engine backed by Qwen3-TTS
- Enforced preset/profile engine compatibility across the generation flow
- Floating generator now shows all engines instead of silently filtering

### Voice Profile UX

Until 0.4, every engine in Voicebox was a cloning model, so every voice profile was usable with every engine and the profile grid just showed them all. Introducing Kokoro and Qwen CustomVoice — which work from preset voices rather than cloned samples — broke that assumption for the first time. An early cut on `main` filtered the grid by the selected engine, which left users running pre-release builds thinking their cloned voices had vanished whenever they switched to a preset-only engine.

This release ships the resolution before it ever reaches a tagged version:

- **Grey-out instead of filter** — all profiles are always visible; unsupported ones render dimmed with a compatibility hint at the bottom of the grid
- **Auto-switch on selection** — clicking a greyed-out profile selects it AND switches the engine to a compatible one, instead of silently doing nothing
- **Instruct toggle restored for Qwen CustomVoice** — the floating generate box now reveals a delivery-instructions input (tone, emotion, pace) when CustomVoice is selected. Hidden across the board while the new multi-engine lineup was stabilizing because most engines don't honor the kwarg; now conditionally exposed only for the one engine that was actually trained for instruction-based style control
- Supported profiles sort first; the grid scrolls the selected profile into view after engine/sort changes
- Fixed engine desync on tab navigation — the form now initializes its engine from the store
- Fixed the disabled-and-selected card click edge case by bouncing selection to re-trigger the auto-switch
- Cleaned up scroll effect timers (requestAnimationFrame + setTimeout) to prevent stale DOM writes on unmount or rapid selection changes

### GPU & Platform

#### Intel Arc (XPU) Support ([#320](https://github.com/jamiepine/voicebox/pull/320))
- First-class Intel Arc support across all PyTorch-based backends
- Device-aware seeding, XPU detection in the GPU status panel, and setup flow detection
- Reports correct device name and VRAM in settings

#### Blackwell / RTX 50-series Support ([#316](https://github.com/jamiepine/voicebox/pull/316), [#401](https://github.com/jamiepine/voicebox/pull/401))
- Upgraded the CUDA backend from cu126 → cu128 for RTX 50-series support
- Added `sm_120+PTX` to the CUDA build via `TORCH_CUDA_ARCH_LIST` for forward-compatibility with Blackwell architectures (closes 5 open reports: #386, #395, #396, #399, #400)
- GPU settings UI fixes around install/uninstall state

#### GPU Compatibility Diagnostics ([#367](https://github.com/jamiepine/voicebox/pull/367), adapted)
- New `check_cuda_compatibility()` compares the current device's compute capability against the bundled PyTorch's architecture list
- Health endpoint exposes a `gpu_compatibility_warning` field so the UI can surface mismatches
- Startup logs a `WARN` when the installed PyTorch build doesn't support the detected GPU
- GPU status label shows `[UNSUPPORTED - see logs]` — no more silent "no kernel image" failures

#### Split CUDA Backend ([#298](https://github.com/jamiepine/voicebox/pull/298))
- CUDA backend now ships as two independently versioned archives: a small server binary and a large libs archive (the ~4 GB of PyTorch/CUDA DLLs)
- Upgrading Voicebox no longer redownloads the libs archive when only the server binary changed
- Added `asyncio.Lock` around `download_cuda_binary()` so auto-update and manual download can't race on the same temp file ([#428](https://github.com/jamiepine/voicebox/pull/428))
- Updated `package_cuda.py` for PyInstaller 6.18 onedir layout
- Temp archives are always cleaned up on failure, even when the install aborts mid-extract

### Bug Fixes

#### Critical: TTS Generation
- **numpy 2.x `torch.from_numpy` crash** ([#361](https://github.com/jamiepine/voicebox/pull/361)) — torch compiled against numpy 1.x ABI fails silently when paired with numpy 2.x, causing `RuntimeError: Numpy is not available` / `Unable to create tensor` on every TTS request in bundled macOS Intel / Rosetta builds. Pinned `numpy<2.0` in requirements and added a PyInstaller runtime hook with a `ctypes.memmove` fallback as belt-and-suspenders. Hardened afterward to raise on unknown dtypes instead of silently reinterpreting bytes as float32.

#### Platform Reliability
- **Windows background server** ([#402](https://github.com/jamiepine/voicebox/pull/402)) — "keep server running after close" now actually keeps the server running. The HTTP `/watchdog/disable` request could lose the race against process exit on Windows; added a `.keep-running` sentinel file as a synchronous fallback, with stale-sentinel cleanup on startup to avoid orphan server processes
- **macOS 11 launch crash** ([#424](https://github.com/jamiepine/voicebox/pull/424)) — weak-linked ScreenCaptureKit so the app can launch on macOS < 12.3 instead of crashing at dyld resolution. Gated system audio capture behind a real `sw_vers` version check so unsupported systems cleanly advertise "not available" rather than crashing at runtime
- **macOS Intel (x86_64) setup** ([#416](https://github.com/jamiepine/voicebox/pull/416)) — relaxed `torch>=2.7.0` → `torch>=2.2.0`. PyTorch dropped pre-built x86_64 wheels after 2.2.2, so Intel Mac devs could no longer `pip install`. Now resolves to the latest compatible torch per platform
- **Offline model loading** ([#318](https://github.com/jamiepine/voicebox/pull/318)) — Qwen TTS and Whisper force offline mode when loading cached models, so startup works without network access
- **GUI startup with external server** ([#319](https://github.com/jamiepine/voicebox/pull/319)) — fixed GUI launch when pointed at a remote/external server, and added data refresh on server switch; hardened health validation and error handling
- **Qwen3-TTS cache split on Windows** (adapted from [#218](https://github.com/jamiepine/voicebox/pull/218)) — route `Qwen3TTSModel.from_pretrained` through `hf_constants.HF_HUB_CACHE` so the speech tokenizer and `preprocessor_config.json` resolve from a single cache root
- **Qwen3-TTS bundling** ([#305](https://github.com/jamiepine/voicebox/pull/305)) — bundle `qwen_tts` source files in the PyInstaller build to fix `inspect.getsource` errors in frozen builds
- **Backend import paths** ([#345](https://github.com/jamiepine/voicebox/pull/345)) — moved lazy imports to top-level with absolute paths to resolve the "Failed to Save" preset error caused by `ModuleNotFoundError` in production builds
- **Effects service import** ([#384](https://github.com/jamiepine/voicebox/pull/384)) — fixed `ModuleNotFoundError` on preset create/update by switching to relative imports (#349)

#### Audio & Playback
- **cpal stream silent playback** ([#405](https://github.com/jamiepine/voicebox/pull/405)) — `cpal::Stream` was dropped on function return immediately after `play()`, causing every playback to fall silent. Now holds the stream until either the buffer drains or the stop flag fires (#404)

#### Stories & History
- **Clip-splitting race** ([#403](https://github.com/jamiepine/voicebox/pull/403)) — rapid double-clicks on split could race through `split_story_item` with inconsistent state. Added `with_for_update()` row locking on the backend and an `isPending` guard on the frontend (#366)
- **History `status` staleness** ([#394](https://github.com/jamiepine/voicebox/pull/394)) — `GET /history/{id}` was hardcoding `status="completed"` regardless of the DB row, breaking any client polling for job completion. Now returns `status`, `error`, `engine`, `model_size`, and `is_favorited` from the actual row
- **"Clear failed" bulk button** ([#412](https://github.com/jamiepine/voicebox/pull/412)) — new `DELETE /history/failed` endpoint and a header strip showing `"N failed generations"` with a Clear button, complementing the per-row trash icon added in #321 (#410)
- **Delete failed generations** ([#321](https://github.com/jamiepine/voicebox/pull/321)) — added a trash icon next to the retry button so failed entries can be cleaned up without having to retry first

#### Security & Safety
- **Voice prompt cache hardening** ([#429](https://github.com/jamiepine/voicebox/pull/429)) — `torch.load(weights_only=True)` on cached voice prompts per PyTorch 2.6 recommendation; replaced string-based SPA path guard with `Path.is_relative_to()` for more robust path-traversal protection

#### Infrastructure & Docker
- **Docker web build** ([#344](https://github.com/jamiepine/voicebox/pull/344)) — include `CHANGELOG.md` in the Docker web build so the in-app changelog page works in Docker deployments
- **Docker numba cache** ([#425](https://github.com/jamiepine/voicebox/pull/425)) — set `NUMBA_CACHE_DIR` in docker-compose so numba can write its JIT cache in container runtime (#308)
- **Relative media paths** ([#332](https://github.com/jamiepine/voicebox/pull/332)) — media paths now stored relative to the configured data dir rather than resolved against CWD, so the data directory is portable between installs

### Developer Tooling

- New `triage-prs` agent skill — encodes the end-to-end PR-speedrun workflow (classification → triage doc → rebase → squash-merge → follow-ups) so future release cycles can reproduce it
- Rewrote the TTS engine guide with the patterns learned from adding TADA and Kokoro
- Added the API refactor plan and CUDA libs addon design doc
- Fixed broken links in the Get Started section ([#332](https://github.com/jamiepine/voicebox/pull/332))

### New Contributors

Huge thank you to everyone who contributed their first PR to Voicebox in this release:

[@liorshahverdi](https://github.com/liorshahverdi), [@nicoschtein](https://github.com/nicoschtein), [@ArfianID](https://github.com/ArfianID), [@aimaaaimaa](https://github.com/aimaaaimaa), [@maxmcoding](https://github.com/maxmcoding), [@Khalodddd](https://github.com/Khalodddd), [@LuisSambrano](https://github.com/LuisSambrano), [@shaun0927](https://github.com/shaun0927), [@malletfils](https://github.com/malletfils), [@mvanhorn](https://github.com/mvanhorn), [@kuishou68](https://github.com/kuishou68), [@txhno](https://github.com/txhno), [@MukundaKatta](https://github.com/MukundaKatta)

## [0.3.0] - 2026-03-17

This release rewrites the backend into a modular architecture, overhauls the settings UI into routed sub-pages, fixes audio player freezing, migrates documentation to Fumadocs, and ships a batch of bug fixes targeting the most-reported issues from the tracker.

The backend's 3,000-line monolith `main.py` has been decomposed into domain routers, a services layer, and a proper database package. A style guide and ruff configuration now enforce consistency. On the frontend, settings have been split into dedicated routed pages with server logs, a changelog viewer, and an about page. The audio player no longer freezes mid-playback, and model loading status is now visible in the UI. Seven user-reported bugs have been fixed, including server crashes during sample uploads, generation list staleness, cryptic error messages, and CUDA support for RTX 50-series GPUs.

### Settings Overhaul ([#294](https://github.com/jamiepine/voicebox/pull/294))
- Split settings into routed sub-tabs: General, Generation, GPU, Logs, Changelog, About
- Added live server log viewer with auto-scroll
- Added in-app changelog page that parses `CHANGELOG.md` at build time
- Added About page with version info, license, and generation folder quick-open
- Extracted reusable `SettingRow` component for consistent setting layouts

### Audio Player Fix ([#293](https://github.com/jamiepine/voicebox/pull/293))
- Fixed audio player freezing during playback
- Improved playback UX with better state management and listener cleanup
- Fixed restart race condition during regeneration
- Added stable keys for audio element re-rendering
- Improved accessibility across player controls

### Backend Refactor ([#285](https://github.com/jamiepine/voicebox/pull/285))
- Extracted all routes from `main.py` into 13 domain routers under `backend/routes/` — `main.py` dropped from ~3,100 lines to ~10
- Moved CRUD and service modules into `backend/services/`, platform detection into `backend/utils/`
- Split monolithic `database.py` into a `database/` package with separate `models`, `session`, `migrations`, and `seed` modules
- Added `backend/STYLE_GUIDE.md` and `pyproject.toml` with ruff linting config
- Removed dead code: unused `_get_cuda_dll_excludes`, stale `studio.py`, `example_usage.py`, old `Makefile`
- Deduplicated shared logic across TTS backends into `backends/base.py`
- Improved startup logging with version, platform, data directory, and database stats
- Fixed startup database session leak — sessions now rollback and close in `finally` block
- Isolated shutdown unload calls so one backend failure doesn't block the others
- Handled null duration in `story_items` migration
- Reject model migration when target is a subdirectory of source cache

### Documentation Rewrite ([#288](https://github.com/jamiepine/voicebox/pull/288))
- Migrated docs site from Mintlify to Fumadocs (Next.js-based)
- Rewrote introduction and root page with content from README
- Added "Edit on GitHub" links and last-updated timestamps on all pages
- Generated OpenAPI spec and auto-generated API reference pages
- Removed stale planning docs (`CUDA_BACKEND_SWAP`, `EXTERNAL_PROVIDERS`, `MLX_AUDIO`, `TTS_PROVIDER_ARCHITECTURE`, etc.)
- Sidebar groups now expand by default; root redirects to `/docs`
- Added OG image metadata and `/og` preview page

### UI & Frontend
- Added model loading status indicator and effects preset dropdown ([3187344](https://github.com/jamiepine/voicebox/commit/3187344))
- Fixed take-label race condition during regeneration
- Added accessible focus styling to select component
- Softened select focus indicator opacity
- Addressed 4 critical and 12 major issues from CodeRabbit review

### Bug Fixes ([#295](https://github.com/jamiepine/voicebox/pull/295))
- Fixed sample uploads crashing the server — audio decoding now runs in a thread pool instead of blocking the async event loop ([#278](https://github.com/jamiepine/voicebox/issues/278))
- Fixed generation list not updating when a generation completes — switched to `refetchQueries` for reliable cache busting, added SSE error fallback, and page reset on completion ([#231](https://github.com/jamiepine/voicebox/issues/231))
- Fixed error toasts showing `[object Object]` instead of the actual error message ([#290](https://github.com/jamiepine/voicebox/issues/290))
- Added Whisper model selection (`base`, `small`, `medium`, `large`, `turbo`) and expanded language support to the `/transcribe` endpoint ([#233](https://github.com/jamiepine/voicebox/issues/233))
- Upgraded CUDA backend build from cu121 to cu126 for RTX 50-series (Blackwell) GPU support ([#289](https://github.com/jamiepine/voicebox/issues/289))
- Handled client disconnects in SSE and streaming endpoints to suppress `[Errno 32] Broken Pipe` errors ([#248](https://github.com/jamiepine/voicebox/issues/248))
- Fixed Docker build failure from pip hash mismatch on Qwen3-TTS dependencies ([#286](https://github.com/jamiepine/voicebox/issues/286))
- Added 50 MB upload size limit with chunked reads to prevent unbounded memory allocation on sample uploads
- Eliminated redundant double audio decode in sample processing pipeline

### Platform Fixes
- Replaced `netstat` with `TcpStream` + PowerShell for Windows port detection ([#277](https://github.com/jamiepine/voicebox/pull/277))
- Fixed Docker frontend build and cleaned up Docker docs
- Fixed macOS download links to use `.dmg` instead of `.app.tar.gz`
- Added dynamic download redirect routes to landing site

### Release Tooling
- Added `draft-release-notes` and `release-bump` agent skills
- Wired CI release workflow to extract notes from `CHANGELOG.md` for GitHub Releases
- Backfilled changelog with all historical releases

## [0.2.3] - 2026-03-15

The "it works in dev but not in prod" release. This version fixes a series of PyInstaller bundling issues that prevented model downloading, loading, generation, and progress tracking from working in production builds.

### Model Downloads Now Actually Work

The v0.2.1/v0.2.2 builds could not download or load models that weren't already cached from a dev install. This release fixes the entire chain:

- **Chatterbox, Chatterbox Turbo, and LuxTTS** all download, load, and generate correctly in bundled builds
- **Real-time download progress** — byte-level progress bars now work in production. The root cause: `huggingface_hub` silently disables tqdm progress bars based on logger level, which prevented our progress tracker from receiving byte updates. We now force-enable the internal counter regardless.
- **Fixed Python 3.12.0 `code.replace()` bug** — the macOS build was on Python 3.12.0, which has a [known CPython bug](https://github.com/pyinstaller/pyinstaller/issues/7992) that corrupts bytecode when PyInstaller rewrites code objects. This caused `NameError: name 'obj' is not defined` crashes during scipy/torch imports. Upgraded to Python 3.12.13.

### PyInstaller Fixes

- Collect all `inflect` files — `typeguard`'s `@typechecked` decorator calls `inspect.getsource()` at import time, which needs `.py` source files, not just bytecode. Fixes LuxTTS "could not get source code" error.
- Collect all `perth` files — bundles the pretrained watermark model (`hparams.yaml`, `.pth.tar`) needed by Chatterbox at runtime
- Collect all `piper_phonemize` files — bundles `espeak-ng-data/` (phoneme tables, language dicts) needed by LuxTTS for text-to-phoneme conversion
- Set `ESPEAK_DATA_PATH` in frozen builds so the espeak-ng C library finds the bundled data instead of looking at `/usr/share/espeak-ng-data/`
- Collect all `linacodec` files — fixes `inspect.getsource` error in Vocos codec
- Collect all `zipvoice` files — fixes source code lookup in LuxTTS voice cloning
- Copy metadata for `requests`, `transformers`, `huggingface-hub`, `tokenizers`, `safetensors`, `tqdm` — fixes `importlib.metadata` lookups in frozen binary
- Add hidden imports for `chatterbox`, `chatterbox_turbo`, `luxtts`, `zipvoice` backends
- Add `multiprocessing.freeze_support()` to fix resource_tracker subprocess crash in frozen binary
- `--noconsole` now only applied on Windows — macOS/Linux need stdout/stderr for Tauri sidecar log capture
- Hardened `sys.stdout`/`sys.stderr` devnull redirect to test writability, not just `None` check

### Updater

- Fixed updater artifact generation with `v1Compatible` for `tauri-action` signature files
- Updated `tauri-action` to v0.6 to fix updater JSON and `.sig` generation

### Other Fixes

- Full traceback logging on all backend model loading errors (was just `str(e)` before)

## [0.2.2] - 2026-03-15

- Fix Chatterbox model support in bundled builds
- Fix LuxTTS/ZipVoice support in bundled builds
- Auto-update CUDA binary when app version changes
- CUDA download progress bar
- Fix server process staying alive on macOS (SIGHUP handling, watchdog grace period)
- Hide console window when running CUDA binary on Windows

## [0.2.1] - 2026-03-15

Voicebox v0.1.x was a single-engine voice cloning app built around Qwen3-TTS. v0.2.0 is a ground-up rethink: four TTS engines, 23 languages, paralinguistic emotion controls, a post-processing effects pipeline, unlimited generation length, an async generation queue, and support for every major GPU vendor. Plus Docker.

### New TTS Engines

#### Multi-Engine Architecture

Voicebox now runs **four independent TTS engines** behind a thread-safe per-engine backend registry. Switch engines per-generation from a single dropdown — no restart required.

| Engine                      | Languages | Size    | Key Strengths                                 |
| --------------------------- | --------- | ------- | --------------------------------------------- |
| **Qwen3-TTS 1.7B**          | 10        | ~3.5 GB | Highest quality, delivery instructions        |
| **Qwen3-TTS 0.6B**          | 10        | ~1.2 GB | Lighter, faster variant                       |
| **LuxTTS**                  | English   | ~300 MB | CPU-friendly, 48 kHz output, 150x realtime    |
| **Chatterbox Multilingual** | 23        | ~3.2 GB | Broadest language coverage, zero-shot cloning |
| **Chatterbox Turbo**        | English   | ~1.5 GB | 350M params, low latency, paralinguistic tags |

#### Chatterbox Multilingual — 23 Languages ([#257](https://github.com/jamiepine/voicebox/pull/257))

Zero-shot voice cloning in Arabic, Chinese, Danish, Dutch, English, Finnish, French, German, Greek, Hebrew, Hindi, Italian, Japanese, Korean, Malay, Norwegian, Polish, Portuguese, Russian, Spanish, Swahili, Swedish, and Turkish.

#### LuxTTS — Lightweight English TTS ([#254](https://github.com/jamiepine/voicebox/pull/254))

A fast, CPU-friendly English engine. ~300 MB download, 48 kHz output, runs at 150x realtime on CPU.

#### Chatterbox Turbo — Expressive English ([#258](https://github.com/jamiepine/voicebox/pull/258))

A fast 350M-parameter English model with inline paralinguistic tags.

#### Paralinguistic Tags Autocomplete ([#265](https://github.com/jamiepine/voicebox/pull/265))

Type `/` in the text input with Chatterbox Turbo selected to open an autocomplete for **9 expressive tags**: `[laugh]` `[chuckle]` `[gasp]` `[cough]` `[sigh]` `[groan]` `[sniff]` `[shush]` `[clear throat]`

### Generation

#### Unlimited Generation Length — Auto-Chunking ([#266](https://github.com/jamiepine/voicebox/pull/266))

Long text is now automatically split at sentence boundaries, generated per-chunk, and crossfaded back together. Engine-agnostic.

- Auto-chunking limit slider — 100–5,000 chars (default 800)
- Crossfade slider — 0–200ms (default 50ms)
- Max text length raised to 50,000 characters
- Smart splitting respects abbreviations, CJK punctuation, and `[tags]`

#### Asynchronous Generation Queue ([#269](https://github.com/jamiepine/voicebox/pull/269))

Generation is now fully non-blocking. Serial execution queue prevents GPU contention. Real-time SSE status streaming.

#### Generation Versions

Every generation now supports multiple versions with provenance tracking — original, effects versions, takes, source tracking, version pinning in stories, and favorites.

### Post-Processing Effects ([#271](https://github.com/jamiepine/voicebox/pull/271))

A full audio effects system powered by Spotify's `pedalboard` library: Pitch Shift, Reverb, Delay, Chorus/Flanger, Compressor, Gain, High-Pass Filter, Low-Pass Filter. 4 built-in presets, custom presets, per-profile default effects, and live preview.

### Platform Support

- **Windows Support** ([#272](https://github.com/jamiepine/voicebox/pull/272)) — Full Windows support with CUDA GPU detection
- **Linux** ([#262](https://github.com/jamiepine/voicebox/pull/262)) — AMD ROCm, NVIDIA GBM fix, WebKitGTK mic access (build from source)
- **NVIDIA CUDA Backend Swap** ([#252](https://github.com/jamiepine/voicebox/pull/252)) — Download and swap in CUDA backend from within the app
- **Intel Arc (XPU) and DirectML** — PyTorch backend supports Intel Arc and DirectML
- **Docker + Web Deployment** ([#161](https://github.com/jamiepine/voicebox/pull/161)) — 3-stage build, non-root runtime, health checks
- **Whisper Turbo** — Added `openai/whisper-large-v3-turbo` as a transcription model option

### Model Management ([#268](https://github.com/jamiepine/voicebox/pull/268))

Per-model unload, custom models directory, model folder migration, download cancel/clear UI ([#238](https://github.com/jamiepine/voicebox/pull/238)), restructured settings UI.

### Security & Reliability

- CORS hardening ([#88](https://github.com/jamiepine/voicebox/pull/88))
- Network access toggle ([#133](https://github.com/jamiepine/voicebox/pull/133))
- Offline crash fix ([#152](https://github.com/jamiepine/voicebox/pull/152))
- Atomic audio saves ([#263](https://github.com/jamiepine/voicebox/pull/263))
- Filesystem health endpoint
- Chatterbox float64 dtype fix ([#264](https://github.com/jamiepine/voicebox/pull/264))

### Accessibility ([#243](https://github.com/jamiepine/voicebox/pull/243))

Screen reader support, keyboard navigation, state-aware `aria-label` attributes on all interactive controls.

### UI Polish

- Redesigned landing page ([#274](https://github.com/jamiepine/voicebox/pull/274))
- Voices tab overhaul with inline inspector
- Responsive layout improvements
- Duplicate profile name validation ([#175](https://github.com/jamiepine/voicebox/pull/175))

### Community Contributors

[@haosenwang1018](https://github.com/haosenwang1018), [@Balneario-de-Cofrentes](https://github.com/Balneario-de-Cofrentes), [@ageofalgo](https://github.com/ageofalgo), [@mikeswann](https://github.com/mikeswann), [@rayl15](https://github.com/rayl15), [@mpecanha](https://github.com/mpecanha), [@ways2read](https://github.com/ways2read), [@ieguiguren](https://github.com/ieguiguren), [@Vaibhavee89](https://github.com/Vaibhavee89), [@pandego](https://github.com/pandego), [@luminest-llc](https://github.com/luminest-llc)

## [0.1.13] - 2026-02-23

### Stability and reliability

- [#95](https://github.com/jamiepine/voicebox/pull/95) Fix: selecting 0.6B model still downloads and uses 1.7B
- [#93](https://github.com/jamiepine/voicebox/pull/93) fix(mlx): bundle native libs and broaden error handling for Apple Silicon
- [#79](https://github.com/jamiepine/voicebox/pull/79) fix: handle non-ASCII filenames in Content-Disposition headers
- [#78](https://github.com/jamiepine/voicebox/pull/78) fix: guard getUserMedia call against undefined mediaDevices in non-secure contexts
- [#77](https://github.com/jamiepine/voicebox/pull/77) fix: await for confirmation before deleting voices and channels
- [#128](https://github.com/jamiepine/voicebox/pull/128) fix: resolve multiple issues (#96, #119, #111, #108, #121, #125, #127)
- [#40](https://github.com/jamiepine/voicebox/pull/40) Fix: audio export path resolution

### Build and packaging

- [#122](https://github.com/jamiepine/voicebox/pull/122) fix(web): add @tailwindcss/vite plugin to web config
- [#126](https://github.com/jamiepine/voicebox/pull/126) Create requirements.txt

### UX and docs

- [#44](https://github.com/jamiepine/voicebox/pull/44) Enhances floating generate box UX
- [#57](https://github.com/jamiepine/voicebox/pull/57) chore: updates repo URL in README
- [#146](https://github.com/jamiepine/voicebox/pull/146) Add Spacebot banner to landing page
- [#1](https://github.com/jamiepine/voicebox/pull/1) Improvements

## [0.1.12] - 2026-01-31

### Model Download UX Overhaul

- Real-time download progress tracking with accurate percentage and speed info
- No more downloading notifications during generation even when its not downloading
- Better error handling and status reporting throughout the download process

### Other Improvements

- Enhanced health check endpoint with GPU type information
- Improved model caching verification
- More reliable SSE progress updates
- Actual update notifications — no need to manually check in settings anymore

## [0.1.11] - 2026-01-30

- Fixed transcriptions on MLX
- Fixed model download progress (finally)

## [0.1.10] - 2026-01-30

### Faster generation on Apple Silicon

Massive speed gains, from around 20s per generation to 2-3s. Added native MLX backend support for Apple Silicon, providing significantly faster TTS and STT generation on M-series macOS machines.

- **MLX Backend** — New backend implementation optimized for Apple Silicon using MLX framework
- **Dynamic Backend Selection** — Automatically detects platform and selects between MLX (macOS) and PyTorch (other platforms)
- Refactored TTS and STT logic into modular backend implementations
- Updated build process to include MLX-specific dependencies for macOS builds

## [0.1.9] - 2026-01-30

### Improved voice profile creation flow

- Voice create drafts: No longer lose work if you close the modal
- Fixed whisper only transcribing English or Chinese, now has support for all languages

### Improved Stories editor

- Added spacebar for play/pause
- Timeline now auto-scrolls to follow playhead during playback
- Fixed misalignment of the items with mouse when picking up
- Fixed hitbox for selecting an item
- Fixed playhead jumping forward when pressing play

### Generation box improvements

- Instruct mode no longer wipes prompt text
- Improved UI cleanliness

### Misc

- Fixed "Model downloading" toast during generation when model is already downloaded

## [0.1.8] - 2026-01-29

### Model Download Timeout Issues

Fixed critical issue where model downloads would fail with "Failed to fetch" errors on Windows. Refactored download endpoints to return immediately and continue downloads in background.

### Cross-Platform Cache Path Issues

Fixed hardcoded `~/.cache/huggingface/hub` paths that don't work on Windows. All cache paths now use `hf_constants.HF_HUB_CACHE` for proper cross-platform support.

### Windows Process Management

- Added `/shutdown` endpoint for graceful server shutdown on Windows
- Added `gpu_type` field to health check response

## [0.1.7] - 2026-01-29

- Trim and split audio clips in Story Editor
- Auto-activation of stories in Story Editor with visible playhead
- Conditional auto-play support in AudioPlayer for better user control
- Refactored audio loading across HistoryTable, SampleList, and generation forms
- Audio now only auto-plays when explicitly intended, preventing unexpected playback

## [0.1.6] - 2026-01-29

### Introducing Stories

A full voice editor for composing podcasts and generated conversations.

- **Stories Editor** — Create multi-voice narratives, podcasts, or conversations with a timeline-based editor
- Compose tracks with different voices
- Edit and arrange audio segments inline
- Build generated conversations with multiple participants
- **Improved Voice Generation UI** — Auto-resizing input, default voice selection, better layout
- **Track Editor Integration** — Inline track editing within story items

## [0.1.5] - 2026-01-28

Fixed recording length limit at 0:29 to auto stop instead of passing the limit and getting an error, which would cause users to lose their recording.

## [0.1.4] - 2026-01-28

- Audio channel management system
- Native audio playback handling in AudioPlayer component
- Refactored ConnectionForm and Checkbox components
- Improved layout consistency and responsiveness
- Added safe area constants for better responsive design

## [0.1.3] - 2026-01-27

- Improved the generate textbox
- Maybe fixed Windows autoupdate restarting entire computer

## [0.1.2] - 2026-01-27

### Audio Capture & Format Conversion

- Added audio format conversion util
- Enhanced system audio capture on macOS and Windows
- Improved audio recording hooks
- Added audio input entitlement for macOS
- Added audio capture tests

### Update System

- Enhanced auto-updater functionality and update status display

## [0.1.1] - 2026-01-27

### Platform Support

- **macOS Audio Capture** — Native audio capture support for sample creation
- **Windows Audio Capture** — WASAPI implementation with improved thread safety
- **Linux Support** — Temporarily removed builds due to runner disk space constraints

### Audio Features

- Play/pause for audio samples across all components
- Three new sample components: Recording, System capture, Upload with drag-and-drop
- Audio validation, error handling, and consistent cleanup

### Voice Profile Management

- Profile import with file size validation (100MB limit)
- Enhanced profile form with new audio sample components
- Drag-and-drop support for audio file uploads

### Server Management

- Changed default URL from `localhost:8000` to `127.0.0.1:17493`
- Server reuse logic, "keep server running" preference, orphaned process handling

### Build & Release

- Added `.bumpversion.cfg` for automated version management
- Enhanced icon generation script for multi-size Windows icons

### Bug Fixes

- Fixed date formatting for timezone-less date strings
- Fixed getLatestRelease file filtering
- Improved audio duration metadata on Windows

## [0.1.0] - 2026-01-27

The first public release of Voicebox — an open-source voice synthesis studio powered by Qwen3-TTS.

### Voice Cloning with Qwen3-TTS

- Automatic model download from HuggingFace
- Multiple model sizes (1.7B and 0.6B)
- Voice prompt caching for instant regeneration
- English and Chinese support

### Voice Profile Management

- Create profiles from audio files or record directly in the app
- Multiple samples per profile for higher quality cloning
- Import/Export profiles
- Automatic transcription via Whisper

### Speech Generation

- Simple text-to-speech with profile selection
- Seed control for reproducible generations
- Long-form support up to 5,000 characters

### Generation History

- Full history with metadata
- Search by text content
- Inline playback and download

### Flexible Deployment

- Local mode with bundled backend
- Remote mode for GPU servers on your network
- One-click server setup

### Desktop Experience

- Built with Tauri v2 (Rust) — native performance, not Electron
- Cross-platform: macOS and Windows
- No Python installation required

### Tech Stack

Tauri v2, React, TypeScript, Tailwind CSS, FastAPI, Qwen3-TTS, Whisper, SQLite

[Unreleased]: https://github.com/jamiepine/voicebox/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/jamiepine/voicebox/compare/v0.7.3...v0.8.0
[0.7.3]: https://github.com/jamiepine/voicebox/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/jamiepine/voicebox/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/jamiepine/voicebox/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/jamiepine/voicebox/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/jamiepine/voicebox/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/jamiepine/voicebox/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/jamiepine/voicebox/compare/v0.4.5...v0.5.0
[0.4.5]: https://github.com/jamiepine/voicebox/compare/v0.4.4...v0.4.5
[0.4.4]: https://github.com/jamiepine/voicebox/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/jamiepine/voicebox/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/jamiepine/voicebox/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/jamiepine/voicebox/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/jamiepine/voicebox/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/jamiepine/voicebox/compare/v0.2.3...v0.3.0
[0.2.3]: https://github.com/jamiepine/voicebox/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/jamiepine/voicebox/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/jamiepine/voicebox/compare/v0.1.13...v0.2.1
[0.1.13]: https://github.com/jamiepine/voicebox/compare/v0.1.12...v0.1.13
[0.1.12]: https://github.com/jamiepine/voicebox/compare/v0.1.11...v0.1.12
[0.1.11]: https://github.com/jamiepine/voicebox/compare/v0.1.10...v0.1.11
[0.1.10]: https://github.com/jamiepine/voicebox/compare/v0.1.9...v0.1.10
[0.1.9]: https://github.com/jamiepine/voicebox/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/jamiepine/voicebox/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/jamiepine/voicebox/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/jamiepine/voicebox/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/jamiepine/voicebox/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/jamiepine/voicebox/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/jamiepine/voicebox/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/jamiepine/voicebox/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/jamiepine/voicebox/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/jamiepine/voicebox/releases/tag/v0.1.0
