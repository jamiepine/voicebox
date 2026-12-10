//! Native microphone capture via WASAPI (Shared + Exclusive `PKEY_AudioEngine_DeviceFormat`
//! fallback) on Windows and `cpal` on macOS/Linux, encoded to 16-bit PCM WAV via `hound`.
//!
//! On Windows 11 laptops with Realtek / Intel SST microphone arrays where the OEM
//! shared-mode APO pipeline returns `0x80070057` (`E_INVALIDARG`) in both WASAPI
//! Shared Mode and WinMM `waveInOpen` (`MMSYSERR_INVALPARAM = 11`), falling back to
//! WASAPI Exclusive Mode with the endpoint's native `PKEY_AudioEngine_DeviceFormat`
//! (e.g. 24-bit PCM in 32-bit container @ 48 kHz stereo) bypasses the broken APO
//! and captures directly from the hardware endpoint.

use base64::{engine::general_purpose, Engine as _};
use hound::{WavSpec, WavWriter};
use serde::Serialize;
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use tauri::{command, State};

#[derive(Debug, Clone, Serialize)]
pub struct MicDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

struct ActiveCapture {
    id: u64,
    stop_flag: Arc<AtomicBool>,
    handle: JoinHandle<Result<(Vec<f32>, u32), String>>,
}

enum CaptureSlot {
    Idle,
    Starting,
    Running(ActiveCapture),
}

pub struct MicCaptureState {
    active: Mutex<CaptureSlot>,
    next_id: AtomicU64,
    level_bits: Arc<AtomicU32>,
}

impl MicCaptureState {
    pub fn new() -> Self {
        Self {
            active: Mutex::new(CaptureSlot::Idle),
            next_id: AtomicU64::new(1),
            level_bits: Arc::new(AtomicU32::new(0.0_f32.to_bits())),
        }
    }

    fn set_level(&self, level: f32) {
        self.level_bits.store(level.to_bits(), Ordering::Relaxed);
    }
}

fn push_mono_chunk(buf: &mut Vec<f32>, frame_samples: &[f32], channels: usize) -> f32 {
    if frame_samples.is_empty() || channels == 0 {
        return 0.0;
    }
    let start_len = buf.len();
    for frame in frame_samples.chunks(channels) {
        let mono: f32 = frame.iter().copied().sum::<f32>() / frame.len() as f32;
        buf.push(mono);
    }
    let added = &buf[start_len..];
    if added.is_empty() {
        return 0.0;
    }
    let mean = added.iter().copied().sum::<f32>() / added.len() as f32;
    let sum_sq: f32 = added
        .iter()
        .map(|&s| {
            let ac = s - mean;
            ac * ac
        })
        .sum();
    let rms = (sum_sq / added.len() as f32).sqrt();
    (rms * 900.0).min(100.0)
}

pub fn normalize_captured_samples(samples: &mut [f32]) {
    if samples.is_empty() {
        return;
    }
    let mean = samples.iter().copied().sum::<f32>() / samples.len() as f32;
    let mut sum_sq = 0.0_f32;
    let mut peak = 0.0_f32;
    for s in samples.iter_mut() {
        *s -= mean;
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += *s * *s;
    }
    let rms = (sum_sq / samples.len() as f32).sqrt();
    if peak <= 1e-5 || rms <= 1e-6 {
        return;
    }
    // Target ~0.08 RMS (-22 dBFS) and <= 0.88 peak, capped at 45x (+33 dB) gain
    // so 24-bit WASAPI Exclusive Mode captures (which bypass Windows Mic Boost APO)
    // preserve full dynamic range when quantized to 16-bit WAV.
    let desired_rms_gain = (0.08 / rms).min(45.0);
    let max_peak_gain = 0.88 / peak;
    let gain = desired_rms_gain.min(max_peak_gain).max(1.0);
    if (gain - 1.0).abs() > 1e-3 {
        for s in samples.iter_mut() {
            *s = (*s * gain).clamp(-0.95, 0.95);
        }
    }
}

#[cfg(target_os = "windows")]
mod platform_impl {
    use super::*;
    use wasapi::{
        AudioClient, Device, DeviceEnumerator, Direction, SampleType, ShareMode, StreamMode,
        TimingMode, WaveFormat,
    };
    use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_MULTITHREADED};

    pub fn list_devices() -> Result<Vec<MicDeviceInfo>, String> {
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        }
        let _com_guard = scopeguard::guard((), |_| unsafe {
            CoUninitialize();
        });

        let enumerator = DeviceEnumerator::new()
            .map_err(|e| format!("Failed to create DeviceEnumerator: {e}"))?;
        let default_id = enumerator
            .get_default_device(&Direction::Capture)
            .and_then(|d| d.get_id())
            .ok();
        let collection = enumerator
            .get_device_collection(&Direction::Capture)
            .map_err(|e| format!("Failed to enumerate capture devices: {e}"))?;

        let count = collection.get_nbr_devices().unwrap_or(0);
        let mut out = Vec::new();
        for idx in 0..count {
            if let Ok(dev) = collection.get_device_at_index(idx) {
                let id = dev.get_id().unwrap_or_else(|_| idx.to_string());
                let name = dev
                    .get_friendlyname()
                    .unwrap_or_else(|_| format!("Microphone {}", idx + 1));
                let is_default = default_id.as_deref() == Some(id.as_str());
                out.push(MicDeviceInfo {
                    id,
                    name,
                    is_default,
                });
            }
        }
        Ok(out)
    }

    fn resolve_device(
        enumerator: &DeviceEnumerator,
        wanted: Option<&str>,
    ) -> Result<Device, String> {
        if let Some(raw) = wanted
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "_default")
        {
            if let Ok(dev) = enumerator.get_device(raw) {
                return Ok(dev);
            }
            if let Ok(coll) = enumerator.get_device_collection(&Direction::Capture) {
                if let Ok(dev) = coll.get_device_with_name(raw) {
                    return Ok(dev);
                }
                if let Ok(idx) = raw.parse::<u32>() {
                    if let Ok(dev) = coll.get_device_at_index(idx) {
                        return Ok(dev);
                    }
                }
            }
        }
        enumerator
            .get_default_device(&Direction::Capture)
            .map_err(|e| format!("Failed to get default microphone: {e}"))
    }

    fn open_audio_client(device: &Device) -> Result<(AudioClient, WaveFormat), String> {
        let probe_client = device
            .get_iaudioclient()
            .map_err(|e| format!("Failed to activate IAudioClient: {e}"))?;
        let (def_period, min_period) = probe_client
            .get_device_period()
            .unwrap_or((100_000, 30_000));

        let mut errors = Vec::new();

        // 1. Try Shared Mode with mix_format first
        if let Ok(mix_fmt) = probe_client.get_mixformat() {
            for mode in [
                StreamMode::EventsShared {
                    autoconvert: false,
                    buffer_duration_hns: 0,
                },
                StreamMode::PollingShared {
                    autoconvert: false,
                    buffer_duration_hns: def_period * 4,
                },
            ] {
                if let Ok(mut client) = device.get_iaudioclient() {
                    match client.initialize_client(&mix_fmt, &Direction::Capture, &mode) {
                        Ok(()) => return Ok((client, mix_fmt)),
                        Err(e) => errors.push(format!("Shared({mode:?}): {e}")),
                    }
                }
            }
        }

        // 2. Fallback to Exclusive Mode using PKEY_AudioEngine_DeviceFormat
        // (Bypasses broken OEM / Realtek shared-mode APOs that return 0x80070057)
        let mut exclusive_formats = Vec::new();
        if let Ok(dev_fmt) = device.get_device_format() {
            exclusive_formats.push(dev_fmt);
        }
        for &(store_bits, valid_bits, stype, rate, ch) in &[
            (32usize, 24usize, SampleType::Int, 48_000usize, 2usize),
            (16, 16, SampleType::Int, 48_000, 2),
            (24, 24, SampleType::Int, 48_000, 2),
            (32, 32, SampleType::Float, 48_000, 2),
            (16, 16, SampleType::Int, 44_100, 2),
            (16, 16, SampleType::Int, 16_000, 1),
        ] {
            exclusive_formats.push(WaveFormat::new(
                store_bits, valid_bits, &stype, rate, ch, None,
            ));
        }

        for fmt in exclusive_formats {
            for mode in [
                StreamMode::EventsExclusive {
                    period_hns: def_period,
                },
                StreamMode::PollingExclusive {
                    period_hns: def_period,
                    buffer_duration_hns: def_period,
                },
                StreamMode::EventsExclusive {
                    period_hns: min_period,
                },
            ] {
                if let Ok(mut client) = device.get_iaudioclient() {
                    match client.initialize_client(&fmt, &Direction::Capture, &mode) {
                        Ok(()) => return Ok((client, fmt)),
                        Err(e) => errors.push(format!(
                            "Excl({}Hz/{}ch/{}b): {e}",
                            fmt.get_samplespersec(),
                            fmt.get_nchannels(),
                            fmt.get_validbitspersample()
                        )),
                    }
                }
            }
        }

        Err(format!(
            "Could not initialize microphone ({})",
            errors
                .first()
                .cloned()
                .unwrap_or_else(|| "unknown error".to_string())
        ))
    }

    fn decode_to_f32(
        raw: &[u8],
        store_bits: u16,
        valid_bits: u16,
        sample_type: SampleType,
        out: &mut Vec<f32>,
    ) {
        out.clear();
        match (sample_type, store_bits) {
            (SampleType::Float, 32) => {
                for chunk in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            (SampleType::Int, 16) => {
                for chunk in raw.chunks_exact(2) {
                    let s = i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / i16::MAX as f32;
                    out.push(s);
                }
            }
            (SampleType::Int, 24) => {
                for chunk in raw.chunks_exact(3) {
                    let v = ((chunk[2] as i32) << 24)
                        | ((chunk[1] as i32) << 16)
                        | ((chunk[0] as i32) << 8);
                    out.push(v as f32 / i32::MAX as f32);
                }
            }
            (SampleType::Int, 32) => {
                // WASAPI 24-bit-in-32-bit container (wBitsPerSample=32, wValidBitsPerSample=24)
                // is MSB-aligned in 32-bit signed integers; check if high byte is always sign-extension
                // of 24-bit LSB just in case.
                for chunk in raw.chunks_exact(4) {
                    let raw_i32 = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let s = if valid_bits == 24 && (chunk[0] != 0) && (raw_i32.abs() < (1 << 23)) {
                        // LSB-aligned 24-bit in 32-bit container
                        ((raw_i32 << 8) as f32) / (i32::MAX as f32)
                    } else {
                        (raw_i32 as f32) / (i32::MAX as f32)
                    };
                    out.push(s);
                }
            }
            _ => {}
        }
    }

    pub fn spawn_capture(
        device_name: Option<String>,
        stop_flag: Arc<AtomicBool>,
        level_bits: Arc<AtomicU32>,
        ready_tx: std::sync::mpsc::Sender<Result<(), String>>,
    ) -> JoinHandle<Result<(Vec<f32>, u32), String>> {
        thread::spawn(move || -> Result<(Vec<f32>, u32), String> {
            unsafe {
                let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            }
            let _com_guard = scopeguard::guard((), |_| unsafe {
                CoUninitialize();
            });

            let enumerator = DeviceEnumerator::new().map_err(|e| {
                let msg = format!("Failed to create DeviceEnumerator: {e}");
                let _ = ready_tx.send(Err(msg.clone()));
                msg
            })?;

            let device = resolve_device(&enumerator, device_name.as_deref()).map_err(|e| {
                let _ = ready_tx.send(Err(e.clone()));
                e
            })?;

            let (audio_client, format) = open_audio_client(&device).map_err(|e| {
                let _ = ready_tx.send(Err(e.clone()));
                e
            })?;

            let sample_rate = format.get_samplespersec();
            let channels = format.get_nchannels() as usize;
            let store_bits = format.get_bitspersample();
            let valid_bits = format.get_validbitspersample();
            let sample_type = format.get_subformat().unwrap_or(SampleType::Int);
            let block_align = format.get_blockalign() as usize;

            let event_handle = if audio_client.get_timing_mode() == Some(TimingMode::Events) {
                Some(audio_client.set_get_eventhandle().map_err(|e| {
                    let msg = format!("Failed to set WASAPI event handle: {e}");
                    let _ = ready_tx.send(Err(msg.clone()));
                    msg
                })?)
            } else {
                None
            };

            let buffer_frames = audio_client.get_buffer_size().unwrap_or(4800) as usize;
            let capture_client = audio_client.get_audiocaptureclient().map_err(|e| {
                let msg = format!("Failed to get IAudioCaptureClient: {e}");
                let _ = ready_tx.send(Err(msg.clone()));
                msg
            })?;

            audio_client.start_stream().map_err(|e| {
                let msg = format!("Failed to start microphone stream: {e}");
                let _ = ready_tx.send(Err(msg.clone()));
                msg
            })?;

            let _ = ready_tx.send(Ok(()));

            let mut collected = Vec::<f32>::with_capacity(sample_rate as usize * 15);
            let mut raw_buf = vec![0u8; buffer_frames.max(4800) * block_align * 2];
            let mut decoded_buf = Vec::<f32>::with_capacity(buffer_frames.max(4800) * channels);

            while !stop_flag.load(Ordering::Relaxed) {
                if let Some(ref h) = event_handle {
                    let _ = h.wait_for_event(30);
                } else {
                    thread::sleep(std::time::Duration::from_millis(15));
                }

                loop {
                    let has_frames = match audio_client.get_sharemode() {
                        Some(ShareMode::Exclusive) => true,
                        _ => match capture_client.get_next_packet_size() {
                            Ok(packets) => packets.unwrap_or(0) > 0,
                            Err(e) => {
                                let _ = audio_client.stop_stream();
                                return Err(format!("The microphone stopped working: {e}"));
                            }
                        },
                    };
                    if !has_frames {
                        break;
                    }
                    match capture_client.read_from_device(&mut raw_buf) {
                        Ok((frames_read, _info)) if frames_read > 0 => {
                            let byte_len = frames_read as usize * block_align;
                            decode_to_f32(
                                &raw_buf[..byte_len],
                                store_bits,
                                valid_bits,
                                sample_type,
                                &mut decoded_buf,
                            );
                            let lvl = push_mono_chunk(&mut collected, &decoded_buf, channels);
                            level_bits.store(lvl.to_bits(), Ordering::Relaxed);
                        }
                        Ok(_) => break,
                        Err(e) => {
                            let _ = audio_client.stop_stream();
                            return Err(format!("The microphone stopped working: {e}"));
                        }
                    }
                    if audio_client.get_sharemode() == Some(ShareMode::Exclusive) {
                        break;
                    }
                }
            }

            let _ = audio_client.stop_stream();
            Ok((collected, sample_rate))
        })
    }
}

#[cfg(not(target_os = "windows"))]
mod platform_impl {
    use super::*;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{SampleFormat, StreamConfig};

    pub fn list_devices() -> Result<Vec<MicDeviceInfo>, String> {
        let host = cpal::default_host();
        let default_name = host.default_input_device().and_then(|d| d.name().ok());
        let devices = host
            .input_devices()
            .map_err(|e| format!("Failed to enumerate input devices: {e}"))?;
        let mut out = Vec::new();
        for device in devices {
            if let Ok(name) = device.name() {
                let is_default = default_name.as_deref() == Some(name.as_str());
                out.push(MicDeviceInfo {
                    id: name.clone(),
                    name,
                    is_default,
                });
            }
        }
        Ok(out)
    }

    pub fn spawn_capture(
        device_name: Option<String>,
        stop_flag: Arc<AtomicBool>,
        level_bits: Arc<AtomicU32>,
        ready_tx: std::sync::mpsc::Sender<Result<(), String>>,
    ) -> JoinHandle<Result<(Vec<f32>, u32), String>> {
        thread::spawn(move || -> Result<(Vec<f32>, u32), String> {
            let host = cpal::default_host();
            let device = if let Some(ref wanted) = device_name {
                let wanted_trimmed = wanted.trim();
                if wanted_trimmed.is_empty() {
                    host.default_input_device()
                } else {
                    host.input_devices()
                        .map_err(|e| format!("Failed to list input devices: {e}"))?
                        .find(|d| d.name().map(|n| n == wanted_trimmed).unwrap_or(false))
                        .or_else(|| host.default_input_device())
                }
            } else {
                host.default_input_device()
            }
            .ok_or_else(|| "No microphone input device found".to_string())?;

            let supported = device.default_input_config().map_err(|e| {
                let msg = format!("Failed to read microphone config: {e}");
                let _ = ready_tx.send(Err(msg.clone()));
                msg
            })?;

            let sample_rate = supported.sample_rate().0;
            let channels = supported.channels() as usize;
            let sample_format = supported.sample_format();
            let config: StreamConfig = supported.into();

            let samples = Arc::new(Mutex::new(Vec::<f32>::with_capacity(
                sample_rate as usize * 15,
            )));
            let samples_cb = samples.clone();
            let level_cb = level_bits.clone();

            let stream_error = Arc::new(Mutex::new(None::<String>));
            let err_fn = {
                let stream_error = stream_error.clone();
                move |err: cpal::StreamError| {
                    eprintln!("[mic_capture] stream error: {err}");
                    if let Ok(mut slot) = stream_error.lock() {
                        slot.get_or_insert_with(|| err.to_string());
                    }
                }
            };

            let stream = match sample_format {
                SampleFormat::F32 => device.build_input_stream(
                    &config,
                    move |data: &[f32], _| {
                        if let Ok(mut buf) = samples_cb.lock() {
                            let lvl = push_mono_chunk(&mut buf, data, channels);
                            level_cb.store(lvl.to_bits(), Ordering::Relaxed);
                        }
                    },
                    err_fn,
                    None,
                ),
                SampleFormat::I16 => device.build_input_stream(
                    &config,
                    move |data: &[i16], _| {
                        let f32_data: Vec<f32> =
                            data.iter().map(|&s| s as f32 / i16::MAX as f32).collect();
                        if let Ok(mut buf) = samples_cb.lock() {
                            let lvl = push_mono_chunk(&mut buf, &f32_data, channels);
                            level_cb.store(lvl.to_bits(), Ordering::Relaxed);
                        }
                    },
                    err_fn,
                    None,
                ),
                SampleFormat::U16 => device.build_input_stream(
                    &config,
                    move |data: &[u16], _| {
                        let f32_data: Vec<f32> = data
                            .iter()
                            .map(|&s| (s as f32 - 32768.0) / 32768.0)
                            .collect();
                        if let Ok(mut buf) = samples_cb.lock() {
                            let lvl = push_mono_chunk(&mut buf, &f32_data, channels);
                            level_cb.store(lvl.to_bits(), Ordering::Relaxed);
                        }
                    },
                    err_fn,
                    None,
                ),
                other => {
                    let msg = format!("Unsupported microphone sample format: {other:?}");
                    let _ = ready_tx.send(Err(msg.clone()));
                    return Err(msg);
                }
            }
            .map_err(|e| {
                let msg = format!("Could not open microphone stream: {e}");
                let _ = ready_tx.send(Err(msg.clone()));
                msg
            })?;

            stream.play().map_err(|e| {
                let msg = format!("Could not start microphone stream: {e}");
                let _ = ready_tx.send(Err(msg.clone()));
                msg
            })?;

            let _ = ready_tx.send(Ok(()));

            while !stop_flag.load(Ordering::Relaxed) {
                if stream_error.lock().map(|e| e.is_some()).unwrap_or(false) {
                    break;
                }
                thread::sleep(std::time::Duration::from_millis(20));
            }

            drop(stream);
            if let Some(err) = stream_error.lock().ok().and_then(|mut e| e.take()) {
                return Err(format!("The microphone stopped working: {err}"));
            }
            let collected = std::mem::take(&mut *samples.lock().unwrap());
            Ok((collected, sample_rate))
        })
    }
}

#[command]
pub fn list_mic_devices() -> Result<Vec<MicDeviceInfo>, String> {
    platform_impl::list_devices()
}

#[command]
pub async fn start_mic_capture(
    state: State<'_, MicCaptureState>,
    device_name: Option<String>,
) -> Result<u64, String> {
    {
        let mut slot = state.active.lock().unwrap();
        if !matches!(*slot, CaptureSlot::Idle) {
            return Err("A microphone capture is already in progress".to_string());
        }
        *slot = CaptureSlot::Starting;
    }
    state.set_level(0.0);

    let id = state.next_id.fetch_add(1, Ordering::Relaxed);
    let stop_flag = Arc::new(AtomicBool::new(false));
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();

    let handle = platform_impl::spawn_capture(
        device_name,
        stop_flag.clone(),
        state.level_bits.clone(),
        ready_tx,
    );

    let outcome = ready_rx.recv();
    let mut slot = state.active.lock().unwrap();
    match outcome {
        Ok(Ok(())) => {
            *slot = CaptureSlot::Running(ActiveCapture {
                id,
                stop_flag,
                handle,
            });
            Ok(id)
        }
        Ok(Err(e)) => {
            *slot = CaptureSlot::Idle;
            let _ = handle.join();
            Err(e)
        }
        Err(_) => {
            *slot = CaptureSlot::Idle;
            let _ = handle.join();
            Err("Microphone capture thread exited unexpectedly".to_string())
        }
    }
}

#[command]
pub fn get_mic_level(state: State<'_, MicCaptureState>) -> f32 {
    f32::from_bits(state.level_bits.load(Ordering::Relaxed))
}

#[command]
pub async fn stop_mic_capture(
    state: State<'_, MicCaptureState>,
    session_id: u64,
) -> Result<String, String> {
    let active = {
        let mut slot = state.active.lock().unwrap();
        match std::mem::replace(&mut *slot, CaptureSlot::Idle) {
            CaptureSlot::Running(active) if active.id == session_id => active,
            other => {
                *slot = other;
                return Err("That microphone capture is no longer active".to_string());
            }
        }
    };

    active.stop_flag.store(true, Ordering::Relaxed);
    state.set_level(0.0);

    let (mut samples, sample_rate) = tokio::task::spawn_blocking(move || {
        active
            .handle
            .join()
            .map_err(|_| "Microphone capture thread panicked".to_string())?
    })
    .await
    .map_err(|e| format!("Failed to join microphone capture task: {e}"))??;

    normalize_captured_samples(&mut samples);

    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = WavWriter::new(&mut cursor, spec)
            .map_err(|e| format!("Failed to create WAV writer: {e}"))?;
        for s in samples {
            let clamped = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            writer
                .write_sample(clamped)
                .map_err(|e| format!("Failed to write WAV sample: {e}"))?;
        }
        writer
            .finalize()
            .map_err(|e| format!("Failed to finalize WAV: {e}"))?;
    }

    Ok(general_purpose::STANDARD.encode(cursor.into_inner()))
}

#[cfg(all(test, target_os = "windows"))]
mod tests {
    use super::platform_impl::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::Arc;

    #[test]
    fn test_winmm_open() {
        let devs = list_devices().expect("list_devices should succeed");
        println!("WASAPI capture devices: {:?}", devs);
        assert!(
            !devs.is_empty(),
            "expected at least one WASAPI input device"
        );

        let stop = Arc::new(AtomicBool::new(false));
        let lvl = Arc::new(AtomicU32::new(0));
        let (tx, rx) = std::sync::mpsc::channel();
        let h = spawn_capture(None, stop.clone(), lvl.clone(), tx);
        let res = rx.recv().expect("ready_rx should receive status");
        assert!(res.is_ok(), "spawn_capture failed to start: {:?}", res);

        std::thread::sleep(std::time::Duration::from_millis(250));
        stop.store(true, Ordering::Relaxed);
        let (mut samples, rate) = h
            .join()
            .expect("capture thread panicked")
            .expect("capture should return samples");
        super::normalize_captured_samples(&mut samples);
        let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt();
        let peak = samples.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        let nonzero = samples.iter().filter(|&&s| s != 0.0).count();
        println!(
            "Captured {} mono samples at {} Hz (normalized): rms={:.6} peak={:.6} nonzero={}/{}",
            samples.len(),
            rate,
            rms,
            peak,
            nonzero,
            samples.len(),
        );
        assert!(
            samples.len() >= (rate as usize / 10),
            "expected at least 100ms of captured audio samples, got {}",
            samples.len()
        );
    }
}
