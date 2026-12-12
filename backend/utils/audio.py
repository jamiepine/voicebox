"""
Audio processing utilities.
"""

import math
import numpy as np
import soundfile as sf
import librosa
from typing import Tuple, Optional


def normalize_audio(
    audio: np.ndarray,
    target_db: float = -20.0,
    peak_limit: float = 0.85,
) -> np.ndarray:
    """
    Normalize audio to target loudness with peak limiting.
    
    Args:
        audio: Input audio array
        target_db: Target RMS level in dB
        peak_limit: Peak limit (0.0-1.0)
        
    Returns:
        Normalized audio array
    """
    # Convert to float32
    audio = audio.astype(np.float32)
    
    # Calculate current RMS
    rms = np.sqrt(np.mean(audio**2))
    
    # Calculate target RMS
    target_rms = 10**(target_db / 20)
    
    # Apply gain
    if rms > 0:
        gain = target_rms / rms
        audio = audio * gain
    
    # Peak limiting
    audio = np.clip(audio, -peak_limit, peak_limit)
    
    return audio


def load_audio(
    path: str,
    sample_rate: int = 24000,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Load audio file with normalization.
    
    Args:
        path: Path to audio file
        sample_rate: Target sample rate
        mono: Convert to mono
        
    Returns:
        Tuple of (audio_array, sample_rate)
    """
    audio, sr = librosa.load(path, sr=sample_rate, mono=mono)
    return audio, sr


def save_audio(
    audio: np.ndarray,
    path: str,
    sample_rate: int = 24000,
) -> None:
    """
    Save audio file with atomic write and error handling.

    Writes to a temporary file first, then atomically renames to the
    target path.  This prevents corrupted/partial WAV files if the
    process is interrupted mid-write.

    Args:
        audio: Audio array
        path: Output path
        sample_rate: Sample rate

    Raises:
        OSError: If file cannot be written
    """
    from pathlib import Path
    import os

    temp_path = f"{path}.tmp"
    try:
        # Ensure parent directory exists
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        # Write to temporary file first (explicit format since .tmp
        # extension is not recognised by soundfile)
        sf.write(temp_path, audio, sample_rate, format='WAV')

        # Atomic rename to final path
        os.replace(temp_path, path)

    except Exception as e:
        # Clean up temp file on failure
        try:
            if Path(temp_path).exists():
                Path(temp_path).unlink()
        except Exception:
            pass  # Best effort cleanup

        raise OSError(f"Failed to save audio to {path}: {e}") from e


def quiet_cut_bounds(audio: np.ndarray, sr: int, window: float, search: float) -> list[tuple[int, int]]:
    """Sample ranges of about ``window`` seconds, cut at the quietest 100 ms within ``search`` seconds of each boundary."""
    total = len(audio)
    step = int(window * sr)
    if total <= step + int(search * sr):
        return [(0, total)]
    frame = int(0.1 * sr)
    bounds: list[tuple[int, int]] = []
    start = 0
    while total - start > step + int(search * sr):
        target = start + step
        lo, hi = max(start + frame, target - int(search * sr)), min(total - frame, target + int(search * sr))
        region = audio[lo:hi]
        n = len(region) // frame
        if n > 0:
            energy = (region[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
            cut = lo + int(np.argmin(energy)) * frame + frame // 2
        else:
            cut = target
        bounds.append((start, cut))
        start = cut
    bounds.append((start, total))
    return bounds


def has_tts_runaway(
    audio: np.ndarray,
    sample_rate: int = 24000,
    frame_ms: int = 20,
    silence_threshold_db: float = -40.0,
    max_internal_silence_ms: int = 2000,
) -> bool:
    """Detect speech followed by a long silence and then more output.

    This shape is a reliable signal that a TTS model missed EOS and resumed
    with hallucinated speech or codec noise. Leading and trailing silence do
    not count because they are not bounded by non-silent audio.
    """
    frame_len = int(sample_rate * frame_ms / 1000)
    if frame_len == 0 or len(audio) < frame_len:
        return False

    n_frames = len(audio) // frame_len
    threshold_linear = 10 ** (silence_threshold_db / 20)
    max_silence_frames = int(max_internal_silence_ms / frame_ms)
    seen_speech = False
    consecutive_silence = 0

    for i in range(n_frames):
        frame = audio[i * frame_len : (i + 1) * frame_len]
        is_speech = np.sqrt(np.mean(frame**2)) >= threshold_linear
        if is_speech:
            if seen_speech and consecutive_silence >= max_silence_frames:
                return True
            seen_speech = True
            consecutive_silence = 0
        elif seen_speech:
            consecutive_silence += 1

    return False


def trim_tts_output(
    audio: np.ndarray,
    sample_rate: int = 24000,
    frame_ms: int = 20,
    silence_threshold_db: float = -40.0,
    min_silence_ms: int = 200,
    max_internal_silence_ms: int | None = 1000,
    fade_ms: int = 30,
    min_continuation_ms: int = 1500,
) -> np.ndarray:
    """
    Trim trailing silence and post-silence hallucination from TTS output.

    Chatterbox sometimes produces ``[speech][silence][hallucinated noise]``.
    This detects internal silence gaps longer than *max_internal_silence_ms*
    and cuts the audio there only when less than *min_continuation_ms* of
    speech remains. It then trims trailing silence and applies a short cosine
    fade-out.

    Args:
        audio: Input audio array (mono float32)
        sample_rate: Sample rate in Hz
        frame_ms: Frame size for RMS energy calculation
        silence_threshold_db: dB threshold below which a frame is silence
        min_silence_ms: Minimum trailing silence to keep
        max_internal_silence_ms: Minimum silence gap to consider for an
            internal cut. The gap is kept when at least
            ``min_continuation_ms`` of speech follows it. ``None`` disables
            the internal cut and only trims the edges.
        fade_ms: Cosine fade-out duration in ms
        min_continuation_ms: Minimum remaining speech duration required to
            keep a long internal silence gap.

    Returns:
        Trimmed audio array
    """
    frame_len = int(sample_rate * frame_ms / 1000)
    if frame_len == 0 or len(audio) < frame_len:
        return audio

    n_frames = len(audio) // frame_len
    threshold_linear = 10 ** (silence_threshold_db / 20)

    # Compute per-frame RMS
    rms = np.array(
        [
            np.sqrt(np.mean(audio[i * frame_len : (i + 1) * frame_len] ** 2))
            for i in range(n_frames)
        ]
    )
    is_speech = rms >= threshold_linear

    # Find first speech frame
    first_speech = 0
    for i, s in enumerate(is_speech):
        if s:
            first_speech = max(0, i - 1)  # keep 1 frame padding
            break

    # Walk forward from first speech; cut at long internal silence gaps
    cut_frame = n_frames
    if max_internal_silence_ms is not None:
        max_silence_frames = int(max_internal_silence_ms / frame_ms)
        speech_suffix_frames = np.cumsum(is_speech[::-1])[::-1]
        i = first_speech
        while i < n_frames:
            if is_speech[i]:
                i += 1
                continue

            silence_start = i
            while i < n_frames and not is_speech[i]:
                i += 1

            if i - silence_start < max_silence_frames:
                continue

            speech_after_frames = speech_suffix_frames[i] if i < n_frames else 0
            if speech_after_frames * frame_ms >= min_continuation_ms:
                continue

            cut_frame = silence_start
            break

    # Trim trailing silence from the cut point
    min_silence_frames = int(min_silence_ms / frame_ms)
    end_frame = cut_frame
    while end_frame > first_speech and not is_speech[end_frame - 1]:
        end_frame -= 1
    # Keep a short tail
    end_frame = min(end_frame + min_silence_frames, cut_frame)

    # Convert frames back to samples
    start_sample = first_speech * frame_len
    end_sample = min(end_frame * frame_len, len(audio))

    trimmed = audio[start_sample:end_sample].copy()

    # Cosine fade-out
    fade_samples = int(sample_rate * fade_ms / 1000)
    if fade_samples > 0 and len(trimmed) > fade_samples:
        fade = np.cos(np.linspace(0, np.pi / 2, fade_samples)) ** 2
        trimmed[-fade_samples:] *= fade

    return trimmed


def preprocess_reference_audio(
    audio: np.ndarray,
    sample_rate: int,
    peak_target: float = 0.95,
    trim_top_db: float = 40.0,
    edge_padding_ms: int = 100,
) -> np.ndarray:
    """
    Clean up a reference-audio sample before validation/storage.

    Removes DC offset, trims leading/trailing silence, and caps the peak so a
    slightly-hot recording doesn't get rejected downstream as "clipping". The
    goal is to accept reasonable real-world recordings — not to repair badly
    distorted ones. True clipping artifacts inside the waveform can't be
    recovered by peak scaling and will still sound bad.

    Args:
        audio: Mono audio array.
        sample_rate: Sample rate of ``audio`` in Hz.
        peak_target: Peak amplitude cap in [0, 1]. Applied only if the input
            peak exceeds this value.
        trim_top_db: Silence threshold for edge trimming, in dB below peak.
            40 dB sits below normal speech dynamic range (≈30 dB) so soft
            trailing syllables are preserved, while still catching obvious
            leading/trailing silence. Lower values are more aggressive;
            librosa's own default is 60.
        edge_padding_ms: Milliseconds of padding to add back at each edge
            *only if* trimming shortened the waveform, so TTS engines have a
            brief silence to anchor on without ever making the output longer
            than the input.

    Returns:
        Preprocessed audio array (float32).
    """
    audio = audio.astype(np.float32, copy=False)

    if audio.size == 0:
        return audio

    audio = audio - float(np.mean(audio))

    trimmed, _ = librosa.effects.trim(audio, top_db=trim_top_db)
    if 0 < trimmed.size < audio.size:
        pad_each = int(sample_rate * edge_padding_ms / 1000)
        # Never pad past the original length — for near-max-duration uploads
        # an unconditional pad would push them over the 30 s ceiling and
        # trigger a spurious "too long" rejection.
        headroom = (audio.size - trimmed.size) // 2
        pad = min(pad_each, max(headroom, 0))
        if pad > 0:
            trimmed = np.pad(trimmed, (pad, pad), mode="constant")
        audio = trimmed

    peak = float(np.abs(audio).max())
    rms = float(np.sqrt(np.mean(audio**2)))
    if peak > peak_target and peak > 0:
        audio = audio * (peak_target / peak)
    elif 1e-4 < peak <= peak_target and 0 < rms < 0.05:
        # Boost quiet hardware recordings (e.g. unboosted WASAPI Exclusive Mode
        # 24-bit DMIC captures) toward -22 dBFS RMS without exceeding peak_target.
        gain = min(0.08 / rms, peak_target / peak, 40.0)
        if gain > 1.0:
            audio = np.clip(audio * gain, -peak_target, peak_target)

    return audio


REFERENCE_DURATION_TOLERANCE_SECONDS = 0.5
"""Slack allowed above ``max_duration``.

Container metadata, resampling and the frontend WebM-to-WAV conversion can
make a clip trimmed or recorded to exactly the limit decode a few hundred
milliseconds longer. Mirrors ``REFERENCE_AUDIO_TOLERANCE_SECONDS`` in
``app/src/lib/utils/referenceAudio.ts``.
"""


def validate_reference_audio(
    audio_path: str,
    min_duration: float = 2.0,
    max_duration: float = 30.0,
    min_rms: float = 0.01,
) -> Tuple[bool, Optional[str]]:
    """
    Validate reference audio for voice cloning.

    Args:
        audio_path: Path to audio file
        min_duration: Minimum duration in seconds
        max_duration: Maximum duration in seconds
        min_rms: Minimum RMS level

    Returns:
        Tuple of (is_valid, error_message)
    """
    result = validate_and_load_reference_audio(
        audio_path, min_duration, max_duration, min_rms
    )
    return (result[0], result[1])


def validate_and_load_reference_audio(
    audio_path: str,
    min_duration: float = 2.0,
    max_duration: float = 30.0,
    min_rms: float = 0.01,
) -> Tuple[bool, Optional[str], Optional[np.ndarray], Optional[int]]:
    """
    Validate and load reference audio in a single pass.

    Applies :func:`preprocess_reference_audio` before checks so that
    slightly-hot recordings aren't rejected as clipping. Duration and RMS
    checks run on the preprocessed waveform.

    Returns:
        Tuple of (is_valid, error_message, audio_array, sample_rate)
    """
    try:
        audio, sr = load_audio(audio_path)
        audio = preprocess_reference_audio(audio, sr)
        duration = len(audio) / sr

        if duration < min_duration:
            return False, f"Audio too short (minimum {min_duration} seconds)", None, None
        if duration > max_duration + REFERENCE_DURATION_TOLERANCE_SECONDS:
            return (
                False,
                f"Audio too long ({math.ceil(duration * 10 - 1e-9) / 10:.1f} s, maximum {max_duration:g} s)",
                None,
                None,
            )

        rms = np.sqrt(np.mean(audio**2))
        if rms < min_rms:
            return False, "Audio is too quiet or silent", None, None

        return True, None, audio, sr
    except Exception as e:
        return False, f"Error validating audio: {str(e)}", None, None


# Qwen's in-context voice cloning continues from the reference speech codes
# *and* their transcript. A transcript that describes only part of the clip,
# or words the clip does not contain, makes the model emit a fraction of a
# second of noise or minutes of babble instead of the requested text
# (issue #1086). Read speech runs at roughly 10-20 characters per second in
# the alphabetic languages, so a transcript far outside that band cannot be a
# faithful one. CJK scripts carry a syllable per character, so each one is
# weighted like a short Latin word.
TRANSCRIPT_MIN_CHARS_PER_SECOND = 4.0
TRANSCRIPT_MAX_CHARS_PER_SECOND = 30.0
_CJK_WEIGHT = 3


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3040 <= code <= 0x30FF  # hiragana, katakana
        or 0x3400 <= code <= 0x4DBF  # CJK extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK unified ideographs
        or 0xAC00 <= code <= 0xD7AF  # hangul syllables
    )


def transcript_coverage_warning(reference_text: str, duration_s: float) -> Optional[str]:
    """Return a warning when ``reference_text`` cannot describe a clip of
    ``duration_s`` seconds, or ``None`` when its density is plausible.

    This is a sanity check on density, not a transcription check: it catches
    the catastrophic cases -- a one-line transcript for a 25 s clip, a pasted
    paragraph for a 3 s clip -- that leave the clone unusable, and says so
    in terms a user can act on. A wrong-language transcript of the right
    length still gets through.
    """
    text = " ".join((reference_text or "").split())
    if duration_s <= 0 or not text:
        return None
    weight = sum(_CJK_WEIGHT if _is_cjk(ch) else 1 for ch in text)
    rate = weight / duration_s
    if rate < TRANSCRIPT_MIN_CHARS_PER_SECOND:
        return (
            f"The transcript ({len(text)} characters) looks too short for a "
            f"{duration_s:.0f} s sample. Voice cloning needs the exact words "
            "spoken in the clip; a partial transcript produces noise or "
            "gibberish. Check that the whole clip is transcribed, in the "
            "language actually spoken."
        )
    if rate > TRANSCRIPT_MAX_CHARS_PER_SECOND:
        return (
            f"The transcript ({len(text)} characters) looks too long for a "
            f"{duration_s:.0f} s sample. Voice cloning needs only the words "
            "spoken in the clip; extra text is read out before the generated "
            "speech."
        )
    return None

