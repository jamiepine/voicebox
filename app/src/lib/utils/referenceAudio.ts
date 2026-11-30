/** Maximum length of a voice-cloning reference sample, in seconds. */
export const MAX_REFERENCE_AUDIO_SECONDS = 30;

/**
 * Slack allowed above the maximum. Decoders, containers and the WebM-to-WAV
 * conversion can report a clip recorded or trimmed to exactly 30 s as a few
 * hundred milliseconds longer. Mirrors the backend tolerance in
 * `backend/utils/audio.py`.
 */
export const REFERENCE_AUDIO_TOLERANCE_SECONDS = 0.5;

/** In-app recorders stop one second before the limit to leave headroom. */
export const REFERENCE_AUDIO_RECORDING_LIMIT_SECONDS = MAX_REFERENCE_AUDIO_SECONDS - 1;

export function isReferenceAudioTooLong(durationSeconds: number): boolean {
  return durationSeconds > MAX_REFERENCE_AUDIO_SECONDS + REFERENCE_AUDIO_TOLERANCE_SECONDS;
}

/**
 * Format a clip length in seconds with one decimal place, rounding up so a
 * rejected clip never displays as a value inside the accepted range.
 */
export function formatClipSeconds(seconds: number, locale?: string): string {
  const roundedUp = Math.ceil(seconds * 10 - 1e-9) / 10;
  return new Intl.NumberFormat(locale, {
    minimumFractionDigits: Number.isInteger(roundedUp) ? 0 : 1,
    maximumFractionDigits: 1,
  }).format(roundedUp);
}
