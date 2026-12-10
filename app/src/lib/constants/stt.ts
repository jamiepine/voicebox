import type { SttModel } from '@/lib/api/types';

/** The Parakeet speech-to-text model id (NVIDIA Parakeet TDT 0.6B v3). */
export const PARAKEET_MODEL = 'parakeet-v3' as const;

/** Whisper sizes, smallest first. */
export const WHISPER_SIZES = ['base', 'small', 'medium', 'large', 'turbo'] as const;

/**
 * The 25 European languages Parakeet transcribes. Mirrors
 * PARAKEET_LANGUAGES in backend/backends/__init__.py; the backend refuses any
 * other language for Parakeet, so the pickers disable those combinations.
 */
export const PARAKEET_LANGUAGES: ReadonlySet<string> = new Set([
  'bg',
  'cs',
  'da',
  'de',
  'el',
  'en',
  'es',
  'et',
  'fi',
  'fr',
  'hr',
  'hu',
  'it',
  'lt',
  'lv',
  'mt',
  'nl',
  'pl',
  'pt',
  'ro',
  'ru',
  'sk',
  'sl',
  'sv',
  'uk',
]);

/** Whether `model` can transcribe `language` (null or 'auto' means auto-detect, which every model takes). */
export function sttSupportsLanguage(model: string, language: string | null | undefined): boolean {
  if (model !== PARAKEET_MODEL || !language || language === 'auto') return true;
  return PARAKEET_LANGUAGES.has(language.replace('_', '-').split('-')[0].toLowerCase());
}

/** Short display name of an STT model id: "Turbo", "Parakeet v3". */
export function sttModelLabel(model: SttModel | string): string {
  if (model === PARAKEET_MODEL) return 'Parakeet v3';
  return model.charAt(0).toUpperCase() + model.slice(1);
}
