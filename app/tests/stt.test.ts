import { describe, expect, test } from 'bun:test';
import {
  PARAKEET_LANGUAGES,
  PARAKEET_MODEL,
  sttModelLabel,
  sttSupportsLanguage,
} from '../src/lib/constants/stt';

describe('speech-to-text model languages', () => {
  test('Whisper takes every language', () => {
    for (const language of ['ja', 'zh', 'ar', 'en', null, 'auto']) {
      expect(sttSupportsLanguage('turbo', language)).toBe(true);
    }
  });

  test('Parakeet takes its 25 European languages and auto-detect', () => {
    expect(PARAKEET_LANGUAGES.size).toBe(25);
    for (const language of ['en', 'de', 'uk', 'pt-BR', null, 'auto']) {
      expect(sttSupportsLanguage(PARAKEET_MODEL, language)).toBe(true);
    }
  });

  test('Parakeet refuses languages outside its set', () => {
    for (const language of ['ja', 'zh', 'ko', 'ar', 'hi', 'he', 'tr', 'no']) {
      expect(sttSupportsLanguage(PARAKEET_MODEL, language)).toBe(false);
    }
  });

  test('labels', () => {
    expect(sttModelLabel('turbo')).toBe('Turbo');
    expect(sttModelLabel(PARAKEET_MODEL)).toBe('Parakeet v3');
  });
});

describe('language names', () => {
  test('a tag Intl cannot format falls back to the stored value', async () => {
    const { dubLanguageName } = await import('../src/lib/hooks/useDub');
    expect(dubLanguageName('uk', 'en')).toBe('Ukrainian');
    expect(dubLanguageName(' uk_UA', 'en')).toBe(' uk_UA');
  });
});
