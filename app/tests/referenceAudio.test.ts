import { describe, expect, test } from 'bun:test';
import {
  formatClipSeconds,
  isReferenceAudioTooLong,
  MAX_REFERENCE_AUDIO_SECONDS,
  REFERENCE_AUDIO_RECORDING_LIMIT_SECONDS,
} from '../src/lib/utils/referenceAudio';

describe('reference audio length limit', () => {
  test('accepts clips up to 30.5 s', () => {
    for (const duration of [2, 29.9, 30, 30.02, 30.3, 30.5]) {
      expect(isReferenceAudioTooLong(duration)).toBe(false);
    }
  });

  test('rejects clips longer than 30.5 s', () => {
    for (const duration of [30.51, 30.8, 31, 45]) {
      expect(isReferenceAudioTooLong(duration)).toBe(true);
    }
  });

  test('recorders stop before the limit', () => {
    expect(REFERENCE_AUDIO_RECORDING_LIMIT_SECONDS).toBeLessThan(MAX_REFERENCE_AUDIO_SECONDS);
  });
});

describe('formatClipSeconds', () => {
  test('shows one decimal place', () => {
    expect(formatClipSeconds(30.8, 'en')).toBe('30.8');
    expect(formatClipSeconds(12.25, 'en')).toBe('12.3');
  });

  test('rounds up so a rejected clip never reads as 30.5', () => {
    expect(formatClipSeconds(30.51, 'en')).toBe('30.6');
    expect(formatClipSeconds(30.5000001, 'en')).toBe('30.6');
  });

  test('does not inflate exact tenths', () => {
    expect(formatClipSeconds(1.1, 'en')).toBe('1.1');
    expect(formatClipSeconds(30.8, 'en')).toBe('30.8');
  });

  test('omits the decimal for whole seconds', () => {
    expect(formatClipSeconds(MAX_REFERENCE_AUDIO_SECONDS, 'en')).toBe('30');
  });

  test('uses the locale decimal separator', () => {
    expect(formatClipSeconds(30.8, 'fr')).toBe('30,8');
  });
});
