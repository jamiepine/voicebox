import { describe, expect, test } from 'bun:test';
import type { EngineCapabilities } from '../src/lib/api/types';
import {
  engineHas,
  formatAudioLength,
  formatSampleRate,
  isEngineCapabilityFilter,
  isPresetOnly,
  languagesFor,
  performedTags,
  realTimeFactor,
  supportsInstruct,
  tagsReadAloud,
} from '../src/lib/utils/engineCapabilities';

function caps(partial: Partial<EngineCapabilities>): EngineCapabilities {
  return {
    engine: 'x',
    display_name: 'X',
    models: [{ model_name: 'x', display_name: 'X', model_size: null, languages: ['en'] }],
    instruct: false,
    instruct_style: null,
    paralinguistic_tags: [],
    voice_types: ['cloned'],
    unavailable_reason: null,
    ...partial,
  };
}

const VOCAB = ['laugh', 'sigh', 'clear throat'];

describe('engine capabilities', () => {
  test('instruct follows the server, with the app list as a stand-in', () => {
    expect(supportsInstruct(caps({ instruct: true }), 'qwen')).toBe(true);
    expect(supportsInstruct(caps({ instruct: false }), 'omnivoice')).toBe(false);
    expect(supportsInstruct(undefined, 'omnivoice')).toBe(true);
    expect(supportsInstruct(undefined, 'kokoro')).toBe(false);
  });

  test('tags read aloud are the known ones the engine does not perform', () => {
    const none = performedTags(caps({}), 'kokoro', VOCAB);
    expect(
      tagsReadAloud('Ha [laugh] then [Clear Throat] and [laugh] [unknown]', VOCAB, none),
    ).toEqual(['laugh', 'clear throat']);
    const all = performedTags(caps({ paralinguistic_tags: VOCAB }), 'chatterbox_turbo', VOCAB);
    expect(tagsReadAloud('Ha [laugh]', VOCAB, all)).toEqual([]);
    expect(performedTags(undefined, 'chatterbox_turbo', VOCAB).has('sigh')).toBe(true);
  });

  test('preset-only engines get the preset picker', () => {
    expect(isPresetOnly(caps({ voice_types: ['preset'] }))).toBe(true);
    expect(isPresetOnly(caps({ voice_types: ['cloned', 'preset'] }))).toBe(false);
    expect(isPresetOnly(undefined)).toBe(false);
  });

  test('languages follow the model size', () => {
    const tada = caps({
      models: [
        { model_name: 'tada-1b', display_name: '1B', model_size: '1B', languages: ['en'] },
        { model_name: 'tada-3b-ml', display_name: '3B', model_size: '3B', languages: ['en', 'de'] },
      ],
    });
    expect(languagesFor(tada, '3B')).toEqual(['en', 'de']);
    expect(languagesFor(tada, '1B')).toEqual(['en']);
    expect(languagesFor(undefined, '1B')).toBeUndefined();
  });

  test('Models filters', () => {
    expect(isEngineCapabilityFilter('tags')).toBe(true);
    expect(isEngineCapabilityFilter('nope')).toBe(false);
    expect(engineHas(caps({ voice_types: ['designed'] }), 'design')).toBe(true);
    expect(engineHas(caps({ paralinguistic_tags: ['laugh'] }), 'tags')).toBe(true);
    expect(engineHas(caps({}), 'instruct')).toBe(false);
  });

  test('render metadata', () => {
    expect(formatSampleRate(24000)).toBe('24 kHz');
    expect(formatSampleRate(44100)).toBe('44.1 kHz');
    expect(realTimeFactor(12, 4)).toBe(3);
    expect(realTimeFactor(1, 0)).toBeNull();
    expect(formatAudioLength(4.21)).toBe('4.2s');
    expect(formatAudioLength(83)).toBe('1m 23s');
  });
});
