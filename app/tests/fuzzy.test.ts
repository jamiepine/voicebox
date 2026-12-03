import { describe, expect, test } from 'bun:test';
import { matchScore, normalize, rankItems, textContainsQuery } from '../src/lib/utils/fuzzy';

const generate = {
  label: 'Generate speech',
  keywords: ['tts', 'speak', 'say', 'text to speech'],
};
const models = { label: 'Download a model…', keywords: ['install', 'engine'] };
const settings = { label: 'Open settings', keywords: ['preferences'] };

describe('fuzzy matching', () => {
  test('prefix, synonym and subsequence queries all find Generate', () => {
    for (const query of ['gen', 'tts', 'speak', 'gnrt', 'text speech']) {
      expect(matchScore(query, generate)).toBeGreaterThan(0);
    }
  });

  test('unrelated queries do not match', () => {
    expect(matchScore('zebra', generate)).toBe(0);
    expect(matchScore('tts', settings)).toBe(0);
  });

  test('every token must match', () => {
    expect(matchScore('gen zebra', generate)).toBe(0);
    expect(matchScore('open set', settings)).toBeGreaterThan(0);
  });

  test('a label match outranks a synonym match', () => {
    const viaKeyword = { label: 'Something else', keywords: ['generate'] };
    expect(matchScore('generate', generate)).toBeGreaterThan(matchScore('generate', viaKeyword));
  });

  test('word prefixes outrank scattered letters', () => {
    expect(matchScore('set', settings)).toBeGreaterThan(matchScore('stg', settings));
  });

  test('single letters only match the start of a word', () => {
    expect(matchScore('g', generate)).toBeGreaterThan(0);
    expect(matchScore('s', generate)).toBeGreaterThan(0);
    expect(matchScore('z', generate)).toBe(0);
    expect(matchScore('e', { label: 'Open' })).toBe(0);
  });

  test('ignores case and diacritics', () => {
    expect(matchScore('CAFE', { label: 'Café' })).toBeGreaterThan(0);
    expect(normalize('  Foo-Bar_baz ')).toBe('foo bar baz');
  });

  test('empty query keeps everything in the original order', () => {
    const items = [generate, models, settings];
    expect(rankItems('', items)).toEqual(items);
    expect(rankItems('   ', items)).toEqual(items);
  });

  test('ranking filters and orders by score, ties keep input order', () => {
    const items = [models, settings, generate];
    expect(rankItems('gen', items)[0]).toBe(generate);
    expect(rankItems('gen', items)).not.toContain(settings);
    const a = { label: 'Alpha' };
    const b = { label: 'Alpine' };
    expect(rankItems('al', [a, b])).toEqual([a, b]);
  });

  test('detail text matches, but weaker than the label', () => {
    const withDetail = { label: 'General', detail: 'Settings' };
    const labelled = { label: 'Settings' };
    expect(matchScore('settings', withDetail)).toBeGreaterThan(0);
    expect(matchScore('settings', labelled)).toBeGreaterThan(matchScore('settings', withDetail));
  });

  test('textContainsQuery needs every token as a substring', () => {
    expect(textContainsQuery('chunk limit', 'Chunk size limit for long scripts')).toBe(true);
    expect(textContainsQuery('chunk zebra', 'Chunk size limit')).toBe(false);
    expect(textContainsQuery('', 'anything')).toBe(true);
  });
});
