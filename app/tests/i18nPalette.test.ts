import { describe, expect, test } from 'bun:test';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { SHORTCUTS } from '../src/lib/utils/shortcuts';

const localesDir = join(import.meta.dir, '../src/i18n/locales');
const locales = readdirSync(localesDir);

function flatten(value: unknown, prefix = ''): string[] {
  if (value && typeof value === 'object') {
    return Object.entries(value).flatMap(([k, v]) => flatten(v, prefix ? `${prefix}.${k}` : k));
  }
  return [prefix];
}

function load(locale: string) {
  return JSON.parse(readFileSync(join(localesDir, locale, 'translation.json'), 'utf8'));
}

describe('palette and shortcut strings', () => {
  const en = load('en');
  const required = [
    ...flatten(en.palette, 'palette'),
    ...flatten(en.shortcuts, 'shortcuts'),
    ...flatten(en.settings.search, 'settings.search'),
  ];

  test('every shortcut has a label in English', () => {
    for (const shortcut of Object.values(SHORTCUTS)) {
      const [, group, name] = shortcut.labelKey.split('.');
      expect(en.shortcuts[group][name]).toBeString();
    }
  });

  for (const locale of locales) {
    test(`${locale} has every palette, shortcut and settings-search key`, () => {
      const data = load(locale);
      const have = new Set([
        ...flatten(data.palette, 'palette'),
        ...flatten(data.shortcuts, 'shortcuts'),
        ...flatten(data.settings?.search, 'settings.search'),
      ]);
      expect(required.filter((key) => !have.has(key))).toEqual([]);
    });
  }
});
