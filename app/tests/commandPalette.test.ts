import { describe, expect, test } from 'bun:test';
import {
  buildSections,
  flattenSections,
  type PaletteItem,
} from '../src/components/CommandPalette/paletteModel';
import {
  collectRouteEntries,
  pathLabel,
  type RouteLike,
} from '../src/components/CommandPalette/routeEntries';
import { settingRowMatches } from '../src/components/ServerTab/settingsSearch';

const run = () => {};
const item = (
  id: string,
  group: PaletteItem['group'],
  label: string,
  keywords: string[] = [],
): PaletteItem => ({
  id,
  group,
  label,
  keywords,
  run,
});

const route = (
  id: string,
  fullPath: string,
  extra: Partial<RouteLike> & { staticData?: RouteLike['options']['staticData'] } = {},
): RouteLike => ({
  id,
  fullPath,
  options: { staticData: extra.staticData },
  children: extra.children,
  parentRoute: extra.parentRoute,
});

describe('palette sections', () => {
  const items = [
    item('a1', 'actions', 'Generate speech', ['tts', 'speak']),
    item('a2', 'actions', 'Open settings', ['preferences']),
    item('r1', 'goTo', 'Generate'),
    item('r2', 'goTo', 'Settings'),
    ...Array.from({ length: 9 }, (_, i) => item(`v${i}`, 'voices', `Voice ${i}`)),
    ...Array.from({ length: 9 }, (_, i) => item(`t${i}`, 'takes', `Take ${i}`)),
  ];

  test('empty query shows every group in order and caps voices and takes', () => {
    const sections = buildSections('', items);
    expect(sections.map((s) => s.group)).toEqual(['actions', 'goTo', 'voices', 'takes']);
    expect(sections[2].items).toHaveLength(5);
    expect(sections[3].items).toHaveLength(5);
  });

  test('typing widens the caps and drops groups with no match', () => {
    const sections = buildSections('voice', items);
    expect(sections.map((s) => s.group)).toEqual(['voices']);
    expect(sections[0].items).toHaveLength(8);
  });

  test('gen, tts and speak all reach Generate', () => {
    for (const query of ['gen', 'tts', 'speak']) {
      const ids = flattenSections(buildSections(query, items)).map((i) => i.id);
      expect(ids).toContain('a1');
    }
  });

  test('no match gives no sections', () => {
    expect(buildSections('qqqqq', items)).toEqual([]);
  });
});

describe('route entries', () => {
  const settingsLayout = route('/settings', '/settings', {
    staticData: { command: { labelKey: 'nav.settings' } },
  });
  const general = route('/settings/', '/settings/', {
    staticData: { command: { labelKey: 'settings.tabs.general' } },
    parentRoute: settingsLayout,
  });
  settingsLayout.children = [general];

  const routes: RouteLike[] = [
    route('__root__', '/'),
    route('/', '/', { staticData: { command: { labelKey: 'nav.generate' } } }),
    route('/voices', '/voices'),
    route('/server', '/server', { staticData: { command: { hidden: true } } }),
    route('/voices/$id', '/voices/$id'),
    route('/gpu', '/settings/gpu', {
      staticData: { command: { labelKey: 'settings.tabs.gpu', tauriOnly: true } },
      parentRoute: settingsLayout,
    }),
    settingsLayout,
    general,
  ];

  const entries = collectRouteEntries(routes);
  const paths = entries.map((e) => e.path);

  test('skips the root, redirects, layouts and param routes', () => {
    expect(paths).toEqual(['/', '/voices', '/settings/gpu', '/settings']);
  });

  test('a route with no palette data still appears, labelled from its path', () => {
    const voices = entries.find((e) => e.path === '/voices');
    expect(voices?.labelKey).toBeUndefined();
    expect(voices?.fallbackLabel).toBe('Voices');
  });

  test('nested routes carry their section and the desktop-only flag', () => {
    const gpu = entries.find((e) => e.path === '/settings/gpu');
    expect(gpu?.parentLabelKey).toBe('nav.settings');
    expect(gpu?.tauriOnly).toBe(true);
    expect(entries.find((e) => e.path === '/settings')?.labelKey).toBe('settings.tabs.general');
  });

  test('path labels', () => {
    expect(pathLabel('/')).toBe('Home');
    expect(pathLabel('/new-thing')).toBe('New Thing');
    expect(pathLabel('/settings/gpu')).toBe('Gpu');
  });
});

describe('settings search rows', () => {
  test('a row shows when its text or its section heading matches', () => {
    expect(
      settingRowMatches('crossfade', 'Crossfade 50 ms Blend between chunks', 'Generation'),
    ).toBe(true);
    expect(settingRowMatches('generation', 'Crossfade 50 ms', 'Generation Output options')).toBe(
      true,
    );
    expect(settingRowMatches('theme', 'Crossfade 50 ms', 'Generation')).toBe(false);
  });
});
