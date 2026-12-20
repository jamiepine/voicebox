import { describe, expect, test } from 'bun:test';
import {
  isMacPlatform,
  isTextField,
  matchesShortcut,
  SHORTCUT_SCOPES,
  SHORTCUTS,
  shortcutHint,
  shortcutKeycaps,
  shortcutsForScope,
} from '../src/lib/utils/shortcuts';

const key = (
  k: string,
  mods: Partial<Record<'metaKey' | 'ctrlKey' | 'altKey' | 'shiftKey', boolean>> = {},
) => ({
  key: k,
  metaKey: false,
  ctrlKey: false,
  altKey: false,
  shiftKey: false,
  ...mods,
});

function field(tag: string, extra: Record<string, unknown> = {}) {
  return {
    tagName: tag,
    isContentEditable: false,
    getAttribute: () => null,
    ...extra,
  } as unknown as EventTarget;
}

describe('shortcut matching', () => {
  test('Cmd+K on macOS, Ctrl+K elsewhere', () => {
    expect(matchesShortcut(key('k', { metaKey: true }), SHORTCUTS.palette, true)).toBe(true);
    expect(matchesShortcut(key('k', { ctrlKey: true }), SHORTCUTS.palette, true)).toBe(false);
    expect(matchesShortcut(key('k', { ctrlKey: true }), SHORTCUTS.palette, false)).toBe(true);
    expect(matchesShortcut(key('k', { metaKey: true }), SHORTCUTS.palette, false)).toBe(false);
    expect(matchesShortcut(key('K', { ctrlKey: true }), SHORTCUTS.palette, false)).toBe(true);
  });

  test('a bare K is not the palette shortcut', () => {
    expect(matchesShortcut(key('k'), SHORTCUTS.palette, false)).toBe(false);
  });

  test('Mod+Enter generates and plain Enter does not', () => {
    expect(matchesShortcut(key('Enter', { ctrlKey: true }), SHORTCUTS.generate, false)).toBe(true);
    expect(matchesShortcut(key('Enter', { metaKey: true }), SHORTCUTS.generate, true)).toBe(true);
    expect(matchesShortcut(key('Enter'), SHORTCUTS.generate, false)).toBe(false);
    expect(
      matchesShortcut(key('Enter', { ctrlKey: true, altKey: true }), SHORTCUTS.generate, false),
    ).toBe(false);
  });

  test('Mod+, opens settings', () => {
    expect(matchesShortcut(key(',', { metaKey: true }), SHORTCUTS.settings, true)).toBe(true);
    expect(matchesShortcut(key(','), SHORTCUTS.settings, true)).toBe(false);
  });

  test('? matches with Shift but not with a command modifier', () => {
    expect(matchesShortcut(key('?', { shiftKey: true }), SHORTCUTS.cheatsheet, false)).toBe(true);
    expect(matchesShortcut(key('?'), SHORTCUTS.cheatsheet, false)).toBe(true);
    expect(matchesShortcut(key('?', { ctrlKey: true }), SHORTCUTS.cheatsheet, false)).toBe(false);
  });

  test('unmodified shortcuts reject Shift so capital letters stay out of the way', () => {
    expect(matchesShortcut(key('s'), SHORTCUTS.splitClip, false)).toBe(true);
    expect(matchesShortcut(key('S', { shiftKey: true }), SHORTCUTS.splitClip, false)).toBe(false);
  });
});

describe('text field detection', () => {
  test('typing surfaces are text fields', () => {
    expect(isTextField(field('TEXTAREA'))).toBe(true);
    expect(isTextField(field('INPUT', { type: 'text' }))).toBe(true);
    expect(isTextField(field('INPUT', { type: 'search' }))).toBe(true);
    expect(isTextField(field('DIV', { isContentEditable: true }))).toBe(true);
    expect(isTextField(field('DIV', { getAttribute: () => 'textbox' }))).toBe(true);
  });

  test('buttons, checkboxes and plain elements are not', () => {
    expect(isTextField(field('BUTTON', { getAttribute: () => 'combobox' }))).toBe(false);
    expect(isTextField(field('INPUT', { type: 'checkbox' }))).toBe(false);
    expect(isTextField(field('INPUT', { type: 'range' }))).toBe(false);
    expect(isTextField(field('DIV'))).toBe(false);
    expect(isTextField(null)).toBe(false);
  });
});

describe('platform and display', () => {
  test('detects macOS from the platform string', () => {
    expect(isMacPlatform({ platform: 'MacIntel' })).toBe(true);
    expect(isMacPlatform({ userAgentData: { platform: 'macOS' } })).toBe(true);
    expect(isMacPlatform({ platform: 'Win32' })).toBe(false);
    expect(isMacPlatform({ platform: 'Linux x86_64' })).toBe(false);
  });

  test('keycaps and hints follow the platform', () => {
    expect(shortcutKeycaps(SHORTCUTS.generate, true)).toEqual(['⌘', '↵']);
    expect(shortcutKeycaps(SHORTCUTS.generate, false)).toEqual(['Ctrl', '↵']);
    expect(shortcutHint(SHORTCUTS.generate, true)).toBe('⌘↵');
    expect(shortcutHint(SHORTCUTS.generate, false)).toBe('Ctrl ↵');
    expect(shortcutKeycaps(SHORTCUTS.cheatsheet, false)).toEqual(['?']);
  });

  test('every shortcut sits in a scope the cheatsheet renders', () => {
    const listed = SHORTCUT_SCOPES.flatMap((scope) => shortcutsForScope(scope)).map((s) => s.id);
    expect(listed.sort()).toEqual(Object.keys(SHORTCUTS).sort());
  });
});
