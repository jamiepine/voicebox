/**
 * Keyboard shortcut definitions shared by the places that bind them and the
 * cheatsheet that lists them. A shortcut shown in the cheatsheet comes from
 * this file, and so does the check each binding runs, so the two stay in sync.
 */

export type ShortcutId =
  | 'palette'
  | 'settings'
  | 'cheatsheet'
  | 'generate'
  | 'close'
  | 'playPause'
  | 'splitClip'
  | 'duplicateClip'
  | 'deleteClip';

export interface ShortcutDef {
  id: ShortcutId;
  /** `event.key` values this shortcut reacts to, compared case-insensitively. */
  keys: readonly string[];
  /** Command/Ctrl modifier is required (⌘ on macOS, Ctrl elsewhere). */
  mod?: boolean;
  /** Label of the key as shown on a keycap, e.g. "K" or "↵". */
  keycap: string;
  /** i18n key for what the shortcut does. */
  labelKey: string;
  /** Where it works, used to group the cheatsheet. */
  scope: 'global' | 'generate' | 'stories';
}

export const SHORTCUTS: Record<ShortcutId, ShortcutDef> = {
  palette: {
    id: 'palette',
    keys: ['k'],
    mod: true,
    keycap: 'K',
    labelKey: 'shortcuts.items.palette',
    scope: 'global',
  },
  settings: {
    id: 'settings',
    keys: [','],
    mod: true,
    keycap: ',',
    labelKey: 'shortcuts.items.settings',
    scope: 'global',
  },
  cheatsheet: {
    id: 'cheatsheet',
    keys: ['?'],
    keycap: '?',
    labelKey: 'shortcuts.items.cheatsheet',
    scope: 'global',
  },
  close: {
    id: 'close',
    keys: ['Escape'],
    keycap: 'Esc',
    labelKey: 'shortcuts.items.close',
    scope: 'global',
  },
  playPause: {
    id: 'playPause',
    keys: [' '],
    keycap: 'Space',
    labelKey: 'shortcuts.items.playPause',
    scope: 'global',
  },
  generate: {
    id: 'generate',
    keys: ['Enter'],
    mod: true,
    keycap: '↵',
    labelKey: 'shortcuts.items.generate',
    scope: 'generate',
  },
  splitClip: {
    id: 'splitClip',
    keys: ['s'],
    keycap: 'S',
    labelKey: 'shortcuts.items.splitClip',
    scope: 'stories',
  },
  duplicateClip: {
    id: 'duplicateClip',
    keys: ['d'],
    mod: true,
    keycap: 'D',
    labelKey: 'shortcuts.items.duplicateClip',
    scope: 'stories',
  },
  deleteClip: {
    id: 'deleteClip',
    keys: ['Delete', 'Backspace'],
    keycap: '⌫',
    labelKey: 'shortcuts.items.deleteClip',
    scope: 'stories',
  },
};

export const SHORTCUT_SCOPES = ['global', 'generate', 'stories'] as const;

export function shortcutsForScope(scope: ShortcutDef['scope']): ShortcutDef[] {
  return Object.values(SHORTCUTS).filter((shortcut) => shortcut.scope === scope);
}

type PlatformSource = {
  userAgentData?: { platform?: string };
  platform?: string;
  userAgent?: string;
};

export function isMacPlatform(nav: PlatformSource | undefined = globalThis.navigator): boolean {
  if (!nav) return false;
  const platform = nav.userAgentData?.platform || nav.platform || nav.userAgent || '';
  return /mac|iphone|ipad/i.test(platform);
}

type KeyEventLike = Pick<KeyboardEvent, 'key' | 'metaKey' | 'ctrlKey' | 'altKey' | 'shiftKey'>;

/**
 * Does the event match the shortcut on this platform? The command modifier
 * is ⌘ on macOS and Ctrl elsewhere, and the other one must not be held.
 */
export function matchesShortcut(
  event: KeyEventLike,
  shortcut: ShortcutDef,
  mac: boolean = isMacPlatform(),
): boolean {
  const key = event.key.toLowerCase();
  if (!shortcut.keys.some((candidate) => candidate.toLowerCase() === key)) return false;
  if (event.altKey) return false;

  const mod = mac ? event.metaKey : event.ctrlKey;
  const otherMod = mac ? event.ctrlKey : event.metaKey;
  if (otherMod) return false;
  if (shortcut.mod) return mod;
  // "?" needs Shift on most layouts; any other shortcut without a modifier must not be shifted.
  if (mod) return false;
  return shortcut.keys[0] === '?' ? true : !event.shiftKey;
}

/** Keycaps for a shortcut, e.g. ['⌘', 'K'] on macOS and ['Ctrl', 'K'] elsewhere. */
export function shortcutKeycaps(shortcut: ShortcutDef, mac: boolean = isMacPlatform()): string[] {
  return shortcut.mod ? [mac ? '⌘' : 'Ctrl', shortcut.keycap] : [shortcut.keycap];
}

/** Compact text form for a button hint, e.g. "⌘↵" or "Ctrl ↵". */
export function shortcutHint(shortcut: ShortcutDef, mac: boolean = isMacPlatform()): string {
  const caps = shortcutKeycaps(shortcut, mac);
  return mac ? caps.join('') : caps.join(' ');
}

const NON_TEXT_INPUT_TYPES = new Set([
  'button',
  'checkbox',
  'color',
  'file',
  'image',
  'radio',
  'range',
  'reset',
  'submit',
]);

const TEXT_ROLES = new Set(['textbox', 'searchbox', 'combobox']);

/** True when typing in the element would insert text, so single-key shortcuts must stay out of the way. */
export function isTextField(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el || typeof el.tagName !== 'string') return false;
  const tag = el.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (tag === 'INPUT') {
    return !NON_TEXT_INPUT_TYPES.has((el as HTMLInputElement).type);
  }
  if (el.isContentEditable) return true;
  if (tag === 'BUTTON') return false;
  const role = el.getAttribute?.('role');
  return !!role && TEXT_ROLES.has(role);
}
