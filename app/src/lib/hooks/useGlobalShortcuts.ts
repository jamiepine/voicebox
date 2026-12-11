import { useRouter } from '@tanstack/react-router';
import { useEffect } from 'react';
import { isTextField, matchesShortcut, SHORTCUTS } from '@/lib/utils/shortcuts';
import { useUIStore } from '@/stores/uiStore';

/**
 * Binds the app-wide shortcuts: palette, settings and cheatsheet. Shortcuts
 * tied to one screen (generate, story clips) are bound by that screen and
 * defined in the same table.
 */
export function useGlobalShortcuts() {
  const router = useRouter();

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.defaultPrevented || event.isComposing) return;
      const ui = useUIStore.getState();

      if (matchesShortcut(event, SHORTCUTS.palette)) {
        event.preventDefault();
        if (!event.repeat) {
          ui.setShortcutsOpen(false);
          ui.setCommandPaletteOpen(!ui.commandPaletteOpen);
        }
        return;
      }

      if (matchesShortcut(event, SHORTCUTS.settings)) {
        event.preventDefault();
        if (!event.repeat) {
          ui.setCommandPaletteOpen(false);
          ui.setShortcutsOpen(false);
          router.navigate({ to: '/settings' });
        }
        return;
      }

      if (matchesShortcut(event, SHORTCUTS.cheatsheet)) {
        if (isTextField(event.target) || ui.commandPaletteOpen) return;
        event.preventDefault();
        if (!event.repeat) ui.setShortcutsOpen(!ui.shortcutsOpen);
      }
    }

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [router]);
}
