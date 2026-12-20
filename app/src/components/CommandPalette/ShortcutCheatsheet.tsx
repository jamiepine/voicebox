import { useTranslation } from 'react-i18next';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Kbd } from '@/components/ui/kbd';
import { SHORTCUT_SCOPES, shortcutKeycaps, shortcutsForScope } from '@/lib/utils/shortcuts';
import { useUIStore } from '@/stores/uiStore';

export function ShortcutCheatsheet() {
  const { t } = useTranslation();
  const open = useUIStore((s) => s.shortcutsOpen);
  const setOpen = useUIStore((s) => s.setShortcutsOpen);

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{t('shortcuts.title')}</DialogTitle>
          <DialogDescription>{t('shortcuts.description')}</DialogDescription>
        </DialogHeader>
        <div className="space-y-5">
          {SHORTCUT_SCOPES.map((scope) => (
            <section key={scope}>
              <h3 className="mb-1 text-xs font-medium text-muted-foreground">
                {t(`shortcuts.scopes.${scope}`)}
              </h3>
              <ul className="divide-y divide-border/60">
                {shortcutsForScope(scope).map((shortcut) => (
                  <li
                    key={shortcut.id}
                    className="flex items-center justify-between gap-4 py-2 text-sm"
                  >
                    <span>{t(shortcut.labelKey)}</span>
                    <span className="flex shrink-0 gap-1">
                      {shortcutKeycaps(shortcut).map((cap) => (
                        <Kbd key={cap}>{cap}</Kbd>
                      ))}
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
      </DialogContent>
    </Dialog>
  );
}
