import * as DialogPrimitive from '@radix-ui/react-dialog';
import { Search } from 'lucide-react';
import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { DialogOverlay, DialogPortal } from '@/components/ui/dialog';
import { Kbd } from '@/components/ui/kbd';
import { cn } from '@/lib/utils/cn';
import { useUIStore } from '@/stores/uiStore';
import { buildSections, flattenSections, type PaletteItem } from './paletteModel';
import { usePaletteItems } from './usePaletteItems';

export function CommandPalette() {
  const { t } = useTranslation();
  const open = useUIStore((s) => s.commandPaletteOpen);
  const setOpen = useUIStore((s) => s.setCommandPaletteOpen);
  const items = usePaletteItems(open);
  const [query, setQuery] = useState('');
  const [activeId, setActiveId] = useState<string | null>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const keepFocusRef = useRef(false);
  const baseId = useId();

  const sections = useMemo(() => buildSections(query, items), [query, items]);
  const flat = useMemo(() => flattenSections(sections), [sections]);
  const activeItem = flat.find((item) => item.id === activeId) ?? flat[0];

  // Clear on close, not on open, so the input is already empty when it mounts.
  useEffect(() => {
    if (open) {
      keepFocusRef.current = false;
    } else {
      setQuery('');
      setActiveId(null);
    }
  }, [open]);

  // Typing changes the list, so the highlight goes back to the best match.
  // biome-ignore lint/correctness/useExhaustiveDependencies: reset on query change only
  useEffect(() => {
    setActiveId(null);
  }, [query]);

  useEffect(() => {
    if (!activeItem) return;
    listRef.current
      ?.querySelector(`[data-item-id="${CSS.escape(activeItem.id)}"]`)
      ?.scrollIntoView({ block: 'nearest' });
  }, [activeItem]);

  function run(item: PaletteItem) {
    keepFocusRef.current = !!item.movesFocus;
    setOpen(false);
    // Let the palette finish closing so a dialog the item opens takes focus cleanly.
    window.setTimeout(item.run, 0);
  }

  function move(delta: number) {
    if (flat.length === 0) return;
    const current = Math.max(
      0,
      flat.findIndex((item) => item.id === activeItem?.id),
    );
    setActiveId(flat[(current + delta + flat.length) % flat.length].id);
  }

  function onKeyDown(event: React.KeyboardEvent) {
    if (event.nativeEvent.isComposing) return;
    switch (event.key) {
      case 'ArrowDown':
        event.preventDefault();
        move(1);
        break;
      case 'ArrowUp':
        event.preventDefault();
        move(-1);
        break;
      case 'Home':
        event.preventDefault();
        if (flat[0]) setActiveId(flat[0].id);
        break;
      case 'End':
        event.preventDefault();
        if (flat.length) setActiveId(flat[flat.length - 1].id);
        break;
      case 'Enter':
        event.preventDefault();
        if (activeItem) run(activeItem);
        break;
    }
  }

  const listId = `${baseId}-list`;
  const optionId = (item: PaletteItem) => `${baseId}-${item.id}`;

  return (
    <DialogPrimitive.Root open={open} onOpenChange={setOpen}>
      <DialogPortal>
        <DialogOverlay />
        <DialogPrimitive.Content
          aria-describedby={undefined}
          onCloseAutoFocus={(event) => {
            if (keepFocusRef.current) event.preventDefault();
          }}
          className="fixed left-1/2 top-[14vh] z-50 w-[min(640px,calc(100vw-2rem))] -translate-x-1/2 overflow-hidden rounded-xl border bg-popover text-popover-foreground shadow-2xl data-[state=open]:animate-in data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=open]:fade-in-0 data-[state=closed]:zoom-out-95 data-[state=open]:zoom-in-95"
          onKeyDown={onKeyDown}
        >
          <DialogPrimitive.Title className="sr-only">{t('palette.title')}</DialogPrimitive.Title>
          <div className="flex items-center gap-3 border-b px-4">
            <Search className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden />
            <input
              // biome-ignore lint/a11y/noAutofocus: the palette exists to be typed into
              autoFocus
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder={t('palette.placeholder')}
              aria-label={t('palette.title')}
              role="combobox"
              aria-expanded
              aria-controls={listId}
              aria-activedescendant={activeItem ? optionId(activeItem) : undefined}
              aria-autocomplete="list"
              autoComplete="off"
              spellCheck={false}
              className="h-12 w-full bg-transparent text-sm outline-none placeholder:text-muted-foreground"
            />
            <Kbd>Esc</Kbd>
          </div>

          <div
            ref={listRef}
            id={listId}
            role="listbox"
            aria-label={t('palette.title')}
            className="max-h-[min(420px,60vh)] overflow-y-auto p-2"
          >
            {sections.length === 0 ? (
              <p className="px-3 py-10 text-center text-sm text-muted-foreground">
                {t('palette.empty', { query: query.trim() })}
              </p>
            ) : (
              sections.map((section) => (
                // biome-ignore lint/a11y/useSemanticElements: a fieldset inside a listbox is not valid; ARIA group is the listbox pattern
                <div
                  key={section.group}
                  role="group"
                  aria-labelledby={`${baseId}-group-${section.group}`}
                  className="mb-1 last:mb-0"
                >
                  <div
                    id={`${baseId}-group-${section.group}`}
                    className="px-3 pb-1 pt-2 text-xs font-medium text-muted-foreground"
                  >
                    {t(`palette.groups.${section.group}`)}
                  </div>
                  {section.items.map((item) => {
                    const Icon = item.icon;
                    const active = item.id === activeItem?.id;
                    return (
                      // biome-ignore lint/a11y/useKeyWithClickEvents: the combobox input drives the list from the keyboard
                      <div
                        key={item.id}
                        id={optionId(item)}
                        data-item-id={item.id}
                        role="option"
                        aria-selected={active}
                        tabIndex={-1}
                        onMouseMove={() => !active && setActiveId(item.id)}
                        onClick={() => run(item)}
                        className={cn(
                          'flex cursor-pointer items-center gap-3 rounded-md px-3 py-2 text-sm',
                          active ? 'bg-accent text-accent-foreground' : 'text-foreground',
                        )}
                      >
                        {Icon && <Icon className="h-4 w-4 shrink-0 opacity-80" aria-hidden />}
                        <span className="min-w-0 flex-1 truncate">{item.label}</span>
                        {item.keycaps ? (
                          <span className="flex shrink-0 gap-1">
                            {item.keycaps.map((cap) => (
                              <Kbd
                                key={cap}
                                className={
                                  active
                                    ? 'border-accent-foreground/30 bg-transparent text-accent-foreground'
                                    : undefined
                                }
                              >
                                {cap}
                              </Kbd>
                            ))}
                          </span>
                        ) : item.hint ? (
                          <span
                            className={cn(
                              'shrink-0 text-xs',
                              active ? 'text-accent-foreground/80' : 'text-muted-foreground',
                            )}
                          >
                            {item.hint}
                          </span>
                        ) : null}
                      </div>
                    );
                  })}
                </div>
              ))
            )}
          </div>

          <div className="flex items-center gap-4 border-t px-4 py-2 text-xs text-muted-foreground">
            <span className="flex items-center gap-1.5">
              <Kbd>↑</Kbd>
              <Kbd>↓</Kbd>
              {t('palette.footer.navigate')}
            </span>
            <span className="flex items-center gap-1.5">
              <Kbd>↵</Kbd>
              {t('palette.footer.select')}
            </span>
          </div>
        </DialogPrimitive.Content>
      </DialogPortal>
    </DialogPrimitive.Root>
  );
}
