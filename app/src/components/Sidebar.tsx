import { Link, useMatchRoute } from '@tanstack/react-router';
import {
  AudioLines,
  Box,
  Captions,
  Film,
  House,
  type LucideIcon,
  Mic,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
  Volume2,
  Wand2,
} from 'lucide-react';
import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import voiceboxLogo from '@/assets/voicebox-logo.png';
import { PreviewBadge } from '@/components/PreviewBadge';
import { ReadinessStatusButton } from '@/components/Readiness/ReadinessStatusButton';
import { useNewVoice } from '@/lib/hooks/useNewVoice';
import { cn } from '@/lib/utils/cn';
import { usePlatform } from '@/platform/PlatformContext';
import type { UpdateStatus } from '@/platform/types';
import { usePlayerStore } from '@/stores/playerStore';
import { useUIStore } from '@/stores/uiStore';
import { version } from '../../package.json';

interface SidebarProps {
  isMacOS?: boolean;
  labelled: boolean;
}

type NavPath =
  | '/'
  | '/generate'
  | '/stories'
  | '/dubbing'
  | '/captures'
  | '/voices'
  | '/effects'
  | '/models'
  | '/settings'
  | '/settings/generation'
  | '/settings/captures'
  | '/settings/mcp'
  | '/settings/gpu'
  | '/settings/logs'
  | '/settings/changelog'
  | '/settings/about';

type SubPage =
  | { id: string; labelKey: string; to: NavPath; tauriOnly?: boolean }
  | { id: string; labelKey: string; newVoice: 'clone' | 'design' };

interface NavItem {
  id: string;
  path: NavPath;
  icon: LucideIcon;
  labelKey: string;
  exact?: boolean;
  preview?: boolean;
  subPages?: SubPage[];
}

export const NAV_ITEMS: NavItem[] = [
  { id: 'home', path: '/', icon: House, labelKey: 'nav.home', exact: true },
  { id: 'generate', path: '/generate', icon: Volume2, labelKey: 'nav.generate' },
  { id: 'stories', path: '/stories', icon: AudioLines, labelKey: 'nav.stories' },
  { id: 'dubbing', path: '/dubbing', icon: Film, labelKey: 'nav.dubbing', preview: true },
  { id: 'captures', path: '/captures', icon: Captions, labelKey: 'nav.captures' },
  {
    id: 'voices',
    path: '/voices',
    icon: Mic,
    labelKey: 'nav.voices',
    subPages: [
      { id: 'all', labelKey: 'nav.sub.allVoices', to: '/voices' },
      { id: 'clone', labelKey: 'nav.sub.newClone', newVoice: 'clone' },
      { id: 'design', labelKey: 'nav.sub.describeVoice', newVoice: 'design' },
    ],
  },
  { id: 'effects', path: '/effects', icon: Wand2, labelKey: 'nav.effects' },
  { id: 'models', path: '/models', icon: Box, labelKey: 'nav.models' },
  {
    id: 'settings',
    path: '/settings',
    icon: Settings,
    labelKey: 'nav.settings',
    subPages: [
      { id: 'general', labelKey: 'settings.tabs.general', to: '/settings' },
      { id: 'generation', labelKey: 'settings.tabs.generation', to: '/settings/generation' },
      { id: 'captures', labelKey: 'settings.tabs.captures', to: '/settings/captures' },
      { id: 'mcp', labelKey: 'settings.tabs.mcp', to: '/settings/mcp' },
      { id: 'gpu', labelKey: 'settings.tabs.gpu', to: '/settings/gpu', tauriOnly: true },
      { id: 'logs', labelKey: 'settings.tabs.logs', to: '/settings/logs', tauriOnly: true },
      { id: 'changelog', labelKey: 'settings.tabs.changelog', to: '/settings/changelog' },
      { id: 'about', labelKey: 'settings.tabs.about', to: '/settings/about' },
    ],
  },
];

const FLYOUT_CLOSE_DELAY_MS = 120;
const VIEWPORT_MARGIN_PX = 8;

function RailItem({
  item,
  index,
  labelled,
  isActive,
}: {
  item: NavItem;
  index: number;
  labelled: boolean;
  isActive: boolean;
}) {
  const { t } = useTranslation();
  const platform = usePlatform();
  const newVoice = useNewVoice();
  const flyoutId = useId();
  const wrapperRef = useRef<HTMLDivElement>(null);
  const linkRef = useRef<HTMLAnchorElement>(null);
  const flyoutRef = useRef<HTMLDivElement>(null);
  const closeTimer = useRef<number | undefined>(undefined);
  const [open, setOpen] = useState(false);
  const [position, setPosition] = useState<{ top: number; left: number } | null>(null);

  const label = t(item.labelKey);
  const Icon = item.icon;
  const subPages = (item.subPages ?? []).filter(
    (page) => !('tauriOnly' in page && page.tauriOnly && !platform.metadata.isTauri),
  );
  // The labelled sidebar already names every item, so only sub-pages need a flyout there.
  const hasFlyout = !labelled || subPages.length > 0;
  const showFlyout = open && hasFlyout;

  const show = useCallback(() => {
    window.clearTimeout(closeTimer.current);
    setOpen(true);
  }, []);
  const hideSoon = useCallback(() => {
    window.clearTimeout(closeTimer.current);
    closeTimer.current = window.setTimeout(() => {
      // Keyboard focus inside the item keeps it open; a mouse click's focus does not.
      if (wrapperRef.current?.querySelector(':focus-visible')) return;
      setOpen(false);
    }, FLYOUT_CLOSE_DELAY_MS);
  }, []);
  useEffect(() => () => window.clearTimeout(closeTimer.current), []);

  // The flyout is fixed to the viewport so the scrollable rail can't clip it.
  // It sits beside its item and moves up when it would run past the bottom.
  useLayoutEffect(() => {
    if (!showFlyout) {
      setPosition(null);
      return;
    }
    const place = () => {
      if (!wrapperRef.current) return;
      const rect = wrapperRef.current.getBoundingClientRect();
      const height = flyoutRef.current?.offsetHeight ?? 0;
      const maxTop = window.innerHeight - VIEWPORT_MARGIN_PX - height;
      setPosition({
        top: Math.max(VIEWPORT_MARGIN_PX, Math.min(rect.top, maxTop)),
        left: rect.right,
      });
    };
    place();
    // The row changes size while the rail animates between compact and labelled.
    const observer = new ResizeObserver(place);
    if (wrapperRef.current) observer.observe(wrapperRef.current);
    window.addEventListener('scroll', place, true);
    window.addEventListener('resize', place);
    return () => {
      observer.disconnect();
      window.removeEventListener('scroll', place, true);
      window.removeEventListener('resize', place);
    };
  }, [showFlyout]);

  const accentOpacity = Math.max(0.08, 0.5 - index * 0.07);

  return (
    // biome-ignore lint/a11y/noStaticElementInteractions: the wrapper only tracks hover and focus for the flyout; the link and sub-page controls inside are the interactive elements
    <div
      ref={wrapperRef}
      className={cn('relative', labelled && 'w-full')}
      onMouseEnter={show}
      onMouseLeave={hideSoon}
      onFocus={show}
      onBlur={(e) => {
        if (!wrapperRef.current?.contains(e.relatedTarget as Node | null)) setOpen(false);
      }}
      onKeyDown={(e) => {
        if (e.key === 'Escape' && open) {
          e.stopPropagation();
          setOpen(false);
          linkRef.current?.focus();
          // Focusing the link reopens it; Escape means closed until focus leaves.
          window.setTimeout(() => setOpen(false), 0);
        }
      }}
    >
      <Link
        ref={linkRef}
        to={item.path}
        className={cn(
          'relative flex items-center transition-all duration-200 overflow-hidden outline-none focus-visible:ring-2 focus-visible:ring-ring',
          labelled
            ? 'h-10 w-full gap-3 rounded-xl px-3.5 text-sm font-medium'
            : 'h-12 w-12 justify-center rounded-full',
          isActive
            ? 'bg-white/[0.07] text-foreground shadow-lg backdrop-blur-sm border border-white/[0.08]'
            : 'text-muted-foreground hover:bg-muted/50 hover:text-foreground border border-transparent',
        )}
        aria-label={labelled ? undefined : label}
        aria-current={isActive ? 'page' : undefined}
        aria-describedby={showFlyout ? flyoutId : undefined}
        data-nav-item={item.id}
      >
        {isActive && (
          <div
            className={cn(
              'absolute inset-0 pointer-events-none',
              labelled ? 'rounded-xl' : 'rounded-full',
            )}
            style={{
              maskImage: 'linear-gradient(to bottom, black, transparent 60%)',
              WebkitMaskImage: 'linear-gradient(to bottom, black, transparent 60%)',
              border: `1px solid hsl(var(--accent) / ${accentOpacity})`,
            }}
          />
        )}
        <Icon className="h-5 w-5 shrink-0 relative z-10" />
        {labelled && (
          <span className="relative z-10 flex min-w-0 flex-1 items-center gap-1.5">
            <span className="truncate">{label}</span>
            {item.preview && <PreviewBadge className="h-4 px-1 text-[9px]" />}
          </span>
        )}
      </Link>

      {showFlyout && (
        <div
          ref={flyoutRef}
          id={flyoutId}
          className="fixed z-50 pl-3"
          style={{
            top: position?.top ?? 0,
            left: position?.left ?? 0,
            visibility: position ? undefined : 'hidden',
          }}
          data-nav-flyout={item.id}
        >
          <div className="min-w-44 rounded-xl border border-border bg-popover p-1.5 text-popover-foreground shadow-xl animate-in fade-in-0 zoom-in-95 duration-100">
            <div
              className={cn(
                'flex items-center gap-2 px-2.5 text-sm font-semibold',
                subPages.length > 0 ? 'pt-1 pb-1.5' : 'py-1',
              )}
            >
              {label}
              {item.preview && <PreviewBadge />}
            </div>
            {subPages.length > 0 && (
              <ul className="flex flex-col gap-0.5 border-t border-border/60 pt-1.5">
                {subPages.map((page) => (
                  <li key={page.id}>
                    {'to' in page ? (
                      <Link
                        to={page.to}
                        activeOptions={{ exact: true }}
                        className="block rounded-md px-2.5 py-1.5 text-sm text-muted-foreground outline-none hover:bg-muted/60 hover:text-foreground focus-visible:bg-muted/60 focus-visible:text-foreground data-[status=active]:text-foreground"
                        onClick={() => setOpen(false)}
                      >
                        {t(page.labelKey)}
                      </Link>
                    ) : (
                      <button
                        type="button"
                        className="block w-full rounded-md px-2.5 py-1.5 text-left text-sm text-muted-foreground outline-none hover:bg-muted/60 hover:text-foreground focus-visible:bg-muted/60 focus-visible:text-foreground"
                        onClick={() => {
                          setOpen(false);
                          void newVoice(page.newVoice);
                        }}
                      >
                        {t(page.labelKey)}
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export function Sidebar({ isMacOS, labelled }: SidebarProps) {
  const { t } = useTranslation();
  const matchRoute = useMatchRoute();
  const isPlayerOpen = !!usePlayerStore((s) => s.audioUrl);
  const platform = usePlatform();
  const setShowNavLabels = useUIStore((s) => s.setShowNavLabels);

  const [updateStatus, setUpdateStatus] = useState<UpdateStatus>(platform.updater.getStatus());
  useEffect(() => platform.updater.subscribe(setUpdateStatus), [platform.updater]);

  const ToggleIcon = labelled ? PanelLeftClose : PanelLeftOpen;
  const toggleLabel = labelled ? t('nav.hideLabels') : t('nav.showLabels');

  return (
    <nav
      aria-label={t('nav.label')}
      className={cn(
        'fixed left-0 top-0 z-40 h-full bg-sidebar border-r border-border flex flex-col py-6 gap-6 transition-[width] duration-200',
        labelled ? 'items-stretch px-3' : 'items-center',
        isMacOS && 'pt-14',
      )}
      style={{ width: 'var(--sidebar-width)' }}
    >
      {/* Logo: goes Home */}
      <Link
        to="/"
        className={cn(
          'mb-2 flex items-center gap-3 rounded-full outline-none focus-visible:ring-2 focus-visible:ring-ring',
          labelled && 'px-1',
        )}
        aria-label={t('nav.home')}
      >
        <img
          src={voiceboxLogo}
          alt="Voicebox"
          className={cn(
            'sidebar-logo object-contain shrink-0',
            labelled ? 'w-10 h-10' : 'w-12 h-12',
          )}
        />
        {labelled && <span className="text-base font-semibold tracking-tight">Voicebox</span>}
      </Link>

      <div
        className={cn(
          'flex min-h-0 flex-col overflow-y-auto overflow-x-hidden py-1 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden',
          labelled ? 'gap-1 -mx-3 px-3' : 'gap-3 px-4',
        )}
      >
        {NAV_ITEMS.map((item, index) => (
          <RailItem
            key={item.id}
            item={item}
            index={index}
            labelled={labelled}
            isActive={!!matchRoute({ to: item.path, fuzzy: !item.exact })}
          />
        ))}
      </div>

      <div
        className={cn(
          'mt-auto flex flex-col gap-1.5 transition-all duration-300',
          labelled ? 'items-start px-1' : 'items-center',
        )}
        style={{ paddingBottom: isPlayerOpen ? '7rem' : undefined }}
      >
        <ReadinessStatusButton />
        <button
          type="button"
          onClick={() => setShowNavLabels(!labelled)}
          className={cn(
            'flex items-center gap-2 rounded-md text-muted-foreground/70 outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring',
            labelled ? 'px-1.5 py-1 text-xs' : 'p-1.5',
          )}
          aria-label={toggleLabel}
          title={toggleLabel}
          aria-pressed={labelled}
        >
          <ToggleIcon className="h-4 w-4" />
          {labelled && <span>{toggleLabel}</span>}
        </button>
        <span className={cn('text-[10px] text-muted-foreground/50', labelled && 'px-1.5')}>
          v{version}
        </span>
        {updateStatus.available && (
          <Link
            to="/settings"
            className="text-[9px] font-semibold tracking-wide uppercase px-2 py-0.5 rounded-full bg-accent/15 text-accent hover:bg-accent/25 transition-colors"
          >
            {t('nav.updateBadge')}
          </Link>
        )}
      </div>
    </nav>
  );
}
