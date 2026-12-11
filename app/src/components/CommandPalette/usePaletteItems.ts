import { useQuery } from '@tanstack/react-query';
import { useRouter } from '@tanstack/react-router';
import {
  ArrowRight,
  Download,
  Film,
  FolderOpen,
  Keyboard,
  Mic,
  Moon,
  Play,
  ScrollText,
  Settings,
  Sparkles,
  UserPlus,
  Volume2,
  Wand2,
} from 'lucide-react';
import { useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import { apiClient } from '@/lib/api/client';
import { useProfiles } from '@/lib/hooks/useProfiles';
import { useDubStore } from '@/stores/dubStore';
import { formatDate, formatDuration } from '@/lib/utils/format';
import { SHORTCUTS, shortcutKeycaps } from '@/lib/utils/shortcuts';
import { usePlatform } from '@/platform/PlatformContext';
import { usePlayerStore } from '@/stores/playerStore';
import { resolveTheme, useUIStore } from '@/stores/uiStore';
import type { PaletteItem } from './paletteModel';
import { collectRouteEntries, type RouteLike } from './routeEntries';

const RECENT_TAKES_FETCHED = 20;
const TAKE_LABEL_LENGTH = 90;
const VOICE_DIALOG_ROUTES = ['/generate', '/voices'];

type NavigateOptions = Parameters<ReturnType<typeof useRouter>['navigate']>[0];

function excerpt(text: string): string {
  const flat = text.replace(/\s+/g, ' ').trim();
  return flat.length > TAKE_LABEL_LENGTH ? `${flat.slice(0, TAKE_LABEL_LENGTH - 1)}…` : flat;
}

/**
 * Everything the palette can run, rebuilt when its inputs change. `open`
 * gates the recent-takes fetch so a closed palette costs nothing.
 */
export function usePaletteItems(open: boolean): PaletteItem[] {
  const { t } = useTranslation();
  const router = useRouter();
  const platform = usePlatform();
  const isTauri = platform.metadata.isTauri;
  const { data: profiles } = useProfiles();

  const { data: history } = useQuery({
    queryKey: ['history', 'palette', RECENT_TAKES_FETCHED],
    queryFn: () => apiClient.listHistory({ limit: RECENT_TAKES_FETCHED }),
    enabled: open,
    staleTime: 5_000,
  });

  const { data: dubs } = useQuery({
    queryKey: ['dub', 'projects'],
    queryFn: () => apiClient.listDubProjects(),
    enabled: open,
    staleTime: 5_000,
  });

  const theme = useUIStore((s) => s.theme);

  return useMemo(() => {
    const go = (path: string) => {
      router.navigate({ to: path } as NavigateOptions);
    };
    const ui = () => useUIStore.getState();

    const openVoiceDialog = (source: 'clone' | 'design') => {
      const state = ui();
      state.setEditingProfileId(null);
      state.setProfileFormInitialSource(source);
      if (!VOICE_DIALOG_ROUTES.includes(router.state.location.pathname)) go('/voices');
      state.setProfileDialogOpen(true);
    };

    const selectVoice = (profileId: string) => {
      const state = ui();
      state.setSelectedProfileId(profileId);
      state.setComposerFocusRequested(true);
      go('/generate');
    };

    const playTake = (take: { id: string; profile_id: string; text: string }) => {
      const player = usePlayerStore.getState();
      if (player.audioId === take.id) {
        player.restartCurrentAudio();
      } else {
        player.setAudioWithAutoPlay(
          apiClient.getAudioUrl(take.id),
          take.id,
          take.profile_id,
          take.text.substring(0, 50),
        );
      }
    };

    const nextTheme = resolveTheme(theme) === 'dark' ? 'light' : 'dark';

    const actions: PaletteItem[] = [
      {
        id: 'action:generate',
        group: 'actions',
        icon: Volume2,
        label: t('palette.actions.generate'),
        keywords: [
          'generate',
          'tts',
          'speak',
          'say',
          'text to speech',
          'synthesize',
          'speech',
          'read aloud',
          'voiceover',
        ],
        movesFocus: true,
        run: () => {
          ui().setComposerFocusRequested(true);
          go('/generate');
        },
      },
      {
        id: 'action:new-voice',
        group: 'actions',
        icon: UserPlus,
        label: t('palette.actions.newVoice'),
        keywords: ['new voice', 'create voice', 'add voice', 'clone', 'profile', 'record voice'],
        movesFocus: true,
        run: () => openVoiceDialog('clone'),
      },
      {
        id: 'action:describe-voice',
        group: 'actions',
        icon: Wand2,
        label: t('palette.actions.describeVoice'),
        keywords: ['design', 'voice design', 'describe', 'prompt', 'text to voice', 'invent'],
        movesFocus: true,
        run: () => openVoiceDialog('design'),
      },
      {
        id: 'action:dictate',
        group: 'actions',
        icon: Mic,
        label: t('palette.actions.dictate'),
        keywords: [
          'dictate',
          'dictation',
          'record',
          'microphone',
          'speech to text',
          'stt',
          'transcribe',
        ],
        run: () => {
          ui().setDictationRequested(true);
          go('/captures');
        },
      },
      {
        id: 'action:new-dub',
        group: 'actions',
        icon: Film,
        label: t('palette.actions.newDub'),
        keywords: ['dub', 'dubbing', 'video', 'translate', 'localize', 'import video'],
        movesFocus: true,
        run: () => {
          useDubStore.getState().setImportRequested(true);
          go('/dubbing');
        },
      },
      {
        id: 'action:open-dub',
        group: 'actions',
        icon: FolderOpen,
        label: t('palette.actions.openDub'),
        keywords: ['dub', 'dubbing', 'projects', 'open'],
        run: () => go('/dubbing'),
      },
      {
        id: 'action:download-model',
        group: 'actions',
        icon: Download,
        label: t('palette.actions.downloadModel'),
        keywords: ['download', 'install', 'model', 'models', 'engine', 'weights', 'get model'],
        run: () => go('/models'),
      },
      {
        id: 'action:theme',
        group: 'actions',
        icon: Moon,
        label: t('palette.actions.switchTheme'),
        hint: t('palette.hints.themeTo', { theme: t(`settings.theme.options.${nextTheme}`) }),
        keywords: ['theme', 'dark mode', 'light mode', 'appearance', 'night', 'colors', 'toggle'],
        run: () => ui().setTheme(nextTheme),
      },
      {
        id: 'action:settings',
        group: 'actions',
        icon: Settings,
        label: t('palette.actions.openSettings'),
        keywords: ['settings', 'preferences', 'options', 'config'],
        keycaps: shortcutKeycaps(SHORTCUTS.settings),
        run: () => go('/settings'),
      },
      ...(isTauri
        ? [
            {
              id: 'action:logs',
              group: 'actions',
              icon: ScrollText,
              label: t('palette.actions.openLogs'),
              keywords: ['logs', 'debug', 'errors', 'diagnostics', 'console'],
              run: () => go('/settings/logs'),
            } satisfies PaletteItem,
          ]
        : []),
      {
        id: 'action:shortcuts',
        group: 'actions',
        icon: Keyboard,
        label: t('palette.actions.shortcuts'),
        keywords: ['keyboard', 'shortcuts', 'hotkeys', 'cheatsheet', 'keys', 'help'],
        keycaps: shortcutKeycaps(SHORTCUTS.cheatsheet),
        movesFocus: true,
        run: () => ui().setShortcutsOpen(true),
      },
    ];

    const routes = collectRouteEntries(Object.values(router.routesById) as unknown as RouteLike[])
      .filter((entry) => isTauri || !entry.tauriOnly)
      .map((entry): PaletteItem => {
        const label = entry.labelKey ? t(entry.labelKey) : entry.fallbackLabel;
        const parent = entry.parentLabelKey ? t(entry.parentLabelKey) : entry.parentFallbackLabel;
        return {
          id: `route:${entry.path}`,
          group: 'goTo',
          icon: entry.icon ?? ArrowRight,
          label,
          detail: parent,
          hint: parent,
          keywords: [...entry.keywords, entry.path],
          run: () => go(entry.path),
        };
      });

    const voices: PaletteItem[] = (profiles ?? []).map((profile) => ({
      id: `voice:${profile.id}`,
      group: 'voices',
      icon: Sparkles,
      label: profile.name,
      detail: profile.description ?? undefined,
      hint: profile.language,
      keywords: [profile.language],
      movesFocus: true,
      run: () => selectVoice(profile.id),
    }));

    const dubItems: PaletteItem[] = (dubs?.projects ?? []).map((dub) => ({
      id: `dub:${dub.id}`,
      group: 'dubs',
      icon: Film,
      label: dub.name,
      hint: dub.updated_at ? formatDate(dub.updated_at) : undefined,
      keywords: ['dub', ...dub.target_languages],
      run: () => go(`/dubbing/${dub.id}`),
    }));

    const takes: PaletteItem[] = (history?.items ?? [])
      .filter((take) => take.status === 'completed')
      .map((take) => ({
        id: `take:${take.id}`,
        group: 'takes',
        icon: Play,
        label: excerpt(take.text),
        detail: take.profile_name,
        hint: [take.duration ? formatDuration(take.duration) : null, formatDate(take.created_at)]
          .filter(Boolean)
          .join(' · '),
        keywords: [take.profile_name],
        run: () => playTake(take),
      }));

    return [...actions, ...routes, ...voices, ...dubItems, ...takes];
  }, [t, router, isTauri, profiles, history, dubs, theme]);
}
