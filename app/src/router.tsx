import {
  createRootRoute,
  createRoute,
  createRouter,
  Outlet,
  redirect,
} from '@tanstack/react-router';
import {
  AudioLines,
  Box,
  Captions,
  Cpu,
  Film,
  History,
  House,
  Info,
  Mic,
  Plug,
  ScrollText,
  Settings,
  Sparkles,
  Volume2,
  Wand2,
} from 'lucide-react';
import { AppFrame } from '@/components/AppFrame/AppFrame';
import { AudiobookTab } from '@/components/AudiobookTab/AudiobookTab';
import { CapturesTab } from '@/components/CapturesTab/CapturesTab';
import { DubbingTab } from '@/components/DubbingTab/DubbingTab';
import { DubEditor } from '@/components/DubbingTab/DubEditor';
import { CommandPalette } from '@/components/CommandPalette/CommandPalette';
import { ShortcutCheatsheet } from '@/components/CommandPalette/ShortcutCheatsheet';
import { EffectsTab } from '@/components/EffectsTab/EffectsTab';
import { HomeTab } from '@/components/HomeTab/HomeTab';
import { MainEditor } from '@/components/MainEditor/MainEditor';
import { MicrophonePermissionDialog } from '@/components/MicrophonePermissionDialog/MicrophonePermissionDialog';
import { ModelsTab } from '@/components/ModelsTab/ModelsTab';
import { PageReadinessBanner } from '@/components/Readiness/ReadinessBanner';
import { ServerDownBanner } from '@/components/Readiness/ServerDownBanner';
import { AboutPage } from '@/components/ServerTab/AboutPage';
import { CapturesPage } from '@/components/ServerTab/CapturesPage';
import { ChangelogPage } from '@/components/ServerTab/ChangelogPage';
import { GeneralPage } from '@/components/ServerTab/GeneralPage';
import { GenerationPage } from '@/components/ServerTab/GenerationPage';
import { GpuPage } from '@/components/ServerTab/GpuPage';
import { LogsPage } from '@/components/ServerTab/LogsPage';
import { MCPPage } from '@/components/ServerTab/MCPPage';
import { SettingsLayout } from '@/components/ServerTab/ServerTab';
import { Sidebar } from '@/components/Sidebar';
import { StoriesTab } from '@/components/StoriesTab/StoriesTab';
import { Toaster } from '@/components/ui/toaster';
import { VoicesTab } from '@/components/VoicesTab/VoicesTab';
import { useGenerationProgress } from '@/lib/hooks/useGenerationProgress';
import { useGlobalShortcuts } from '@/lib/hooks/useGlobalShortcuts';
import { useModelDownloadToast } from '@/lib/hooks/useModelDownloadToast';
import { LABELLED_SIDEBAR_WIDTH, RAIL_WIDTH, useNavLabels } from '@/lib/hooks/useNavLabels';
import { MODEL_DISPLAY_NAMES, useRestoreActiveTasks } from '@/lib/hooks/useRestoreActiveTasks';
import {
  type EngineCapabilityFilter,
  isEngineCapabilityFilter,
} from '@/lib/utils/engineCapabilities';

// Simple platform check that works in both web and Tauri
const isMacOS = () => navigator.platform.toLowerCase().includes('mac');

// Root layout component
function RootLayout() {
  // Monitor active downloads/generations and show toasts for them
  const activeDownloads = useRestoreActiveTasks();

  // Subscribe to SSE for pending generations — handles completion, auto-play, and history refresh
  useGenerationProgress();

  useGlobalShortcuts();

  const labelled = useNavLabels();
  const sidebarWidth = labelled ? LABELLED_SIDEBAR_WIDTH : RAIL_WIDTH;

  return (
    <AppFrame>
      <div
        className="flex flex-1 min-h-0 overflow-hidden"
        style={{ '--sidebar-width': sidebarWidth } as React.CSSProperties}
      >
        <Sidebar isMacOS={isMacOS()} labelled={labelled} />

        <main
          className="flex-1 overflow-hidden flex flex-col transition-[margin] duration-200"
          style={{ marginLeft: 'var(--sidebar-width)' }}
        >
          <div className="container mx-auto px-8 max-w-[1800px] h-full overflow-hidden flex flex-col">
            <ServerDownBanner />
            <PageReadinessBanner />
            <div className="flex min-h-0 flex-1 flex-col">
              <Outlet />
            </div>
          </div>
        </main>
      </div>

      {/* Show download toasts for any active downloads (from anywhere) */}
      {activeDownloads.map((download) => {
        const displayName = MODEL_DISPLAY_NAMES[download.model_name] || download.model_name;
        return (
          <DownloadToastRestorer
            key={download.model_name}
            modelName={download.model_name}
            displayName={displayName}
          />
        );
      })}

      <MicrophonePermissionDialog />
      <CommandPalette />
      <ShortcutCheatsheet />
      <Toaster />
    </AppFrame>
  );
}

/**
 * Component that restores a download toast for a specific model.
 */
function DownloadToastRestorer({
  modelName,
  displayName,
}: {
  modelName: string;
  displayName: string;
}) {
  // Use the download toast hook to restore the toast
  useModelDownloadToast({
    modelName,
    displayName,
    enabled: true,
  });

  return null;
}

// Root route with layout
const rootRoute = createRootRoute({
  component: RootLayout,
});

// Index route (home)
const indexRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/',
  component: HomeTab,
  staticData: {
    command: {
      labelKey: 'nav.home',
      icon: House,
      keywords: ['start', 'dashboard', 'overview', 'recent', 'launchpad'],
    },
  },
});

// Generate route
const generateRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/generate',
  component: MainEditor,
  staticData: {
    command: {
      labelKey: 'nav.generate',
      icon: Volume2,
      keywords: ['tts', 'speak', 'say', 'text to speech', 'synthesize', 'speech'],
    },
  },
});

// Stories route
const storiesRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/stories',
  component: StoriesTab,
  staticData: {
    command: {
      labelKey: 'nav.stories',
      icon: AudioLines,
      keywords: ['timeline', 'track', 'scenes', 'dialogue', 'podcast', 'audiobook'],
    },
  },
});

// Dubbing routes
const dubbingRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/dubbing',
  component: DubbingTab,
  staticData: {
    command: {
      labelKey: 'nav.dubbing',
      icon: Film,
      keywords: ['dub', 'dubbing', 'video', 'translate', 'localize', 'subtitles', 'voice over'],
    },
  },
});

const dubbingProjectRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/dubbing/$projectId',
  component: DubEditor,
});

// Audiobook route
const audiobookRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/audiobook',
  component: AudiobookTab,
});

// Voices route
const voicesRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/voices',
  component: VoicesTab,
  staticData: {
    command: {
      labelKey: 'nav.voices',
      icon: Mic,
      keywords: ['profiles', 'clone', 'characters', 'speakers'],
    },
  },
});

// Captures route (prototype — will replace AudioTab once the new flow is ready)
const capturesRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/captures',
  component: CapturesTab,
  staticData: {
    command: {
      labelKey: 'nav.captures',
      icon: Captions,
      keywords: ['dictation', 'transcripts', 'recordings', 'speech to text', 'stt', 'transcribe'],
    },
  },
});

// Effects route
const effectsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/effects',
  component: EffectsTab,
  staticData: {
    command: {
      labelKey: 'nav.effects',
      icon: Wand2,
      keywords: ['reverb', 'echo', 'pitch', 'filter', 'presets', 'audio effects'],
    },
  },
});

// Models route
const modelsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/models',
  component: ModelsTab,
  staticData: {
    command: {
      labelKey: 'nav.models',
      icon: Box,
      keywords: ['download', 'install', 'engines', 'weights', 'whisper', 'qwen'],
    },
  },
  validateSearch: (search: Record<string, unknown>): { capability?: EngineCapabilityFilter } =>
    isEngineCapabilityFilter(search.capability) ? { capability: search.capability } : {},
});

// Settings layout route (parent for sub-tabs)
const settingsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/settings',
  component: SettingsLayout,
  staticData: {
    command: {
      labelKey: 'nav.settings',
      icon: Settings,
      keywords: ['preferences', 'options', 'config'],
    },
  },
});

// Settings sub-routes
const settingsGeneralRoute = createRoute({
  getParentRoute: () => settingsRoute,
  path: '/',
  component: GeneralPage,
  staticData: {
    command: {
      labelKey: 'settings.tabs.general',
      icon: Settings,
      keywords: [
        'theme',
        'language',
        'appearance',
        'dark mode',
        'server',
        'startup',
        'sidebar',
        'labels',
      ],
    },
  },
});

const settingsGenerationRoute = createRoute({
  getParentRoute: () => settingsRoute,
  path: '/generation',
  component: GenerationPage,
  staticData: {
    command: {
      labelKey: 'settings.tabs.generation',
      icon: Sparkles,
      keywords: ['chunk', 'crossfade', 'normalize', 'autoplay'],
    },
  },
});

const settingsCapturesRoute = createRoute({
  getParentRoute: () => settingsRoute,
  path: '/captures',
  component: CapturesPage,
  staticData: {
    command: {
      labelKey: 'settings.tabs.captures',
      icon: Captions,
      keywords: ['dictation', 'hotkey', 'chord', 'refine', 'microphone'],
    },
  },
});

const settingsMCPRoute = createRoute({
  getParentRoute: () => settingsRoute,
  path: '/mcp',
  component: MCPPage,
  staticData: {
    command: {
      labelKey: 'settings.tabs.mcp',
      icon: Plug,
      keywords: ['agents', 'model context protocol', 'claude', 'integrations', 'api'],
    },
  },
});

const settingsGpuRoute = createRoute({
  getParentRoute: () => settingsRoute,
  path: '/gpu',
  component: GpuPage,
  staticData: {
    command: {
      labelKey: 'settings.tabs.gpu',
      icon: Cpu,
      keywords: ['cuda', 'rocm', 'metal', 'accelerator', 'hardware', 'performance'],
      tauriOnly: true,
    },
  },
});

const settingsChangelogRoute = createRoute({
  getParentRoute: () => settingsRoute,
  path: '/changelog',
  component: ChangelogPage,
  staticData: {
    command: {
      labelKey: 'settings.tabs.changelog',
      icon: History,
      keywords: ['release notes', 'whats new', 'updates', 'version'],
    },
  },
});

const settingsLogsRoute = createRoute({
  getParentRoute: () => settingsRoute,
  path: '/logs',
  component: LogsPage,
  staticData: {
    command: {
      labelKey: 'settings.tabs.logs',
      icon: ScrollText,
      keywords: ['debug', 'errors', 'diagnostics', 'console'],
      tauriOnly: true,
    },
  },
});

const settingsAboutRoute = createRoute({
  getParentRoute: () => settingsRoute,
  path: '/about',
  component: AboutPage,
  staticData: {
    command: {
      labelKey: 'settings.tabs.about',
      icon: Info,
      keywords: ['version', 'licence', 'license', 'credits', 'github'],
    },
  },
});

// Redirect old /server path to /settings
const serverRedirectRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/server',
  staticData: { command: { hidden: true } },
  beforeLoad: () => {
    throw redirect({ to: '/settings' });
  },
});

// Route tree
const routeTree = rootRoute.addChildren([
  indexRoute,
  generateRoute,
  storiesRoute,
  audiobookRoute,
  capturesRoute,
  voicesRoute,
  effectsRoute,
  modelsRoute,
  settingsRoute.addChildren([
    settingsGeneralRoute,
    settingsGenerationRoute,
    settingsCapturesRoute,
    settingsMCPRoute,
    settingsGpuRoute,
    settingsLogsRoute,
    settingsChangelogRoute,
    settingsAboutRoute,
  ]),
  serverRedirectRoute,
]);

// Create router
export const router = createRouter({ routeTree });

// Register router for type safety
declare module '@tanstack/react-router' {
  interface Register {
    router: typeof router;
  }
}
