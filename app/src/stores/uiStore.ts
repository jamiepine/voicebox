import { create } from 'zustand';
import { persist } from 'zustand/middleware';

export type Theme = 'light' | 'dark' | 'system';

export function resolveTheme(theme: Theme): 'light' | 'dark' {
  if (theme !== 'system') return theme;
  if (typeof window === 'undefined') return 'dark';
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function applyTheme(theme: Theme) {
  if (typeof document === 'undefined') return;
  document.documentElement.classList.toggle('dark', resolveTheme(theme) === 'dark');
}

// Draft state for the create voice profile form
export interface ProfileFormDraft {
  name: string;
  description: string;
  language: string;
  personality: string;
  referenceText: string;
  sampleMode: 'upload' | 'record' | 'system';
  /** Which creation mode was open, so a restored draft reopens as itself. */
  voiceSource?: 'clone' | 'builtin' | 'design';
  /** Voice description for a designed profile. */
  designPrompt?: string;
  defaultEngine?: string;
  defaultModelSize?: string;
  // Note: File objects can't be persisted, so we store metadata
  sampleFileName?: string;
  sampleFileType?: string;
  sampleFileData?: string; // Base64 encoded
}

interface UIStore {
  // Sidebar
  sidebarOpen: boolean;
  setSidebarOpen: (open: boolean) => void;

  // Modals
  profileDialogOpen: boolean;
  setProfileDialogOpen: (open: boolean) => void;
  editingProfileId: string | null;
  setEditingProfileId: (id: string | null) => void;

  generationDialogOpen: boolean;
  setGenerationDialogOpen: (open: boolean) => void;

  // Selected profile for generation
  selectedProfileId: string | null;
  setSelectedProfileId: (id: string | null) => void;

  // Currently selected engine (synced from generation form)
  selectedEngine: string;
  setSelectedEngine: (engine: string) => void;

  // Model size the generation form starts with, e.g. the starter tier's size after setup
  selectedModelSize: '1.7B' | '0.6B' | '1B' | '3B' | null;
  setSelectedModelSize: (size: '1.7B' | '0.6B' | '1B' | '3B' | null) => void;

  // TTS model_name the generate form would use (drives Speech readiness)
  selectedSpeechModel: string;
  setSelectedSpeechModel: (modelName: string) => void;

  // Selected voice in Voices tab inspector
  selectedVoiceId: string | null;
  setSelectedVoiceId: (id: string | null) => void;

  // Profile form draft (for persisting create voice modal state)
  profileFormDraft: ProfileFormDraft | null;
  setProfileFormDraft: (draft: ProfileFormDraft | null) => void;

  // Command palette and keyboard shortcut cheatsheet
  commandPaletteOpen: boolean;
  setCommandPaletteOpen: (open: boolean) => void;
  shortcutsOpen: boolean;
  setShortcutsOpen: (open: boolean) => void;

  // One-shot requests the palette makes of the screen it navigates to
  /** Create-voice mode the profile dialog should open in. */
  profileFormInitialSource: 'clone' | 'design' | null;
  setProfileFormInitialSource: (source: 'clone' | 'design' | null) => void;
  /** Start recording as soon as the Captures screen can. */
  dictationRequested: boolean;
  setDictationRequested: (requested: boolean) => void;
  /** Put the cursor in the script box once the Generate screen is up. */
  composerFocusRequested: boolean;
  setComposerFocusRequested: (requested: boolean) => void;

  // Labelled sidebar: null follows the window width until the user picks
  showNavLabels: boolean | null;
  setShowNavLabels: (show: boolean | null) => void;

  // Theme
  theme: Theme;
  setTheme: (theme: Theme) => void;

  // Selected microphone device ID for dictation / captures (null = system default)
  selectedMicDeviceId: string | null;
  setSelectedMicDeviceId: (id: string | null) => void;
}

export const useUIStore = create<UIStore>()(
  persist(
    (set) => ({
      sidebarOpen: true,
      setSidebarOpen: (open) => set({ sidebarOpen: open }),

      profileDialogOpen: false,
      setProfileDialogOpen: (open) => set({ profileDialogOpen: open }),
      editingProfileId: null,
      setEditingProfileId: (id) => set({ editingProfileId: id }),

      generationDialogOpen: false,
      setGenerationDialogOpen: (open) => set({ generationDialogOpen: open }),

      selectedProfileId: null,
      setSelectedProfileId: (id) => set({ selectedProfileId: id }),

      selectedEngine: 'qwen',
      setSelectedEngine: (engine) => set({ selectedEngine: engine }),

      selectedModelSize: null,
      setSelectedModelSize: (size) => set({ selectedModelSize: size }),

      selectedSpeechModel: 'qwen-tts-1.7B',
      setSelectedSpeechModel: (modelName) => set({ selectedSpeechModel: modelName }),

      selectedVoiceId: null,
      setSelectedVoiceId: (id) => set({ selectedVoiceId: id }),

      profileFormDraft: null,
      setProfileFormDraft: (draft) => set({ profileFormDraft: draft }),

      commandPaletteOpen: false,
      setCommandPaletteOpen: (open) => set({ commandPaletteOpen: open }),
      shortcutsOpen: false,
      setShortcutsOpen: (open) => set({ shortcutsOpen: open }),

      profileFormInitialSource: null,
      setProfileFormInitialSource: (source) => set({ profileFormInitialSource: source }),
      dictationRequested: false,
      setDictationRequested: (requested) => set({ dictationRequested: requested }),
      composerFocusRequested: false,
      setComposerFocusRequested: (requested) => set({ composerFocusRequested: requested }),

      showNavLabels: null,
      setShowNavLabels: (show) => set({ showNavLabels: show }),

      theme: 'system',
      setTheme: (theme) => {
        set({ theme });
        applyTheme(theme);
      },

      selectedMicDeviceId: null,
      setSelectedMicDeviceId: (id) => set({ selectedMicDeviceId: id }),
    }),
    {
      name: 'voicebox-ui',
      partialize: (state) => ({
        selectedProfileId: state.selectedProfileId,
        theme: state.theme,
        showNavLabels: state.showNavLabels,
        selectedMicDeviceId: state.selectedMicDeviceId,
      }),
      onRehydrateStorage: () => (state) => {
        if (state) applyTheme(state.theme);
      },
    },
  ),
);
