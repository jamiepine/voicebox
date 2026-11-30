import { create } from 'zustand';

interface SetupStore {
  /** Whether the full-window setup wizard is showing instead of the app. */
  open: boolean;
  openSetup: () => void;
  closeSetup: () => void;
}

export const useSetupStore = create<SetupStore>((set) => ({
  open: false,
  openSetup: () => set({ open: true }),
  closeSetup: () => set({ open: false }),
}));
