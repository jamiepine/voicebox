import { useNavigate } from '@tanstack/react-router';
import { useCallback } from 'react';
import { useUIStore } from '@/stores/uiStore';

/** Opens the Voices page with the create dialog in the given mode. */
export function useNewVoice() {
  const navigate = useNavigate();
  const setInitialSource = useUIStore((state) => state.setProfileFormInitialSource);
  const setEditingProfileId = useUIStore((state) => state.setEditingProfileId);
  const setProfileDialogOpen = useUIStore((state) => state.setProfileDialogOpen);

  return useCallback(
    async (source: 'clone' | 'design' = 'clone') => {
      setEditingProfileId(null);
      // A saved draft reopens in its own mode; only a fresh dialog takes the requested one.
      setInitialSource(useUIStore.getState().profileFormDraft ? null : source);
      await navigate({ to: '/voices' });
      setProfileDialogOpen(true);
    },
    [navigate, setEditingProfileId, setInitialSource, setProfileDialogOpen],
  );
}
