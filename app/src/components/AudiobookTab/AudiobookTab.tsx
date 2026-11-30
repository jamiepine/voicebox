import { useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { AudiobookProjectDetail } from '@/lib/api/types';
import { audiobookKeys, useAudiobookProjects } from '@/lib/hooks/useAudiobook';
import { useProfiles } from '@/lib/hooks/useProfiles';
import { usePlayerStore } from '@/stores/playerStore';
import { useUIStore } from '@/stores/uiStore';
import { cloneableProfiles, pickDefaultProfileId } from './format';
import { ProjectList } from './ProjectList';
import { ProjectView } from './ProjectView';
import { ZipDropPrompt, ZipDropZone, type ZipDropZoneHandle } from './ZipDropZone';

const SELECTED_PROJECT_KEY = 'voicebox-audiobook-selected-project';

function readStoredSelection(): string | null {
  try {
    return window.localStorage.getItem(SELECTED_PROJECT_KEY);
  } catch {
    return null;
  }
}

function writeStoredSelection(projectId: string | null) {
  try {
    if (projectId) window.localStorage.setItem(SELECTED_PROJECT_KEY, projectId);
    else window.localStorage.removeItem(SELECTED_PROJECT_KEY);
  } catch {
    // Storage unavailable (private mode etc.) — selection just isn't remembered.
  }
}

export function AudiobookTab() {
  const queryClient = useQueryClient();
  const { data: projects, isLoading } = useAudiobookProjects();
  const { data: allProfiles } = useProfiles();
  const globalProfileId = useUIStore((state) => state.selectedProfileId);
  const isPlayerOpen = !!usePlayerStore((state) => state.audioUrl);
  const dropZoneRef = useRef<ZipDropZoneHandle>(null);
  const [selectedId, setSelectedId] = useState<string | null>(readStoredSelection);

  const profiles = useMemo(() => cloneableProfiles(allProfiles), [allProfiles]);
  const defaultProfileId = useMemo(
    () => pickDefaultProfileId(profiles, projects, globalProfileId),
    [profiles, projects, globalProfileId],
  );

  useEffect(() => writeStoredSelection(selectedId), [selectedId]);

  // Keep the selection valid: drop a stale id, fall back to the newest project.
  // A just-imported project may not be in the (refetching) list yet, but its
  // detail is already cached by the import mutation, so keep it selected.
  useEffect(() => {
    if (!projects) return;
    if (selectedId && projects.some((p) => p.id === selectedId)) return;
    if (selectedId && queryClient.getQueryData(audiobookKeys.project(selectedId))) return;
    setSelectedId(projects.length > 0 ? projects[0].id : null);
  }, [projects, selectedId, queryClient]);

  const handleImported = useCallback((project: AudiobookProjectDetail) => {
    setSelectedId(project.id);
  }, []);

  const browse = useCallback(() => dropZoneRef.current?.browse(), []);

  // Leave room for the global audio player bar when it is open.
  const bottomPadding = isPlayerOpen ? 140 : 48;

  return (
    <ZipDropZone
      ref={dropZoneRef}
      className="flex flex-col h-full min-h-0 overflow-hidden -mx-8"
      defaultProfileId={defaultProfileId}
      onImported={handleImported}
    >
      <div className="flex-1 min-h-0 flex gap-6 overflow-hidden relative">
        {/* Left Column - Projects */}
        <div className="flex flex-col min-h-0 overflow-hidden w-full max-w-[360px] shrink-0">
          <ProjectList
            projects={projects ?? []}
            isLoading={isLoading}
            selectedId={selectedId}
            onSelect={setSelectedId}
            onNewFromZip={browse}
            bottomPadding={bottomPadding}
          />
        </div>

        {/* Right Column - Selected project */}
        <div className="flex flex-col min-h-0 overflow-hidden flex-1 pr-8">
          {selectedId ? (
            <ProjectView
              key={selectedId}
              projectId={selectedId}
              profiles={profiles}
              defaultProfileId={defaultProfileId}
              bottomPadding={bottomPadding}
            />
          ) : (
            <div className="flex-1 flex items-center justify-center py-10">
              <ZipDropPrompt onBrowse={browse} className="max-w-2xl" />
            </div>
          )}
        </div>
      </div>
    </ZipDropZone>
  );
}
