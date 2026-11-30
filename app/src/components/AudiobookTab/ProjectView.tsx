import { AlertTriangle } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import type { VoiceProfileResponse } from '@/lib/api/types';
import { useAudiobookProject, useUpdateAudiobookProject } from '@/lib/hooks/useAudiobook';
import { ChapterList } from './ChapterList';
import { ChapterReview } from './ChapterReview';
import { ProjectHeader } from './ProjectHeader';
import { ProjectSettings } from './ProjectSettings';

interface ProjectViewProps {
  projectId: string;
  profiles: VoiceProfileResponse[];
  defaultProfileId: string | null;
  bottomPadding: number;
}

export function ProjectView({
  projectId,
  profiles,
  defaultProfileId,
  bottomPadding,
}: ProjectViewProps) {
  const { t } = useTranslation();
  const { data: project, isLoading, error } = useAudiobookProject(projectId);
  const updateProject = useUpdateAudiobookProject();
  const [reviewChapterId, setReviewChapterId] = useState<string | null>(null);
  const autoAssignedRef = useRef(false);

  // A project imported without a profile gets the default one pre-selected,
  // so Start is one click away. Only for drafts, and only once per mount.
  useEffect(() => {
    if (!project || autoAssignedRef.current) return;
    if (project.profile_id || !defaultProfileId || project.status !== 'draft') return;
    autoAssignedRef.current = true;
    updateProject.mutate({ projectId: project.id, data: { profile_id: defaultProfileId } });
  }, [project, defaultProfileId, updateProject]);

  if (isLoading) {
    return (
      <div className="flex items-center justify-center h-full">
        <div className="text-muted-foreground">{t('audiobook.loading')}</div>
      </div>
    );
  }

  if (!project) {
    return (
      <div className="flex items-center justify-center h-full text-muted-foreground">
        <div className="text-center">
          <p className="text-lg font-medium mb-2">{t('audiobook.notFound.title')}</p>
          <p className="text-sm">
            {error instanceof Error ? error.message : t('audiobook.notFound.hint')}
          </p>
        </div>
      </div>
    );
  }

  const reviewIndex = project.chapters.findIndex((c) => c.id === reviewChapterId);

  return (
    <div className="flex flex-col h-full min-h-0 overflow-hidden">
      <div
        className="flex-1 min-h-0 overflow-y-auto overflow-x-hidden space-y-4 pt-2"
        style={{ paddingBottom: `${bottomPadding}px` }}
      >
        <ProjectHeader project={project} profiles={profiles} />

        {project.import_warnings.length > 0 && (
          <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 p-3 text-sm">
            <div className="flex items-center gap-2 font-medium text-amber-600 dark:text-amber-400">
              <AlertTriangle className="h-4 w-4" />
              {t('audiobook.importWarnings', { count: project.import_warnings.length })}
            </div>
            <ul className="mt-2 space-y-1 text-xs text-muted-foreground list-disc pl-5">
              {project.import_warnings.map((warning, i) => (
                // biome-ignore lint/suspicious/noArrayIndexKey: warnings are plain strings that may repeat
                <li key={i}>{warning}</li>
              ))}
            </ul>
          </div>
        )}

        <ProjectSettings key={project.id} project={project} />

        <ChapterList project={project} onReview={setReviewChapterId} />
      </div>

      <ChapterReview
        chapterId={reviewChapterId}
        chapterNumber={reviewIndex >= 0 ? reviewIndex + 1 : null}
        maxWer={project.settings.max_wer ?? undefined}
        onOpenChange={(open) => {
          if (!open) setReviewChapterId(null);
        }}
      />
    </div>
  );
}
