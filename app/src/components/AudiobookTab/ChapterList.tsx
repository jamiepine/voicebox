import {
  closestCenter,
  DndContext,
  type DragEndEvent,
  KeyboardSensor,
  PointerSensor,
  useSensor,
  useSensors,
} from '@dnd-kit/core';
import {
  arrayMove,
  SortableContext,
  sortableKeyboardCoordinates,
  verticalListSortingStrategy,
} from '@dnd-kit/sortable';
import { useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { useToast } from '@/components/ui/use-toast';
import type { AudiobookProjectDetail } from '@/lib/api/types';
import {
  isChapterActive,
  isProjectActive,
  useReorderAudiobookChapters,
  useUpdateAudiobookChapter,
} from '@/lib/hooks/useAudiobook';
import { SortableChapterRow } from './ChapterRow';
import { formatSpan } from './format';
import { withSettingsDefaults } from './tuning';

interface ChapterListProps {
  project: AudiobookProjectDetail;
  onReview: (chapterId: string) => void;
}

export function ChapterList({ project, onReview }: ChapterListProps) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const reorder = useReorderAudiobookChapters();
  const updateChapter = useUpdateAudiobookChapter();
  const active = isProjectActive(project);

  const chapters = useMemo(
    () => [...project.chapters].sort((a, b) => a.chapter_index - b.chapter_index),
    [project.chapters],
  );
  const chapterIds = useMemo(() => chapters.map((c) => c.id), [chapters]);
  const settings = useMemo(() => withSettingsDefaults(project.settings), [project.settings]);

  const included = chapters.filter((c) => c.include);
  const totalWords = included.reduce((sum, c) => sum + c.words, 0);
  const totalEst = included.reduce((sum, c) => sum + c.est_seconds, 0);
  const allIncluded = chapters.length > 0 && included.length === chapters.length;

  const sensors = useSensors(
    useSensor(PointerSensor, { activationConstraint: { distance: 8 } }),
    useSensor(KeyboardSensor, { coordinateGetter: sortableKeyboardCoordinates }),
  );

  const handleDragEnd = (event: DragEndEvent) => {
    const { active: dragged, over } = event;
    if (!over || dragged.id === over.id) return;
    const oldIndex = chapterIds.indexOf(String(dragged.id));
    const newIndex = chapterIds.indexOf(String(over.id));
    if (oldIndex === -1 || newIndex === -1) return;
    reorder.mutate(
      { projectId: project.id, chapterIds: arrayMove(chapterIds, oldIndex, newIndex) },
      {
        onError: (error) =>
          toast({
            title: t('audiobook.toast.reorderFailed'),
            description: error.message,
            variant: 'destructive',
          }),
      },
    );
  };

  const moveChapter = (chapterId: string, delta: number) => {
    const from = chapterIds.indexOf(chapterId);
    const to = from + delta;
    if (from === -1 || to < 0 || to >= chapterIds.length) return;
    reorder.mutate(
      { projectId: project.id, chapterIds: arrayMove(chapterIds, from, to) },
      {
        onError: (error) =>
          toast({
            title: t('audiobook.toast.reorderFailed'),
            description: error.message,
            variant: 'destructive',
          }),
      },
    );
  };

  const setAllIncluded = (include: boolean) => {
    for (const chapter of chapters) {
      if (chapter.include === include || isChapterActive(chapter.status)) continue;
      updateChapter.mutate(
        { chapterId: chapter.id, data: { include } },
        {
          onError: (error) =>
            toast({
              title: t('audiobook.toast.updateFailed'),
              description: error.message,
              variant: 'destructive',
            }),
        },
      );
    }
  };

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 px-1">
        <h3 className="text-base font-semibold">
          {t('audiobook.chapters.title', { count: chapters.length })}
        </h3>
        <span className="text-xs text-muted-foreground">
          {t('audiobook.chapters.totals', {
            included: included.length,
            words: totalWords.toLocaleString(),
            duration: formatSpan(totalEst),
          })}
        </span>
        <div className="flex-1" />
        <Button
          variant="ghost"
          size="sm"
          className="h-7 text-xs"
          disabled={active || chapters.length === 0}
          onClick={() => setAllIncluded(!allIncluded)}
        >
          {allIncluded ? t('audiobook.chapters.excludeAll') : t('audiobook.chapters.includeAll')}
        </Button>
      </div>

      {chapters.length === 0 ? (
        <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
          {t('audiobook.chapters.empty')}
        </div>
      ) : (
        <DndContext sensors={sensors} collisionDetection={closestCenter} onDragEnd={handleDragEnd}>
          <SortableContext items={chapterIds} strategy={verticalListSortingStrategy}>
            <div className="space-y-2">
              {chapters.map((chapter, index) => (
                <SortableChapterRow
                  key={chapter.id}
                  chapter={chapter}
                  number={index + 1}
                  isFirst={index === 0}
                  isLast={index === chapters.length - 1}
                  isCurrent={project.current_chapter_id === chapter.id}
                  realtimeFactor={project.realtime_factor}
                  outputFormat={project.settings.output_format}
                  settings={settings}
                  hasProfile={!!project.profile_id}
                  reorderDisabled={active || reorder.isPending}
                  onMove={(delta) => moveChapter(chapter.id, delta)}
                  onReview={() => onReview(chapter.id)}
                />
              ))}
            </div>
          </SortableContext>
        </DndContext>
      )}
    </div>
  );
}
