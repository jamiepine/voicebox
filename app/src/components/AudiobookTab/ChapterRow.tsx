import { useSortable } from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Download,
  FileText,
  GripVertical,
  Loader2,
  MoreHorizontal,
  Play,
  RefreshCw,
  SlidersVertical,
  Wand2,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { Progress } from '@/components/ui/progress';
import { useToast } from '@/components/ui/use-toast';
import type {
  AudiobookAudioFormat,
  AudiobookChapterSummary,
  AudiobookOutputFormat,
  AudiobookSettings,
} from '@/lib/api/types';
import {
  bumpAudiobookAudioVersion,
  isChapterActive,
  useDownloadAudiobookChapter,
  useRestitchAudiobookChapter,
  useStartAudiobookChapter,
  useUpdateAudiobookChapter,
} from '@/lib/hooks/useAudiobook';
import { cn } from '@/lib/utils/cn';
import { ChapterPlayer } from './ChapterPlayer';
import {
  chapterFraction,
  chapterRemainingSeconds,
  formatClock,
  formatSpan,
  formatSpeed,
} from './format';
import { StatusBadge } from './StatusBadge';
import { WerBadge } from './TuneToolbar';

interface ChapterRowProps {
  chapter: AudiobookChapterSummary;
  number: number;
  isFirst: boolean;
  isLast: boolean;
  isCurrent: boolean;
  realtimeFactor?: number | null;
  outputFormat: AudiobookOutputFormat;
  /** Project settings with v2 defaults applied. */
  settings: AudiobookSettings;
  hasProfile: boolean;
  reorderDisabled: boolean;
  onMove: (delta: number) => void;
  onReview: () => void;
  dragHandleProps?: React.HTMLAttributes<HTMLButtonElement>;
  isDragging?: boolean;
}

export function ChapterRow({
  chapter,
  number,
  isFirst,
  isLast,
  isCurrent,
  realtimeFactor,
  outputFormat,
  settings,
  hasProfile,
  reorderDisabled,
  onMove,
  onReview,
  dragHandleProps,
  isDragging,
}: ChapterRowProps) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const updateChapter = useUpdateAudiobookChapter();
  const startChapter = useStartAudiobookChapter();
  const restitchChapter = useRestitchAudiobookChapter();
  const downloadChapter = useDownloadAudiobookChapter();
  const [tuneOpen, setTuneOpen] = useState(false);
  // The full player loads the chapter detail (all chunk texts); mount it only
  // once the row's player is used, so a long project doesn't fetch every chapter.
  const [playerLoaded, setPlayerLoaded] = useState(false);
  const [autoPlay, setAutoPlay] = useState(false);

  const active = isChapterActive(chapter.status);
  const completed = chapter.status === 'completed';
  const showPlayer = (completed && chapter.has_audio) || tuneOpen;
  const dirtyCount = chapter.dirty_count ?? 0;

  // The job rewrites the chapter file in place (e.g. after "Regenerate
  // changed"): reload the audio once it is complete again.
  const previousStatusRef = useRef(chapter.status);
  useEffect(() => {
    const previous = previousStatusRef.current;
    previousStatusRef.current = chapter.status;
    if (previous !== chapter.status && chapter.status === 'completed') {
      bumpAudiobookAudioVersion(chapter.id);
    }
  }, [chapter.status, chapter.id]);
  const fraction = chapterFraction(chapter);
  const remaining = chapterRemainingSeconds(chapter, realtimeFactor);
  const chapterSpeed =
    completed && chapter.duration && chapter.gen_seconds
      ? formatSpeed(chapter.duration / chapter.gen_seconds)
      : null;
  const canStart = chapter.include && !active && !completed && hasProfile;
  const canRestitch =
    !active && chapter.chunks_total > 0 && chapter.chunks_done >= chapter.chunks_total;
  const showProgress = active || (chapter.chunks_done > 0 && !completed);
  // Only a hint: chapters stitched before switching format (or without ffmpeg) have no MP3.
  const hasMp3 = outputFormat !== 'wav';

  const onError = (title: string) => (error: Error) =>
    toast({ title, description: error.message, variant: 'destructive' });

  const handleDownload = (format: AudiobookAudioFormat) => {
    downloadChapter.mutate(
      { chapterId: chapter.id, title: chapter.title, index: number - 1, format },
      {
        onError: (error) =>
          toast({
            title: t('audiobook.toast.downloadFailed'),
            description:
              format === 'mp3' && /not found/i.test(error.message)
                ? t('audiobook.chapters.mp3Missing')
                : error.message,
            variant: 'destructive',
          }),
      },
    );
  };

  return (
    <div
      className={cn(
        'rounded-lg border p-3 transition-colors',
        isCurrent ? 'border-accent/50 bg-accent/5' : 'hover:bg-muted/30',
        !chapter.include && 'opacity-60',
        isDragging && 'opacity-50 shadow-lg',
      )}
    >
      <div className="flex items-start gap-3">
        {dragHandleProps && !reorderDisabled ? (
          <button
            type="button"
            className="mt-0.5 shrink-0 cursor-grab touch-none text-muted-foreground transition-colors hover:text-foreground active:cursor-grabbing"
            aria-label={t('audiobook.chapters.dragHandle')}
            {...dragHandleProps}
          >
            <GripVertical className="h-4 w-4" />
          </button>
        ) : (
          <div className="w-4 shrink-0" />
        )}

        <Checkbox
          className="mt-0.5"
          checked={chapter.include}
          disabled={active || updateChapter.isPending}
          onCheckedChange={(include) =>
            updateChapter.mutate(
              { chapterId: chapter.id, data: { include } },
              { onError: onError(t('audiobook.toast.updateFailed')) },
            )
          }
          aria-label={t('audiobook.chapters.includeLabel', { title: chapter.title })}
        />

        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <span className="shrink-0 text-xs font-medium tabular-nums text-muted-foreground">
              {String(number).padStart(2, '0')}
            </span>
            <button
              type="button"
              onClick={onReview}
              className="min-w-0 truncate text-left text-sm font-medium hover:underline"
              title={chapter.title}
            >
              {chapter.title}
            </button>
          </div>

          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
            <span>{t('audiobook.chapters.words', { count: chapter.words })}</span>
            <span>
              {completed && chapter.duration
                ? t('audiobook.chapters.duration', { duration: formatClock(chapter.duration) })
                : t('audiobook.chapters.estDuration', {
                    duration: formatSpan(chapter.est_seconds),
                  })}
            </span>
            <span>{t('audiobook.chapters.chunks', { count: chapter.chunks_total })}</span>
            {chapter.warnings_count > 0 && (
              <button
                type="button"
                onClick={onReview}
                className="flex items-center gap-1 text-amber-600 hover:underline dark:text-amber-400"
              >
                <AlertTriangle className="h-3 w-3" />
                {t('audiobook.chapters.warnings', { count: chapter.warnings_count })}
              </button>
            )}
            {chapter.changes_count > 0 && (
              <button
                type="button"
                onClick={onReview}
                className="flex items-center gap-1 hover:text-foreground hover:underline"
              >
                <Wand2 className="h-3 w-3" />
                {t('audiobook.chapters.changes', { count: chapter.changes_count })}
              </button>
            )}
            {chapterSpeed && (
              <span>
                {t('audiobook.chapters.generatedIn', {
                  duration: formatSpan(chapter.gen_seconds),
                  speed: chapterSpeed,
                })}
              </span>
            )}
            {chapter.avg_wer !== null && chapter.avg_wer !== undefined && (
              <WerBadge wer={chapter.avg_wer} maxWer={settings.max_wer} />
            )}
            {dirtyCount > 0 && (
              <button
                type="button"
                onClick={() => setTuneOpen(true)}
                className="flex items-center gap-1 text-amber-600 hover:underline dark:text-amber-400"
              >
                <SlidersVertical className="h-3 w-3" />
                {t('audiobook.chapters.dirty', { count: dirtyCount })}
              </button>
            )}
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <StatusBadge status={chapter.status} />
          {canStart && (
            <Button
              variant="ghost"
              size="icon"
              className="h-8 w-8"
              disabled={startChapter.isPending}
              onClick={() =>
                startChapter.mutate(chapter.id, {
                  onError: onError(t('audiobook.toast.startFailed')),
                })
              }
              title={
                chapter.chunks_done > 0
                  ? t('audiobook.chapters.resume')
                  : t('audiobook.chapters.start')
              }
              aria-label={
                chapter.chunks_done > 0
                  ? t('audiobook.chapters.resume')
                  : t('audiobook.chapters.start')
              }
            >
              {startChapter.isPending ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Play className="h-4 w-4" />
              )}
            </Button>
          )}
          {chapter.has_audio && (
            <Button
              variant="ghost"
              size="icon"
              className="h-8 w-8"
              disabled={downloadChapter.isPending}
              onClick={() => handleDownload('wav')}
              title={t('audiobook.chapters.download')}
              aria-label={t('audiobook.chapters.download')}
            >
              {downloadChapter.isPending ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Download className="h-4 w-4" />
              )}
            </Button>
          )}
          <Button
            variant="ghost"
            size="icon"
            className={cn('h-8 w-8', tuneOpen && 'bg-accent/15 text-accent')}
            onClick={() => setTuneOpen(!tuneOpen)}
            title={t('audiobook.chapters.tune')}
            aria-label={t('audiobook.chapters.tune')}
            aria-expanded={tuneOpen}
            disabled={chapter.chunks_total === 0}
          >
            <SlidersVertical className="h-4 w-4" />
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="h-8 w-8"
            onClick={onReview}
            title={t('audiobook.chapters.review')}
            aria-label={t('audiobook.chapters.review')}
          >
            <FileText className="h-4 w-4" />
          </Button>
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button
                variant="ghost"
                size="icon"
                className="h-8 w-8"
                aria-label={t('audiobook.chapters.moreActions', { title: chapter.title })}
              >
                <MoreHorizontal className="h-4 w-4" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <DropdownMenuItem disabled={reorderDisabled || isFirst} onClick={() => onMove(-1)}>
                <ArrowUp className="mr-2 h-4 w-4" />
                {t('audiobook.chapters.moveUp')}
              </DropdownMenuItem>
              <DropdownMenuItem disabled={reorderDisabled || isLast} onClick={() => onMove(1)}>
                <ArrowDown className="mr-2 h-4 w-4" />
                {t('audiobook.chapters.moveDown')}
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                disabled={!canRestitch || restitchChapter.isPending}
                onClick={() =>
                  restitchChapter.mutate(chapter.id, {
                    onError: onError(t('audiobook.toast.restitchFailed')),
                  })
                }
              >
                <RefreshCw className="mr-2 h-4 w-4" />
                {t('audiobook.chapters.restitch')}
              </DropdownMenuItem>
              {chapter.has_audio && hasMp3 && (
                <DropdownMenuItem onClick={() => handleDownload('mp3')}>
                  <Download className="mr-2 h-4 w-4" />
                  {t('audiobook.chapters.downloadMp3')}
                </DropdownMenuItem>
              )}
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>

      {showProgress && (
        <div className="mt-3 flex items-center gap-3 pl-[3.25rem]">
          <Progress value={fraction * 100} className="h-1.5 flex-1" />
          <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
            {t('audiobook.chapters.chunkProgress', {
              done: chapter.chunks_done,
              total: chapter.chunks_total,
            })}
            {active && remaining !== null && remaining > 0 && (
              <> · {t('audiobook.chapters.eta', { duration: formatSpan(remaining) })}</>
            )}
          </span>
        </div>
      )}

      {chapter.status === 'failed' && chapter.error && (
        <p className="mt-2 pl-[3.25rem] text-xs text-destructive">{chapter.error}</p>
      )}

      {showPlayer && chapter.chunks_total > 0 && (
        <div className="mt-3 pl-[3.25rem]">
          {playerLoaded || tuneOpen ? (
            <ChapterPlayer
              chapter={chapter}
              settings={settings}
              tuneOpen={tuneOpen}
              autoPlay={autoPlay}
            />
          ) : (
            <ChapterPlayerPlaceholder
              title={chapter.title}
              duration={chapter.duration ?? null}
              onActivate={(play) => {
                if (play) setAutoPlay(true);
                setPlayerLoaded(true);
              }}
            />
          )}
        </div>
      )}
    </div>
  );
}

interface ChapterPlayerPlaceholderProps {
  title: string;
  duration: number | null;
  /** Load the real player; play starts playback once it is mounted. */
  onActivate: (play: boolean) => void;
}

/** Light stand-in for {@link ChapterPlayer} until the row's player is used. */
function ChapterPlayerPlaceholder({ title, duration, onActivate }: ChapterPlayerPlaceholderProps) {
  const { t } = useTranslation();
  return (
    <div className="space-y-2" onPointerEnter={() => onActivate(false)}>
      <div className="flex items-center gap-1">
        <div className="w-7" />
        <Button
          variant="secondary"
          size="icon"
          className="h-8 w-8 rounded-full"
          onClick={() => onActivate(true)}
          title={t('audiobook.player.play')}
          aria-label={t('audiobook.player.play')}
        >
          <Play className="h-4 w-4" />
        </Button>
        <div className="w-7" />
        <span className="ml-2 text-xs tabular-nums text-muted-foreground">
          {formatClock(0)} / {formatClock(duration ?? 0)}
        </span>
      </div>
      <button
        type="button"
        className="block h-7 w-full rounded bg-muted/40"
        onClick={() => onActivate(false)}
        aria-label={t('audiobook.player.timelineLabel', { title })}
      />
    </div>
  );
}

type SortableChapterRowProps = Omit<ChapterRowProps, 'dragHandleProps' | 'isDragging'>;

export function SortableChapterRow(props: SortableChapterRowProps) {
  const { attributes, listeners, setNodeRef, transform, transition, isDragging } = useSortable({
    id: props.chapter.id,
    disabled: props.reorderDisabled,
  });

  const style = {
    transform: CSS.Transform.toString(transform),
    transition,
  };

  return (
    <div ref={setNodeRef} style={style} {...attributes}>
      <ChapterRow {...props} dragHandleProps={listeners} isDragging={isDragging} />
    </div>
  );
}
