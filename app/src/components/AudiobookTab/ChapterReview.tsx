import { AlertTriangle, ArrowRight, Loader2, Play, RefreshCw, Save, Undo2 } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Textarea } from '@/components/ui/textarea';
import { useToast } from '@/components/ui/use-toast';
import type { AudiobookChange, AudiobookChapterDetail } from '@/lib/api/types';
import {
  isChapterActive,
  useAudiobookChapter,
  useRestitchAudiobookChapter,
  useSetAudiobookChapterText,
  useStartAudiobookChapter,
  useUpdateAudiobookChapter,
} from '@/lib/hooks/useAudiobook';
import { ChunkList } from './ChunkList';
import { formatClock, formatSpan } from './format';
import { StatusBadge } from './StatusBadge';

/** Backend caps the change log at this many entries. */
const CHANGES_CAP = 2000;

type ReviewTab = 'clean' | 'changes' | 'original' | 'chunks';

interface ChapterReviewProps {
  chapterId: string | null;
  chapterNumber: number | null;
  /** Project `max_wer`, for the chunk WER badges. */
  maxWer?: number;
  onOpenChange: (open: boolean) => void;
}

export function ChapterReview({
  chapterId,
  chapterNumber,
  maxWer,
  onOpenChange,
}: ChapterReviewProps) {
  const { t } = useTranslation();
  const { data: chapter, isLoading } = useAudiobookChapter(chapterId);
  const [tab, setTab] = useState<ReviewTab>('clean');

  useEffect(() => {
    if (chapterId) setTab('clean');
  }, [chapterId]);

  return (
    <Dialog open={!!chapterId} onOpenChange={onOpenChange}>
      <DialogContent className="flex h-[88vh] max-w-5xl flex-col gap-3 overflow-hidden">
        {!chapter ? (
          <>
            <DialogHeader>
              <DialogTitle>{t('audiobook.review.title')}</DialogTitle>
              <DialogDescription>
                {isLoading ? t('audiobook.loading') : t('audiobook.review.notFound')}
              </DialogDescription>
            </DialogHeader>
            {isLoading && (
              <div className="flex flex-1 items-center justify-center">
                <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
              </div>
            )}
          </>
        ) : (
          <ReviewBody
            key={chapter.id}
            chapter={chapter}
            chapterNumber={chapterNumber}
            maxWer={maxWer}
            tab={tab}
            onTabChange={setTab}
          />
        )}
      </DialogContent>
    </Dialog>
  );
}

interface ReviewBodyProps {
  chapter: AudiobookChapterDetail;
  chapterNumber: number | null;
  maxWer?: number;
  tab: ReviewTab;
  onTabChange: (tab: ReviewTab) => void;
}

function ReviewBody({ chapter, chapterNumber, maxWer, tab, onTabChange }: ReviewBodyProps) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const setText = useSetAudiobookChapterText();
  const updateChapter = useUpdateAudiobookChapter();
  const startChapter = useStartAudiobookChapter();
  const restitch = useRestitchAudiobookChapter();
  const [draft, setDraft] = useState(chapter.clean_text);
  const [title, setTitle] = useState(chapter.title);

  const locked = isChapterActive(chapter.status);
  const dirty = draft !== chapter.clean_text;
  const completed = chapter.status === 'completed';
  const canStart = chapter.include && !locked && !completed;
  const canRestitch =
    !locked && chapter.chunks_total > 0 && chapter.chunks_done >= chapter.chunks_total;

  // Follow server text (e.g. a settings replan) while the user has no edits,
  // i.e. while the draft still equals the previous server text.
  const serverTextRef = useRef(chapter.clean_text);
  useEffect(() => {
    const previous = serverTextRef.current;
    serverTextRef.current = chapter.clean_text;
    setDraft((current) => (current === previous ? chapter.clean_text : current));
  }, [chapter.clean_text]);

  useEffect(() => setTitle(chapter.title), [chapter.title]);

  const onError = (titleKey: string) => (error: Error) =>
    toast({ title: t(titleKey), description: error.message, variant: 'destructive' });

  const saveTitle = () => {
    const trimmed = title.trim();
    if (!trimmed || trimmed === chapter.title) {
      setTitle(chapter.title);
      return;
    }
    updateChapter.mutate(
      { chapterId: chapter.id, data: { title: trimmed } },
      { onError: onError('audiobook.toast.updateFailed') },
    );
  };

  const saveText = () => {
    setText.mutate(
      { chapterId: chapter.id, cleanText: draft },
      {
        onSuccess: (updated) => {
          setDraft(updated.clean_text);
          toast({
            title: t('audiobook.review.saved'),
            description: t('audiobook.review.savedDescription', {
              count: updated.chunks_total,
            }),
          });
        },
        onError: onError('audiobook.toast.saveTextFailed'),
      },
    );
  };

  const draftWords = useMemo(() => draft.split(/\s+/).filter(Boolean).length, [draft]);

  return (
    <>
      <DialogHeader className="space-y-2 pr-8">
        <DialogTitle className="sr-only">{chapter.title}</DialogTitle>
        <div className="flex items-center gap-2">
          {chapterNumber !== null && (
            <span className="text-sm font-medium tabular-nums text-muted-foreground">
              {String(chapterNumber).padStart(2, '0')}
            </span>
          )}
          <Input
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            onBlur={saveTitle}
            onKeyDown={(e) => {
              if (e.key === 'Enter') e.currentTarget.blur();
            }}
            aria-label={t('audiobook.review.titleLabel')}
            className="h-9 flex-1 border-transparent bg-transparent px-1 text-lg font-semibold shadow-none hover:border-border focus-visible:border-border focus-visible:ring-0 focus-visible:ring-offset-0"
          />
          <StatusBadge status={chapter.status} />
        </div>
        <DialogDescription className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
          <span>{t('audiobook.chapters.words', { count: chapter.words })}</span>
          <span>
            {completed && chapter.duration
              ? t('audiobook.chapters.duration', { duration: formatClock(chapter.duration) })
              : t('audiobook.chapters.estDuration', {
                  duration: formatSpan(chapter.est_seconds),
                })}
          </span>
          <span>
            {t('audiobook.chapters.chunkProgress', {
              done: chapter.chunks_done,
              total: chapter.chunks_total,
            })}
          </span>
          {chapter.error && <span className="text-destructive">{chapter.error}</span>}
        </DialogDescription>
      </DialogHeader>

      <Tabs
        value={tab}
        onValueChange={(v) => onTabChange(v as ReviewTab)}
        className="flex min-h-0 flex-1 flex-col"
      >
        <TabsList className="self-start">
          <TabsTrigger value="clean">{t('audiobook.review.tabs.clean')}</TabsTrigger>
          <TabsTrigger value="changes">
            {t('audiobook.review.tabs.changes')}
            <span className="ml-1.5 text-xs opacity-70">{chapter.changes.length}</span>
          </TabsTrigger>
          <TabsTrigger value="original">{t('audiobook.review.tabs.original')}</TabsTrigger>
          <TabsTrigger value="chunks">
            {t('audiobook.review.tabs.chunks')}
            <span className="ml-1.5 text-xs opacity-70">{chapter.chunks.length}</span>
          </TabsTrigger>
        </TabsList>

        <TabsContent value="clean" className="flex min-h-0 flex-1 flex-col gap-3">
          {chapter.warnings.length > 0 && (
            <div className="max-h-28 overflow-y-auto rounded-md border border-amber-500/30 bg-amber-500/5 p-2 text-xs">
              <div className="mb-1 flex items-center gap-1.5 font-medium text-amber-600 dark:text-amber-400">
                <AlertTriangle className="h-3.5 w-3.5" />
                {t('audiobook.chapters.warnings', { count: chapter.warnings.length })}
              </div>
              <ul className="list-disc space-y-0.5 pl-5 text-muted-foreground">
                {chapter.warnings.map((warning, i) => (
                  // biome-ignore lint/suspicious/noArrayIndexKey: warnings are plain strings that may repeat
                  <li key={i}>{warning}</li>
                ))}
              </ul>
            </div>
          )}
          <Textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            disabled={locked || setText.isPending}
            className="min-h-[200px] flex-1 resize-none text-sm leading-relaxed"
            spellCheck={false}
          />
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-muted-foreground">
              {locked
                ? t('audiobook.review.lockedWhileRunning')
                : dirty
                  ? chapter.chunks_done > 0 || chapter.has_audio
                    ? t('audiobook.review.saveResetsAudio')
                    : t('audiobook.review.unsaved', { count: draftWords })
                  : t('audiobook.review.cleanHint')}
            </span>
            <div className="flex-1" />
            <Button
              variant="outline"
              size="sm"
              disabled={!dirty || setText.isPending}
              onClick={() => setDraft(chapter.clean_text)}
            >
              <Undo2 className="mr-2 h-4 w-4" />
              {t('audiobook.review.reset')}
            </Button>
            <Button size="sm" disabled={!dirty || locked || setText.isPending} onClick={saveText}>
              {setText.isPending ? (
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              ) : (
                <Save className="mr-2 h-4 w-4" />
              )}
              {t('audiobook.review.saveReplan')}
            </Button>
          </div>
        </TabsContent>

        <TabsContent value="changes" className="min-h-0 flex-1 overflow-y-auto">
          <ChangesList changes={chapter.changes} />
        </TabsContent>

        <TabsContent value="original" className="min-h-0 flex-1 overflow-y-auto">
          <div className="whitespace-pre-wrap rounded-md border bg-muted/20 p-4 text-sm leading-relaxed">
            {chapter.raw_text}
          </div>
        </TabsContent>

        <TabsContent value="chunks" className="min-h-0 flex-1 overflow-y-auto pr-1">
          <ChunkList
            chapterId={chapter.id}
            chunks={chapter.chunks}
            locked={locked}
            maxWer={maxWer}
          />
        </TabsContent>
      </Tabs>

      <div className="flex flex-wrap items-center justify-end gap-2 border-t pt-3">
        <Button
          variant="outline"
          size="sm"
          disabled={!canRestitch || restitch.isPending}
          onClick={() =>
            restitch.mutate(chapter.id, { onError: onError('audiobook.toast.restitchFailed') })
          }
        >
          {restitch.isPending ? (
            <Loader2 className="mr-2 h-4 w-4 animate-spin" />
          ) : (
            <RefreshCw className="mr-2 h-4 w-4" />
          )}
          {t('audiobook.chapters.restitch')}
        </Button>
        <Button
          size="sm"
          disabled={!canStart || dirty || startChapter.isPending}
          onClick={() =>
            startChapter.mutate(chapter.id, { onError: onError('audiobook.toast.startFailed') })
          }
        >
          {startChapter.isPending ? (
            <Loader2 className="mr-2 h-4 w-4 animate-spin" />
          ) : (
            <Play className="mr-2 h-4 w-4" />
          )}
          {chapter.chunks_done > 0 ? t('audiobook.chapters.resume') : t('audiobook.chapters.start')}
        </Button>
      </div>
    </>
  );
}

function ChangesList({ changes }: { changes: AudiobookChange[] }) {
  const { t } = useTranslation();
  const [rule, setRule] = useState<string | null>(null);

  const ruleCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const change of changes) counts.set(change.rule, (counts.get(change.rule) ?? 0) + 1);
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }, [changes]);

  const visible = rule ? changes.filter((c) => c.rule === rule) : changes;

  if (changes.length === 0) {
    return (
      <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
        {t('audiobook.review.noChanges')}
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-1.5">
        <button type="button" onClick={() => setRule(null)}>
          <Badge variant={rule === null ? 'default' : 'secondary'} className="text-[11px]">
            {t('audiobook.review.allRules', { count: changes.length })}
          </Badge>
        </button>
        {ruleCounts.map(([name, count]) => (
          <button key={name} type="button" onClick={() => setRule(rule === name ? null : name)}>
            <Badge variant={rule === name ? 'default' : 'secondary'} className="text-[11px]">
              {name} · {count}
            </Badge>
          </button>
        ))}
      </div>
      {changes.length >= CHANGES_CAP && (
        <p className="text-xs text-muted-foreground">
          {t('audiobook.review.changesCapped', { count: CHANGES_CAP })}
        </p>
      )}
      <div className="divide-y rounded-md border">
        {visible.map((change, i) => (
          <div
            // biome-ignore lint/suspicious/noArrayIndexKey: change entries have no stable id
            key={i}
            className="flex items-start gap-3 px-3 py-2 text-sm"
          >
            <span className="w-10 shrink-0 pt-0.5 text-[11px] tabular-nums text-muted-foreground">
              ¶{change.paragraph + 1}
            </span>
            <Badge variant="outline" className="shrink-0 text-[10px]">
              {change.rule}
            </Badge>
            <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
              <span className="break-words rounded bg-destructive/10 px-1 text-destructive line-through">
                {change.before || '∅'}
              </span>
              <ArrowRight className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
              <span className="break-words rounded bg-emerald-500/10 px-1 text-emerald-700 dark:text-emerald-400">
                {change.after || t('audiobook.review.removed')}
              </span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
