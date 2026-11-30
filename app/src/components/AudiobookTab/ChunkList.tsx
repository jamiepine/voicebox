import { useQueryClient } from '@tanstack/react-query';
import { Dices, Loader2, Lock, RotateCcw } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Textarea } from '@/components/ui/textarea';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import type { AudiobookChunk } from '@/lib/api/types';
import {
  AUDIOBOOK_MODEL_TEMPERATURE,
  audiobookKeys,
  bumpAudiobookAudioVersion,
  chunkEffectiveTemperature,
  useAudiobookAudioVersion,
  useRegenerateAudiobookChunk,
} from '@/lib/hooks/useAudiobook';
import { cn } from '@/lib/utils/cn';
import { formatClock } from './format';
import { StatusBadge } from './StatusBadge';
import { WerBadge } from './TuneToolbar';
import { AUDIOBOOK_V2_DEFAULTS, formatTemperature } from './tuning';

interface ChunkListProps {
  chapterId: string;
  chunks: AudiobookChunk[];
  /** Regeneration is blocked while the chapter itself is queued/running. */
  locked: boolean;
  /** WER above this is shown as a failure (project `max_wer`). */
  maxWer?: number;
}

export function ChunkList({
  chapterId,
  chunks,
  locked,
  maxWer = AUDIOBOOK_V2_DEFAULTS.max_wer,
}: ChunkListProps) {
  const { t } = useTranslation();

  if (chunks.length === 0) {
    return (
      <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
        {t('audiobook.review.noChunks')}
      </div>
    );
  }

  return (
    <div className="space-y-2">
      {locked && (
        <p className="text-xs text-amber-600 dark:text-amber-400">
          {t('audiobook.review.chunksLocked')}
        </p>
      )}
      {chunks.map((chunk) => (
        <ChunkRow
          key={chunk.id}
          chapterId={chapterId}
          chunk={chunk}
          locked={locked}
          maxWer={maxWer}
        />
      ))}
    </div>
  );
}

function randomSeed(): number {
  return Math.floor(Math.random() * 2147483647);
}

interface ChunkRowProps {
  chapterId: string;
  chunk: AudiobookChunk;
  locked: boolean;
  maxWer: number;
}

function ChunkRow({ chapterId, chunk, locked, maxWer }: ChunkRowProps) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const regenerate = useRegenerateAudiobookChunk();
  const audioVersion = useAudiobookAudioVersion(chunk.id);
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(chunk.text);
  const [seed, setSeed] = useState('');
  // The regenerate request timed out while the job kept running; the chapter
  // is polled and the outcome is reported once the chunk leaves `pending`.
  const [awaitingResult, setAwaitingResult] = useState(false);
  // Only report once the chunk has been seen `pending`, so a stale cached
  // status from before the request is not mistaken for the outcome.
  const sawPendingRef = useRef(false);

  const number = chunk.chunk_index + 1;
  const trimmed = text.trim();
  const textChanged = !!trimmed && trimmed !== chunk.text;
  const busy = regenerate.isPending || awaitingResult;

  // biome-ignore lint/correctness/useExhaustiveDependencies: only react to the chunk settling
  useEffect(() => {
    if (!awaitingResult) return;
    if (chunk.status === 'pending') {
      sawPendingRef.current = true;
      return;
    }
    if (!sawPendingRef.current) return;
    sawPendingRef.current = false;
    setAwaitingResult(false);
    // A completed chapter was restitched after the regeneration.
    queryClient.invalidateQueries({ queryKey: audiobookKeys.projectPrefix() });
    if (chunk.status === 'done') {
      bumpAudiobookAudioVersion(chunk.id);
      bumpAudiobookAudioVersion(chapterId);
      toast({ title: t('audiobook.review.regenerated', { number }) });
    } else {
      toast({
        title: t('audiobook.toast.regenerateFailed'),
        description: chunk.error ?? undefined,
        variant: 'destructive',
      });
    }
  }, [awaitingResult, chunk.status]);

  const openEditor = () => {
    setText(chunk.text);
    setSeed('');
    setEditing(true);
  };

  const handleRegenerate = () => {
    let parsedSeed = seed.trim() === '' ? undefined : Number.parseInt(seed, 10);
    if (parsedSeed !== undefined && (!Number.isFinite(parsedSeed) || parsedSeed < 0)) {
      toast({ title: t('audiobook.review.invalidSeed'), variant: 'destructive' });
      return;
    }
    // Same text with the same seed would reproduce the same take, so a plain
    // "regenerate" draws a fresh seed. Edited text keeps the seed unless set.
    if (parsedSeed === undefined && !textChanged) parsedSeed = randomSeed();
    regenerate.mutate(
      {
        chunkId: chunk.id,
        chapterId,
        data: {
          text: textChanged ? trimmed : undefined,
          seed: parsedSeed,
        },
      },
      {
        onSuccess: (updated) => {
          if (updated.status === 'done') {
            setEditing(false);
            toast({ title: t('audiobook.review.regenerated', { number }) });
          } else if (updated.status === 'pending') {
            setEditing(false);
            sawPendingRef.current = false;
            setAwaitingResult(true);
            toast({
              title: t('audiobook.review.stillRegenerating', { number }),
              description: t('audiobook.review.stillRegeneratingDescription'),
            });
          } else {
            // Every attempt was rejected: keep the editor open to try another seed/text.
            toast({
              title: t('audiobook.toast.regenerateFailed'),
              description: updated.error ?? undefined,
              variant: 'destructive',
            });
          }
        },
        onError: (error) =>
          toast({
            title: t('audiobook.toast.regenerateFailed'),
            description: error.message,
            variant: 'destructive',
          }),
      },
    );
  };

  return (
    <div
      className={cn(
        'rounded-lg border p-3',
        chunk.status === 'failed' && 'border-destructive/40',
        busy && 'opacity-80',
      )}
    >
      <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        <span className="font-medium tabular-nums text-foreground">
          #{String(chunk.chunk_index + 1).padStart(3, '0')}
        </span>
        {chunk.kind === 'heading' && (
          <Badge variant="outline" className="h-5 px-1.5 text-[10px]">
            {t('audiobook.review.heading')}
          </Badge>
        )}
        <StatusBadge status={chunk.status} />
        {chunk.duration ? (
          <span className="tabular-nums">{formatClock(chunk.duration)}</span>
        ) : null}
        <span>{t('audiobook.review.pauseAfter', { ms: chunk.pause_after_ms })}</span>
        {chunk.seed !== null && <span>{t('audiobook.review.seed', { seed: chunk.seed })}</span>}
        {chunk.attempts > 1 && (
          <span>{t('audiobook.review.attempts', { count: chunk.attempts })}</span>
        )}
        <span
          className="flex items-center gap-1 tabular-nums"
          title={chunk.temperature_note ?? undefined}
        >
          {t('audiobook.review.temperature', {
            value: formatTemperature(chunkEffectiveTemperature(chunk)),
          })}
          {chunk.temperature_locked && (
            <Lock className="h-3 w-3" aria-label={t('audiobook.tune.edited')} />
          )}
        </span>
        <WerBadge wer={chunk.wer} maxWer={maxWer} transcript={chunk.transcript} />
        {(chunk.stutter_count ?? 0) > 0 && (
          <span
            title={
              chunk.stutter_cuts_count === null
                ? t('audiobook.tune.stutterPausesUnanalysedHint')
                : undefined
            }
          >
            {chunk.stutter_cuts_count === null
              ? t('audiobook.tune.stutterPausesUnanalysed', { total: chunk.stutter_count })
              : t('audiobook.tune.stutterPauses', {
                  cuts: chunk.stutter_cuts_count,
                  total: chunk.stutter_count,
                })}
          </span>
        )}
        {chunk.is_dirty && (
          <Badge
            variant="outline"
            className="h-5 border-amber-500/40 px-1.5 text-[10px] text-amber-700 dark:text-amber-400"
            title={t('audiobook.tune.dirtyHint', {
              used: formatTemperature(chunk.temperature_used ?? AUDIOBOOK_MODEL_TEMPERATURE),
            })}
          >
            {t('audiobook.tune.dirty')}
          </Badge>
        )}
        <div className="flex-1" />
        {!editing && (
          <Button
            variant="ghost"
            size="sm"
            className="h-7 text-xs"
            disabled={locked || busy}
            onClick={openEditor}
          >
            {awaitingResult ? (
              <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
            ) : (
              <RotateCcw className="mr-1.5 h-3.5 w-3.5" />
            )}
            {awaitingResult ? t('audiobook.review.regenerating') : t('audiobook.review.regenerate')}
          </Button>
        )}
      </div>

      {editing ? (
        <div className="mt-2 space-y-2">
          <Textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={Math.min(8, Math.max(3, Math.ceil(text.length / 90)))}
            className="text-sm"
            disabled={regenerate.isPending}
          />
          <div className="flex flex-wrap items-center gap-2">
            <Input
              value={seed}
              onChange={(e) => setSeed(e.target.value.replace(/[^0-9]/g, ''))}
              placeholder={
                textChanged
                  ? t('audiobook.review.seedPlaceholder')
                  : t('audiobook.review.seedPlaceholderRandom')
              }
              inputMode="numeric"
              className="h-8 w-44 text-sm"
              disabled={regenerate.isPending}
            />
            <Button
              variant="ghost"
              size="sm"
              className="h-8"
              onClick={() => setSeed(String(randomSeed()))}
              disabled={regenerate.isPending}
              title={t('audiobook.review.randomSeed')}
            >
              <Dices className="mr-1.5 h-3.5 w-3.5" />
              {t('audiobook.review.randomSeed')}
            </Button>
            <div className="flex-1" />
            <Button
              variant="outline"
              size="sm"
              className="h-8"
              onClick={() => setEditing(false)}
              disabled={regenerate.isPending}
            >
              {t('common.cancel')}
            </Button>
            <Button
              size="sm"
              className="h-8"
              onClick={handleRegenerate}
              disabled={locked || regenerate.isPending || !text.trim()}
            >
              {regenerate.isPending && <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />}
              {regenerate.isPending
                ? t('audiobook.review.regenerating')
                : t('audiobook.review.regenerate')}
            </Button>
          </div>
        </div>
      ) : (
        <p className="mt-2 whitespace-pre-wrap text-sm leading-relaxed">{chunk.text}</p>
      )}

      {chunk.error && <p className="mt-2 text-xs text-destructive">{chunk.error}</p>}

      {chunk.has_audio && (
        // biome-ignore lint/a11y/useMediaCaption: generated speech has no caption track
        <audio
          controls
          preload="none"
          className="mt-2 h-8 w-full max-w-md"
          src={apiClient.getAudiobookChunkAudioUrl(
            chunk.id,
            `${chunk.attempts}-${chunk.duration ?? 0}-${audioVersion}`,
          )}
        />
      )}
    </div>
  );
}
