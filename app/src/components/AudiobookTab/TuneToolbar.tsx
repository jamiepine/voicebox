import {
  Loader2,
  Lock,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Undo2,
  Wand2,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { useToast } from '@/components/ui/use-toast';
import type { AudiobookChapterSummary, AudiobookChunk, AudiobookSettings } from '@/lib/api/types';
import {
  AUDIOBOOK_MODEL_TEMPERATURE,
  useRegenerateAudiobookChunk,
  useRegenerateDirtyAudiobookChunks,
  useResetAudiobookTemperatures,
  useRestitchAudiobookChapter,
} from '@/lib/hooks/useAudiobook';
import { cn } from '@/lib/utils/cn';
import { StatusBadge } from './StatusBadge';
import {
  formatTemperature,
  formatWer,
  TEMPERATURE_INPUT_MAX,
  TEMPERATURE_INPUT_MIN,
  WER_TONE_CLASSES,
  werTone,
} from './tuning';

function randomSeed(): number {
  return Math.floor(Math.random() * 2147483647);
}

interface TuneToolbarProps {
  chapter: AudiobookChapterSummary;
  chunks: AudiobookChunk[];
  selectedIndex: number | null;
  values: number[];
  settings: AudiobookSettings;
  /** The chapter is queued/running: regeneration and restitch are blocked. */
  active: boolean;
  isSaving: boolean;
  playingChunkId: string | null;
  onTogglePlayChunk: (chunk: AudiobookChunk) => void;
  onSetTemperature: (index: number, value: number | null) => void;
  /** Sends pending temperature edits now (before regenerating). */
  flush: () => Promise<void>;
}

export function TuneToolbar({
  chapter,
  chunks,
  selectedIndex,
  values,
  settings,
  active,
  isSaving,
  playingChunkId,
  onTogglePlayChunk,
  onSetTemperature,
  flush,
}: TuneToolbarProps) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const regenerateChunk = useRegenerateAudiobookChunk();
  const regenerateDirty = useRegenerateDirtyAudiobookChunks();
  const resetAll = useResetAudiobookTemperatures();
  const restitch = useRestitchAudiobookChapter();

  const chunk = selectedIndex !== null ? chunks[selectedIndex] : undefined;
  const value = selectedIndex !== null ? values[selectedIndex] : undefined;
  const dirtyCount = chunks.filter((c) => c.is_dirty).length;
  const lockedIds = chunks.filter((c) => c.temperature_locked).map((c) => c.id);
  const generated = chunks.some((c) => c.has_audio);
  const canRestitch =
    !active && chapter.chunks_total > 0 && chapter.chunks_done >= chapter.chunks_total;

  const onError = (titleKey: string) => (error: Error) =>
    toast({ title: t(titleKey), description: error.message, variant: 'destructive' });

  const handleRegenerateChunk = async (target: AudiobookChunk) => {
    await flush();
    const number = target.chunk_index + 1;
    regenerateChunk.mutate(
      {
        chunkId: target.id,
        chapterId: chapter.id,
        // A changed temperature keeps the current seed so only the temperature
        // differs; otherwise draw a new seed. (An omitted seed makes the server
        // draw a random one, so the effective seed is sent explicitly.)
        data: {
          seed: target.is_dirty && target.seed !== null ? target.seed : randomSeed(),
        },
      },
      {
        onSuccess: (updated) => {
          if (updated.status === 'done') {
            toast({ title: t('audiobook.review.regenerated', { number }) });
          } else if (updated.status === 'pending') {
            toast({
              title: t('audiobook.review.stillRegenerating', { number }),
              description: t('audiobook.review.stillRegeneratingDescription'),
            });
          } else {
            toast({
              title: t('audiobook.toast.regenerateFailed'),
              description: updated.error ?? undefined,
              variant: 'destructive',
            });
          }
        },
        onError: onError('audiobook.toast.regenerateFailed'),
      },
    );
  };

  const handleRegenerateDirty = async () => {
    await flush();
    regenerateDirty.mutate(chapter.id, {
      onSuccess: () =>
        toast({
          title: t('audiobook.tune.regenerateQueued', { count: dirtyCount }),
          description: t('audiobook.tune.regenerateQueuedDescription'),
        }),
      onError: onError('audiobook.toast.regenerateFailed'),
    });
  };

  const handleResetAll = async () => {
    await flush();
    resetAll.mutate(
      { chapterId: chapter.id, lockedChunkIds: lockedIds },
      { onError: onError('audiobook.toast.temperatureFailed') },
    );
  };

  return (
    <div className="space-y-2 rounded-md border bg-muted/20 p-2.5">
      {chunk && value !== undefined ? (
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 text-xs">
            <span className="font-medium tabular-nums">
              #{String(chunk.chunk_index + 1).padStart(3, '0')}
            </span>
            {chunk.kind === 'heading' && (
              <Badge variant="outline" className="h-5 px-1.5 text-[10px]">
                {t('audiobook.review.heading')}
              </Badge>
            )}
            <StatusBadge status={chunk.status} />
            <TemperatureInput
              value={value}
              onCommit={(next) => onSetTemperature(chunk.chunk_index, next)}
              label={t('audiobook.tune.temperatureFor', { number: chunk.chunk_index + 1 })}
            />
            {chunk.temperature_locked ? (
              <>
                <span
                  className="flex items-center gap-1 text-muted-foreground"
                  title={t('audiobook.tune.lockedHint')}
                >
                  <Lock className="h-3 w-3" />
                  {t('audiobook.tune.edited')}
                </span>
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-6 px-1.5 text-xs"
                  onClick={() => onSetTemperature(chunk.chunk_index, null)}
                >
                  <Undo2 className="mr-1 h-3 w-3" />
                  {t('audiobook.tune.resetToAuto', {
                    value: formatTemperature(chunk.auto_temperature),
                  })}
                </Button>
              </>
            ) : (
              <span className="text-muted-foreground">
                {chunk.auto_temperature !== null && chunk.auto_temperature !== undefined
                  ? t('audiobook.tune.auto')
                  : t('audiobook.tune.default')}
              </span>
            )}
            {chunk.is_dirty && (
              <Badge
                variant="outline"
                className="h-5 border-amber-500/40 px-1.5 text-[10px] text-amber-700 dark:text-amber-400"
                title={t('audiobook.tune.dirtyHint', {
                  used: formatTemperature(
                    chunk.temperature_used ?? settings.temperature ?? AUDIOBOOK_MODEL_TEMPERATURE,
                  ),
                })}
              >
                {t('audiobook.tune.dirty')}
              </Badge>
            )}
            <WerBadge wer={chunk.wer} maxWer={settings.max_wer} transcript={chunk.transcript} />
            {(chunk.stutter_count ?? 0) > 0 && (
              <span
                className="text-muted-foreground"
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
            <div className="flex-1" />
            {chunk.has_audio && (
              <Button
                variant="ghost"
                size="sm"
                className="h-7 text-xs"
                onClick={() => onTogglePlayChunk(chunk)}
              >
                {playingChunkId === chunk.id ? (
                  <Pause className="mr-1.5 h-3.5 w-3.5" />
                ) : (
                  <Play className="mr-1.5 h-3.5 w-3.5" />
                )}
                {t('audiobook.tune.playChunk')}
              </Button>
            )}
            {(chunk.status === 'done' || chunk.status === 'failed') && (
              <Button
                variant="ghost"
                size="sm"
                className="h-7 text-xs"
                disabled={active || regenerateChunk.isPending}
                onClick={() => handleRegenerateChunk(chunk)}
              >
                {regenerateChunk.isPending ? (
                  <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
                ) : (
                  <RotateCcw className="mr-1.5 h-3.5 w-3.5" />
                )}
                {regenerateChunk.isPending
                  ? t('audiobook.review.regenerating')
                  : t('audiobook.tune.regenerateChunk')}
              </Button>
            )}
          </div>
          {chunk.temperature_note && (
            <p className="text-[11px] text-muted-foreground">
              <Sparkles className="mr-1 inline h-3 w-3" />
              {t('audiobook.tune.note', {
                value: formatTemperature(chunk.auto_temperature),
                note: chunk.temperature_note,
              })}
            </p>
          )}
          <p className="line-clamp-2 text-xs leading-relaxed text-foreground/80" title={chunk.text}>
            {chunk.text}
          </p>
        </div>
      ) : (
        <p className="text-xs text-muted-foreground">{t('audiobook.tune.selectHint')}</p>
      )}

      <div className="flex flex-wrap items-center gap-2 border-t pt-2">
        <span className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
          {isSaving && <Loader2 className="h-3 w-3 animate-spin" />}
          {isSaving
            ? t('audiobook.tune.saving')
            : !settings.auto_temperature
              ? t('audiobook.tune.autoOff')
              : generated
                ? t('audiobook.tune.hintGenerated')
                : t('audiobook.tune.hintPresets')}
        </span>
        <div className="flex-1" />
        <Button
          variant="ghost"
          size="sm"
          className="h-7 text-xs"
          disabled={resetAll.isPending || (lockedIds.length === 0 && !settings.auto_temperature)}
          onClick={handleResetAll}
          title={t('audiobook.tune.resetAllHint')}
        >
          {resetAll.isPending ? (
            <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
          ) : (
            <Wand2 className="mr-1.5 h-3.5 w-3.5" />
          )}
          {t('audiobook.tune.resetAll')}
        </Button>
        {generated && (
          <>
            <Button
              variant={dirtyCount > 0 ? 'default' : 'outline'}
              size="sm"
              className="h-7 text-xs"
              disabled={active || dirtyCount === 0 || regenerateDirty.isPending}
              onClick={handleRegenerateDirty}
            >
              {regenerateDirty.isPending ? (
                <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
              ) : (
                <RotateCcw className="mr-1.5 h-3.5 w-3.5" />
              )}
              {t('audiobook.tune.regenerateChanged', { count: dirtyCount })}
            </Button>
            <Button
              variant="outline"
              size="sm"
              className="h-7 text-xs"
              disabled={!canRestitch || restitch.isPending}
              onClick={() =>
                restitch.mutate(chapter.id, { onError: onError('audiobook.toast.restitchFailed') })
              }
              title={t('audiobook.tune.restitchHint')}
            >
              {restitch.isPending ? (
                <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
              ) : (
                <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
              )}
              {t('audiobook.tune.restitch')}
            </Button>
          </>
        )}
      </div>
    </div>
  );
}

interface TemperatureInputProps {
  value: number;
  label: string;
  onCommit: (value: number) => void;
}

/** Numeric temperature, committed on blur / Enter (half-typed values are never sent). */
function TemperatureInput({ value, label, onCommit }: TemperatureInputProps) {
  const [text, setText] = useState(formatTemperature(value));
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    if (!focused) setText(formatTemperature(value));
  }, [value, focused]);

  const commit = () => {
    const parsed = Number(text.trim());
    if (text.trim() === '' || !Number.isFinite(parsed)) {
      setText(formatTemperature(value));
      return;
    }
    const clamped =
      Math.round(Math.min(TEMPERATURE_INPUT_MAX, Math.max(TEMPERATURE_INPUT_MIN, parsed)) * 100) /
      100;
    setText(formatTemperature(clamped));
    if (Math.abs(clamped - value) >= 0.005) onCommit(clamped);
  };

  return (
    <Input
      type="number"
      inputMode="decimal"
      aria-label={label}
      value={text}
      min={TEMPERATURE_INPUT_MIN}
      max={TEMPERATURE_INPUT_MAX}
      step={0.01}
      onFocus={() => setFocused(true)}
      onChange={(e) => setText(e.target.value)}
      onBlur={() => {
        setFocused(false);
        commit();
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter') e.currentTarget.blur();
      }}
      className="h-7 w-20 px-2 text-xs tabular-nums"
    />
  );
}

interface WerBadgeProps {
  wer: number | null | undefined;
  maxWer: number;
  transcript?: string | null;
  className?: string;
}

export function WerBadge({ wer, maxWer, transcript, className }: WerBadgeProps) {
  const { t } = useTranslation();
  if (wer === null || wer === undefined) return null;
  return (
    <Badge
      variant="outline"
      className={cn(
        'h-5 px-1.5 text-[10px] tabular-nums',
        WER_TONE_CLASSES[werTone(wer, maxWer)],
        className,
      )}
      title={transcript ? t('audiobook.tune.transcript', { text: transcript }) : undefined}
    >
      {t('audiobook.tune.wer', { value: formatWer(wer) })}
    </Badge>
  );
}
