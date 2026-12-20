import { Loader2, Pause, Play, SkipBack, SkipForward } from 'lucide-react';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import type { AudiobookChapterSummary, AudiobookChunk, AudiobookSettings } from '@/lib/api/types';
import {
  chunkEffectiveTemperature,
  isChapterActive,
  useAudiobookAudioVersion,
  useAudiobookChapter,
  useAudiobookTemperatureEditor,
} from '@/lib/hooks/useAudiobook';
import { formatClock } from './format';
import { type TemperatureEdit, TemperatureEqualizer } from './TemperatureEqualizer';
import { type ScrubPhase, Timeline } from './Timeline';
import { TuneToolbar, WerBadge } from './TuneToolbar';
import {
  computeSegments,
  EQ_MAX,
  EQ_MIN,
  formatTemperature,
  indexAtTime,
  indexAtX,
  layoutSegments,
  timeToX,
  xToTime,
} from './tuning';

const TIMELINE_HEIGHT = 28;
const EQ_HEIGHT = 72;
const GUTTER_WIDTH = 30;
const TOOLTIP_WIDTH = 280;

const NO_CHUNKS: AudiobookChunk[] = [];

interface HoverState {
  index: number;
  anchor: 'timeline' | 'eq';
}

interface ChapterPlayerProps {
  chapter: AudiobookChapterSummary;
  /** Project settings with v2 defaults applied. */
  settings: AudiobookSettings;
  /** Show the temperature equalizer and toolbar ("Tune" panel). */
  tuneOpen: boolean;
  /** Start playback once mounted (the row's placeholder play button was pressed). */
  autoPlay?: boolean;
}

/**
 * Chapter transport + chunk timeline, with the temperature equalizer aligned
 * underneath when tuning. Works before generation too (est. widths, no audio).
 */
export function ChapterPlayer({ chapter, settings, tuneOpen, autoPlay }: ChapterPlayerProps) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const { data: detail, isLoading } = useAudiobookChapter(chapter.id);
  const audioVersion = useAudiobookAudioVersion(chapter.id);
  const editor = useAudiobookTemperatureEditor(chapter.id, {
    settings,
    onError: (error) =>
      toast({
        title: t('audiobook.toast.temperatureFailed'),
        description: error.message,
        variant: 'destructive',
      }),
  });

  const chunks = detail?.chunks ?? NO_CHUNKS;
  const hasAudio = chapter.status === 'completed' && chapter.has_audio;
  const active = isChapterActive(chapter.status) || isChapterActive(detail?.status);
  const duration = chapter.duration ?? detail?.duration ?? null;
  const base = settings.temperature_base;

  const segments = useMemo(
    () => computeSegments(chunks, hasAudio ? duration : null),
    [chunks, hasAudio, duration],
  );

  // ── Layout ────────────────────────────────────────────────────────
  const scrollRef = useRef<HTMLDivElement>(null);
  const [available, setAvailable] = useState(0);
  useLayoutEffect(() => {
    const element = scrollRef.current;
    if (!element) return;
    setAvailable(element.clientWidth);
    const observer = new ResizeObserver((entries) => {
      const width = entries[0]?.contentRect.width;
      if (width !== undefined) setAvailable(Math.floor(width));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const layout = useMemo(
    () => layoutSegments(segments.spans, Math.max(0, available)),
    [segments.spans, available],
  );

  const projectTemperature = settings.temperature;
  const values = useMemo(
    () =>
      chunks.map((chunk) => chunkEffectiveTemperature(chunk, { temperature: projectTemperature })),
    [chunks, projectTemperature],
  );

  const [selected, setSelected] = useState<number | null>(null);
  const [hover, setHover] = useState<HoverState | null>(null);
  const selectedIndex = selected !== null && selected < chunks.length ? selected : null;

  // ── Chapter audio ─────────────────────────────────────────────────
  const audioRef = useRef<HTMLAudioElement>(null);
  const playheadRef = useRef<HTMLDivElement>(null);
  const playedRef = useRef<HTMLDivElement>(null);
  const timeRef = useRef(0);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const audioUrl = hasAudio
    ? apiClient.getAudiobookChapterAudioUrl(
        chapter.id,
        'wav',
        `${chapter.duration ?? 0}-${audioVersion}`,
      )
    : null;

  const paintPlayhead = useCallback(
    (time: number) => {
      const x = timeToX(segments, layout, time);
      if (playheadRef.current) playheadRef.current.style.transform = `translateX(${x}px)`;
      if (playedRef.current) playedRef.current.style.width = `${x}px`;
    },
    [segments, layout],
  );

  useLayoutEffect(() => paintPlayhead(timeRef.current), [paintPlayhead]);

  // Smooth playhead: write straight to the DOM every frame, no re-render.
  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    const tick = () => {
      const audio = audioRef.current;
      if (audio) {
        timeRef.current = audio.currentTime;
        paintPlayhead(audio.currentTime);
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, paintPlayhead]);

  const seek = useCallback(
    (time: number) => {
      const total = duration ?? segments.total;
      const next = Math.min(Math.max(0, time), total > 0 ? total : 0);
      timeRef.current = next;
      setCurrentTime(next);
      paintPlayhead(next);
      const audio = audioRef.current;
      // Before metadata loads this sets the default start position.
      if (audio) audio.currentTime = next;
    },
    [duration, segments.total, paintPlayhead],
  );

  // ── Chunk preview audio ───────────────────────────────────────────
  const chunkAudioRef = useRef<HTMLAudioElement>(null);
  const chunkIdRef = useRef<string | null>(null);
  const [playingChunkId, setPlayingChunkId] = useState<string | null>(null);

  const stopChunk = useCallback(() => {
    chunkAudioRef.current?.pause();
  }, []);

  const togglePlay = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) {
      stopChunk();
      audio.play().catch((error: unknown) =>
        toast({
          title: t('audiobook.player.playFailed'),
          description: error instanceof Error ? error.message : String(error),
          variant: 'destructive',
        }),
      );
    } else {
      audio.pause();
    }
  };

  const autoPlayedRef = useRef(false);
  // biome-ignore lint/correctness/useExhaustiveDependencies: only once, on mount
  useEffect(() => {
    if (!autoPlay || autoPlayedRef.current || !audioRef.current) return;
    autoPlayedRef.current = true;
    togglePlay();
  }, []);

  const toggleChunk = (chunk: AudiobookChunk) => {
    const audio = chunkAudioRef.current;
    if (!audio) return;
    if (playingChunkId === chunk.id) {
      audio.pause();
      return;
    }
    audioRef.current?.pause();
    chunkIdRef.current = chunk.id;
    audio.src = apiClient.getAudiobookChunkAudioUrl(
      chunk.id,
      `${chunk.attempts}-${chunk.duration ?? 0}-${chunk.temperature_used ?? ''}`,
    );
    audio.play().catch((error: unknown) => {
      if (error instanceof DOMException && error.name === 'AbortError') return;
      toast({
        title: t('audiobook.player.playFailed'),
        description: error instanceof Error ? error.message : String(error),
        variant: 'destructive',
      });
    });
  };

  // ── Selection / scrubbing ─────────────────────────────────────────
  const selectAndSeek = (index: number) => {
    if (index < 0 || index >= chunks.length) return;
    setSelected(index);
    if (hasAudio) seek(segments.starts[index]);
  };

  const handleScrub = (x: number, phase: ScrubPhase) => {
    const index = indexAtX(layout, x);
    if (index < 0) return;
    if (phase === 'start') {
      // A press snaps to the chunk start; dragging scrubs precisely.
      selectAndSeek(index);
      return;
    }
    if (phase === 'move') {
      if (index !== selectedIndex) setSelected(index);
      if (hasAudio) seek(xToTime(segments, layout, x));
    }
  };

  const playingIndex = hasAudio ? indexAtTime(segments, currentTime) : -1;
  const focusIndex = selectedIndex ?? (playingIndex >= 0 ? playingIndex : 0);

  const handleTimelineKey = (event: React.KeyboardEvent<HTMLDivElement>) => {
    switch (event.key) {
      case 'ArrowLeft':
        event.preventDefault();
        selectAndSeek(Math.max(0, focusIndex - 1));
        break;
      case 'ArrowRight':
        event.preventDefault();
        selectAndSeek(Math.min(chunks.length - 1, focusIndex + 1));
        break;
      case 'Home':
        event.preventDefault();
        selectAndSeek(0);
        break;
      case 'End':
        event.preventDefault();
        selectAndSeek(chunks.length - 1);
        break;
      case ' ':
      case 'Enter':
        if (!hasAudio) return;
        event.preventDefault();
        togglePlay();
        break;
    }
  };

  const skip = (delta: -1 | 1) => {
    if (chunks.length === 0) return;
    const current = indexAtTime(segments, timeRef.current);
    // "Back" restarts the current chunk unless we are right at its start.
    const fromStart = timeRef.current - (segments.starts[current] ?? 0) < 1.5;
    const target = delta < 0 ? (fromStart ? current - 1 : current) : current + 1;
    selectAndSeek(Math.min(chunks.length - 1, Math.max(0, target)));
  };

  // ── Temperature edits ─────────────────────────────────────────────
  const { queue: queueTemperatures, flush: flushTemperatures, isSaving } = editor;
  const commitEdits = useCallback(
    (edits: TemperatureEdit[]) => {
      queueTemperatures(
        edits
          .filter((edit) => chunks[edit.index])
          .map((edit) => ({ chunk_id: chunks[edit.index].id, temperature: edit.value })),
      );
    },
    [queueTemperatures, chunks],
  );

  const setTemperature = (index: number, value: number | null) => commitEdits([{ index, value }]);

  const showTimelineHover = useCallback(
    (index: number | null) => setHover(index === null ? null : { index, anchor: 'timeline' }),
    [],
  );
  const showEqHover = useCallback(
    (index: number | null) => setHover(index === null ? null : { index, anchor: 'eq' }),
    [],
  );

  const totalSeconds = duration ?? segments.total;
  const gutter = tuneOpen ? GUTTER_WIDTH : 0;
  const hoverChunk = hover ? chunks[hover.index] : undefined;

  return (
    <div className="space-y-2">
      {hasAudio && audioUrl && (
        <div className="flex items-center gap-1">
          {/* biome-ignore lint/a11y/useMediaCaption: generated speech has no caption track */}
          <audio
            ref={audioRef}
            src={audioUrl}
            preload="none"
            className="hidden"
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onEnded={() => setPlaying(false)}
            onEmptied={(event) => {
              setPlaying(false);
              // A new URL (restitch / regenerated chunk) reloads the media from 0;
              // keep the position the clock and playhead show. Before metadata
              // loads this sets the default start position.
              if (timeRef.current > 0) event.currentTarget.currentTime = timeRef.current;
            }}
            onTimeUpdate={(event) => {
              const time = event.currentTarget.currentTime;
              timeRef.current = time;
              setCurrentTime(time);
              if (event.currentTarget.paused) paintPlayhead(time);
            }}
            onSeeked={(event) => paintPlayhead(event.currentTarget.currentTime)}
          />
          <Button
            variant="ghost"
            size="icon"
            className="h-7 w-7"
            onClick={() => skip(-1)}
            title={t('audiobook.player.previous')}
            aria-label={t('audiobook.player.previous')}
          >
            <SkipBack className="h-3.5 w-3.5" />
          </Button>
          <Button
            variant="secondary"
            size="icon"
            className="h-8 w-8 rounded-full"
            onClick={togglePlay}
            title={playing ? t('audiobook.player.pause') : t('audiobook.player.play')}
            aria-label={playing ? t('audiobook.player.pause') : t('audiobook.player.play')}
          >
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="h-7 w-7"
            onClick={() => skip(1)}
            title={t('audiobook.player.next')}
            aria-label={t('audiobook.player.next')}
          >
            <SkipForward className="h-3.5 w-3.5" />
          </Button>
          <span className="ml-2 text-xs tabular-nums text-muted-foreground">
            {formatClock(currentTime)} / {formatClock(totalSeconds)}
          </span>
          {playing && playingIndex >= 0 && (
            <span className="ml-2 truncate text-[11px] text-muted-foreground">
              {t('audiobook.player.chunkOf', { number: playingIndex + 1, total: chunks.length })}
            </span>
          )}
        </div>
      )}

      <div className="relative">
        <div className="flex">
          {tuneOpen && (
            <div
              className="relative shrink-0 select-none text-[9px] tabular-nums text-muted-foreground"
              style={{ width: GUTTER_WIDTH }}
              aria-hidden
            >
              <div
                className="absolute right-1.5 left-0"
                style={{ top: TIMELINE_HEIGHT, height: EQ_HEIGHT }}
              >
                <span className="absolute right-0 top-0">{EQ_MAX.toFixed(1)}</span>
                {base >= EQ_MIN && base <= EQ_MAX && (
                  <span
                    className="absolute right-0 -translate-y-1/2"
                    style={{ top: ((EQ_MAX - base) / (EQ_MAX - EQ_MIN)) * EQ_HEIGHT }}
                  >
                    {base.toFixed(2)}
                  </span>
                )}
                <span className="absolute right-0 bottom-0">{EQ_MIN.toFixed(1)}</span>
              </div>
            </div>
          )}
          <div
            ref={scrollRef}
            className="min-w-0 flex-1 overflow-x-auto overflow-y-hidden"
            onScroll={() => setHover(null)}
          >
            {detail && chunks.length > 0 && available > 0 ? (
              <div className="relative" style={{ width: layout.width }}>
                <Timeline
                  chunks={chunks}
                  layout={layout}
                  selectedIndex={selectedIndex}
                  height={TIMELINE_HEIGHT}
                  label={t('audiobook.player.timelineLabel', { title: chapter.title })}
                  valueNow={hasAudio ? currentTime : (segments.starts[focusIndex] ?? 0)}
                  valueMax={totalSeconds}
                  valueText={
                    hasAudio
                      ? t('audiobook.player.position', {
                          time: formatClock(currentTime),
                          number: Math.max(0, playingIndex) + 1,
                        })
                      : t('audiobook.player.chunkOf', {
                          number: focusIndex + 1,
                          total: chunks.length,
                        })
                  }
                  onScrub={handleScrub}
                  onHover={showTimelineHover}
                  onKeyDown={handleTimelineKey}
                />
                {hasAudio && (
                  <>
                    <div
                      ref={playedRef}
                      className="pointer-events-none absolute left-0 top-1 rounded-l-[2px] bg-accent/30"
                      style={{ height: TIMELINE_HEIGHT - 8, width: 0 }}
                    />
                    <div
                      ref={playheadRef}
                      className="pointer-events-none absolute top-0 bottom-0 left-0 z-10 -ml-px w-0.5 rounded-full bg-accent"
                    />
                  </>
                )}
                {tuneOpen && (
                  <TemperatureEqualizer
                    chunks={chunks}
                    layout={layout}
                    values={values}
                    base={base}
                    height={EQ_HEIGHT}
                    selectedIndex={selectedIndex}
                    onSelect={setSelected}
                    onHover={showEqHover}
                    onCommit={commitEdits}
                  />
                )}
              </div>
            ) : (
              <div
                className="flex items-center rounded bg-muted/40"
                style={{ height: TIMELINE_HEIGHT }}
              >
                {isLoading && (
                  <Loader2 className="ml-2 h-3.5 w-3.5 animate-spin text-muted-foreground" />
                )}
              </div>
            )}
          </div>
        </div>

        {hover && hoverChunk && (
          <ChunkTooltip
            chunk={hoverChunk}
            start={segments.starts[hover.index]}
            exact={segments.exact}
            value={values[hover.index]}
            maxWer={settings.max_wer}
            left={Math.min(
              Math.max(
                0,
                gutter +
                  layout.xs[hover.index] +
                  layout.widths[hover.index] / 2 -
                  (scrollRef.current?.scrollLeft ?? 0) -
                  TOOLTIP_WIDTH / 2,
              ),
              Math.max(0, gutter + available - TOOLTIP_WIDTH),
            )}
            top={
              hover.anchor === 'timeline' ? TIMELINE_HEIGHT + 6 : TIMELINE_HEIGHT + EQ_HEIGHT + 6
            }
          />
        )}
      </div>

      {tuneOpen && detail && (
        <TuneToolbar
          chapter={chapter}
          chunks={chunks}
          selectedIndex={selectedIndex}
          values={values}
          settings={settings}
          active={active}
          isSaving={isSaving}
          playingChunkId={playingChunkId}
          onTogglePlayChunk={toggleChunk}
          onSetTemperature={setTemperature}
          flush={flushTemperatures}
        />
      )}

      {/* biome-ignore lint/a11y/useMediaCaption: generated speech has no caption track */}
      <audio
        ref={chunkAudioRef}
        preload="none"
        className="hidden"
        onPlay={() => setPlayingChunkId(chunkIdRef.current)}
        onEnded={() => setPlayingChunkId(null)}
        onPause={() => setPlayingChunkId(null)}
      />
    </div>
  );
}

interface ChunkTooltipProps {
  chunk: AudiobookChunk;
  start: number;
  exact: boolean;
  value: number;
  maxWer: number;
  left: number;
  top: number;
}

function ChunkTooltip({ chunk, start, exact, value, maxWer, left, top }: ChunkTooltipProps) {
  const { t } = useTranslation();
  return (
    <div
      className="pointer-events-none absolute z-20 space-y-1 rounded-md border bg-popover p-2 text-xs text-popover-foreground shadow-md"
      style={{ left, top, width: TOOLTIP_WIDTH }}
    >
      <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
        <span className="font-medium tabular-nums text-foreground">
          #{String(chunk.chunk_index + 1).padStart(3, '0')}
        </span>
        <span className="tabular-nums">
          {exact ? formatClock(start) : `~${formatClock(start)}`}
        </span>
        {chunk.kind === 'heading' && (
          <Badge variant="outline" className="h-4 px-1 text-[9px]">
            {t('audiobook.review.heading')}
          </Badge>
        )}
        <span className="tabular-nums">
          {t('audiobook.tune.tooltipTemperature', { value: formatTemperature(value) })}
          {chunk.temperature_locked
            ? ` · ${t('audiobook.tune.edited')}`
            : chunk.auto_temperature !== null && chunk.auto_temperature !== undefined
              ? ` · ${t('audiobook.tune.auto')}`
              : ''}
        </span>
        <WerBadge wer={chunk.wer} maxWer={maxWer} className="h-4 px-1 text-[9px]" />
        {chunk.is_dirty && (
          <span className="text-amber-600 dark:text-amber-400">{t('audiobook.tune.dirty')}</span>
        )}
      </div>
      <p className="line-clamp-4 leading-snug">{chunk.text}</p>
      {chunk.temperature_note && chunk.temperature_note !== 'neutral' && (
        <p className="text-[11px] text-muted-foreground">{chunk.temperature_note}</p>
      )}
    </div>
  );
}
