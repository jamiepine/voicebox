import type { AudiobookChunk, AudiobookSettings } from '@/lib/api/types';

/** v2 setting defaults, used when a server/project predates the keys. */
export const AUDIOBOOK_V2_DEFAULTS = {
  stutter_pause_ms: 300,
  auto_temperature: true,
  temperature_base: 0.9,
  expressiveness: 1.0,
  temperature_min: 0.72,
  temperature_max: 1.05,
  verify_with_whisper: true,
  max_wer: 0.15,
} satisfies Partial<AudiobookSettings>;

export function withSettingsDefaults(settings: AudiobookSettings): AudiobookSettings {
  const merged = { ...settings };
  for (const [key, value] of Object.entries(AUDIOBOOK_V2_DEFAULTS)) {
    const k = key as keyof typeof AUDIOBOOK_V2_DEFAULTS;
    if (merged[k] === undefined || merged[k] === null) {
      (merged as Record<string, unknown>)[k] = value;
    }
  }
  return merged;
}

/** Vertical range of the temperature equalizer (bar height = value over this range). */
export const EQ_MIN = 0.5;
export const EQ_MAX = 1.2;

/** Range accepted by the numeric temperature input. */
export const TEMPERATURE_INPUT_MIN = 0.3;
export const TEMPERATURE_INPUT_MAX = 1.5;

/** Deviation from the base at which the colour scale is fully cool / warm. */
const COLOUR_FULL_DEVIATION = 0.15;

/** Speaking rate the planner uses for estimates (words per second). */
const WORDS_PER_SECOND = 2.6;

/** Narrowest timeline segment / equalizer column, in pixels. */
export const MIN_SEGMENT_PX = 4;

export function clampTemperature(value: number, min = EQ_MIN, max = EQ_MAX): number {
  return Math.round(Math.min(max, Math.max(min, value)) * 100) / 100;
}

export function formatTemperature(value?: number | null): string {
  if (value === undefined || value === null || !Number.isFinite(value)) return '–';
  return value.toFixed(2);
}

export function formatWer(wer?: number | null): string {
  if (wer === undefined || wer === null || !Number.isFinite(wer)) return '–';
  const percent = wer * 100;
  return `${percent < 10 && percent > 0 ? percent.toFixed(1) : percent.toFixed(0)}%`;
}

export type WerTone = 'good' | 'warn' | 'bad';

export function werTone(wer: number, maxWer: number): WerTone {
  if (wer > maxWer) return 'bad';
  if (wer > Math.min(0.05, maxWer / 2)) return 'warn';
  return 'good';
}

export const WER_TONE_CLASSES: Record<WerTone, string> = {
  good: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400',
  warn: 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400',
  bad: 'border-destructive/30 bg-destructive/10 text-destructive',
};

/**
 * Cool (below base) → neutral (at base) → warm (above base). The neutral end
 * is the theme's muted foreground, so the scale reads in light and dark themes.
 */
export function temperatureColor(value: number, base: number): string {
  const deviation = value - base;
  const strength = Math.min(1, Math.abs(deviation) / COLOUR_FULL_DEVIATION);
  const percent = Math.round(Math.sqrt(strength) * 100);
  const hue = deviation >= 0 ? 'hsl(18 88% 56%)' : 'hsl(210 85% 55%)';
  return `color-mix(in oklab, ${hue} ${percent}%, hsl(var(--muted-foreground)))`;
}

export function estChunkSeconds(text: string): number {
  const words = text.split(/\s+/).filter(Boolean).length;
  return Math.max(0.5, words / WORDS_PER_SECOND);
}

export interface ChapterSegments {
  /** Start of each chunk on the chapter clock (seconds). */
  starts: number[];
  /** Chunk audio plus the pause after it (seconds). */
  spans: number[];
  total: number;
  /** True when the times come from the stitched file (offset_seconds). */
  exact: boolean;
}

/**
 * Chunk positions on the chapter clock. Stitched v2 chapters carry each
 * chunk's real offset. Otherwise durations (or estimates) plus the planned
 * pause are accumulated; when the chapter file exists (e.g. stitched by v1
 * with other gaps, fades and trims) the result is scaled to its real
 * duration so the playhead and seeks don't drift.
 */
export function computeSegments(
  chunks: AudiobookChunk[],
  chapterDuration?: number | null,
): ChapterSegments {
  const n = chunks.length;
  const starts = new Array<number>(n);
  const spans = new Array<number>(n);
  const offsets = chunks.map((c) => c.offset_seconds);
  const exact =
    n > 0 &&
    !!chapterDuration &&
    offsets.every(
      (offset, i) =>
        offset !== null &&
        offset !== undefined &&
        (i === 0 || offset >= (offsets[i - 1] ?? 0)) &&
        offset <= chapterDuration,
    );

  if (exact && chapterDuration) {
    for (let i = 0; i < n; i++) {
      const start = offsets[i] ?? 0;
      const end = i + 1 < n ? (offsets[i + 1] ?? chapterDuration) : chapterDuration;
      starts[i] = start;
      spans[i] = Math.max(0.05, end - start);
    }
    return { starts, spans, total: chapterDuration, exact: true };
  }

  let t = 0;
  for (let i = 0; i < n; i++) {
    const chunk = chunks[i];
    const audio =
      chunk.duration && chunk.duration > 0 ? chunk.duration : estChunkSeconds(chunk.text);
    const pause = i + 1 < n ? Math.max(0, chunk.pause_after_ms) / 1000 : 0;
    starts[i] = t;
    spans[i] = Math.max(0.05, audio + pause);
    t += spans[i];
  }
  if (chapterDuration && chapterDuration > 0 && t > 0) {
    const k = chapterDuration / t;
    for (let i = 0; i < n; i++) {
      starts[i] *= k;
      spans[i] *= k;
    }
    return { starts, spans, total: chapterDuration, exact: false };
  }
  return { starts, spans, total: t, exact: false };
}

export interface SegmentLayout {
  xs: number[];
  widths: number[];
  /** Total content width (≥ the available width; wider = horizontal scroll). */
  width: number;
}

/**
 * Pixel layout proportional to each segment's span, with every segment at
 * least `minPx` wide (water-filling: segments that would be too narrow are
 * pinned to the minimum and the rest share the remaining width).
 */
export function layoutSegments(
  spans: number[],
  available: number,
  minPx = MIN_SEGMENT_PX,
): SegmentLayout {
  const n = spans.length;
  const width = Math.max(available, n * minPx);
  const widths = new Array<number>(n).fill(0);
  if (n === 0) return { xs: [], widths, width };

  const pinned = new Uint8Array(n);
  let freeWidth = width;
  let freeSpan = spans.reduce((sum, s) => sum + Math.max(1e-6, s), 0);
  for (let pass = 0; pass < n; pass++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      if (pinned[i]) continue;
      const span = Math.max(1e-6, spans[i]);
      if ((span / freeSpan) * freeWidth < minPx) {
        pinned[i] = 1;
        widths[i] = minPx;
        freeWidth -= minPx;
        freeSpan -= span;
        changed = true;
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < n; i++) {
    if (pinned[i]) continue;
    widths[i] = freeSpan > 0 ? (Math.max(1e-6, spans[i]) / freeSpan) * freeWidth : minPx;
  }

  const xs = new Array<number>(n);
  let x = 0;
  for (let i = 0; i < n; i++) {
    xs[i] = x;
    x += widths[i];
  }
  return { xs, widths, width };
}

/** Index of the segment containing `x` (clamped to the first/last). */
export function indexAtX(layout: SegmentLayout, x: number): number {
  const { xs } = layout;
  if (xs.length === 0) return -1;
  let lo = 0;
  let hi = xs.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** Index of the segment playing at `time`. */
export function indexAtTime(segments: ChapterSegments, time: number): number {
  const { starts } = segments;
  if (starts.length === 0) return -1;
  let lo = 0;
  let hi = starts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (starts[mid] <= time) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

export function timeToX(segments: ChapterSegments, layout: SegmentLayout, time: number): number {
  const i = indexAtTime(segments, time);
  if (i < 0) return 0;
  const frac = Math.min(1, Math.max(0, (time - segments.starts[i]) / segments.spans[i]));
  return layout.xs[i] + frac * layout.widths[i];
}

export function xToTime(segments: ChapterSegments, layout: SegmentLayout, x: number): number {
  const i = indexAtX(layout, x);
  if (i < 0) return 0;
  const frac = Math.min(1, Math.max(0, (x - layout.xs[i]) / layout.widths[i]));
  return Math.min(segments.total, segments.starts[i] + frac * segments.spans[i]);
}
