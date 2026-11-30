import { memo, useRef } from 'react';
import type { AudiobookChunk, AudiobookChunkStatus } from '@/lib/api/types';
import { cn } from '@/lib/utils/cn';
import { indexAtX, type SegmentLayout } from './tuning';

export type ScrubPhase = 'start' | 'move' | 'end';

interface TimelineProps {
  chunks: AudiobookChunk[];
  layout: SegmentLayout;
  selectedIndex: number | null;
  height: number;
  label: string;
  /** Current position, for assistive tech (seconds). */
  valueNow: number;
  valueMax: number;
  valueText: string;
  /** Press / drag along the strip, `x` in content pixels. */
  onScrub: (x: number, phase: ScrubPhase) => void;
  onHover: (index: number | null) => void;
  onKeyDown: (event: React.KeyboardEvent<HTMLDivElement>) => void;
}

/**
 * Horizontal strip with one segment per chunk (widths from the shared
 * layout). Pressing seeks and selects; dragging scrubs.
 */
export function Timeline({
  chunks,
  layout,
  selectedIndex,
  height,
  label,
  valueNow,
  valueMax,
  valueText,
  onScrub,
  onHover,
  onKeyDown,
}: TimelineProps) {
  const draggingRef = useRef(false);

  const xOf = (event: React.PointerEvent<HTMLDivElement>) =>
    event.clientX - event.currentTarget.getBoundingClientRect().left;

  return (
    <div
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={Math.max(0, Math.round(valueMax))}
      aria-valuenow={Math.round(valueNow)}
      aria-valuetext={valueText}
      className="relative cursor-pointer touch-none select-none rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-ring"
      style={{ width: layout.width, height }}
      onPointerDown={(event) => {
        if (event.button !== 0) return;
        event.preventDefault();
        event.currentTarget.focus({ preventScroll: true });
        event.currentTarget.setPointerCapture(event.pointerId);
        draggingRef.current = true;
        onHover(null);
        onScrub(xOf(event), 'start');
      }}
      onPointerMove={(event) => {
        const x = xOf(event);
        if (draggingRef.current) onScrub(x, 'move');
        else onHover(indexAtX(layout, x));
      }}
      onPointerUp={(event) => {
        if (!draggingRef.current) return;
        draggingRef.current = false;
        if (event.currentTarget.hasPointerCapture(event.pointerId)) {
          event.currentTarget.releasePointerCapture(event.pointerId);
        }
        onScrub(xOf(event), 'end');
      }}
      onPointerCancel={() => {
        draggingRef.current = false;
      }}
      onPointerLeave={() => {
        if (!draggingRef.current) onHover(null);
      }}
      onKeyDown={onKeyDown}
    >
      {chunks.map((chunk, i) => (
        <Segment
          key={chunk.id}
          x={layout.xs[i]}
          width={layout.widths[i]}
          status={chunk.status}
          heading={chunk.kind === 'heading'}
          dirty={chunk.is_dirty}
          selected={selectedIndex === i}
        />
      ))}
    </div>
  );
}

interface SegmentProps {
  x: number;
  width: number;
  status: AudiobookChunkStatus;
  heading: boolean;
  dirty: boolean;
  selected: boolean;
}

const Segment = memo(function Segment({
  x,
  width,
  status,
  heading,
  dirty,
  selected,
}: SegmentProps) {
  const inner = width >= 3 ? width - 1 : width;
  return (
    <div
      className={cn(
        'pointer-events-none absolute top-1 bottom-1 rounded-[2px] transition-colors',
        selected
          ? 'bg-accent'
          : status === 'failed'
            ? 'bg-destructive/50'
            : status === 'done'
              ? heading
                ? 'bg-muted-foreground/60'
                : 'bg-muted-foreground/35'
              : 'bg-muted-foreground/15',
      )}
      style={{ left: x, width: inner }}
    >
      {dirty && <div className="absolute inset-x-0 -top-1 h-[3px] rounded-full bg-amber-500" />}
    </div>
  );
});
