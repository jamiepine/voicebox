import { memo, useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import type { AudiobookChunk } from '@/lib/api/types';
import { cn } from '@/lib/utils/cn';
import {
  clampTemperature,
  EQ_MAX,
  EQ_MIN,
  formatTemperature,
  indexAtX,
  type SegmentLayout,
  TEMPERATURE_INPUT_MAX,
  TEMPERATURE_INPUT_MIN,
  temperatureColor,
} from './tuning';

/** Clamp for relative edits (keys, drag on a bar): the full valid range, not the drawn one. */
const clampEdit = (value: number) =>
  clampTemperature(value, TEMPERATURE_INPUT_MIN, TEMPERATURE_INPUT_MAX);

/** Pointer travel before a press on a bar starts changing its value. */
const DRAG_THRESHOLD_PX = 2;
/** Local values not confirmed by the cache are dropped after this long. */
const DRAFT_TTL_MS = 2500;

export interface TemperatureEdit {
  index: number;
  /** null = reset to the auto preset (unlock). */
  value: number | null;
}

interface TemperatureEqualizerProps {
  chunks: AudiobookChunk[];
  layout: SegmentLayout;
  /** Current temperature per chunk (from the cache, already optimistic). */
  values: number[];
  /** Neutral point of the colour scale and the dashed reference line. */
  base: number;
  height: number;
  selectedIndex: number | null;
  disabled?: boolean;
  onSelect: (index: number) => void;
  onHover: (index: number | null) => void;
  onCommit: (edits: TemperatureEdit[]) => void;
}

interface DragState {
  pointerId: number;
  origin: number;
  startY: number;
  startValue: number;
  mode: 'press' | 'relative' | 'paint';
  lastIndex: number;
  lastY: number;
  touched: Map<number, number>;
}

/**
 * One vertical bar per chunk, aligned with the timeline columns. Drag a bar
 * vertically to set it, drag across bars to paint, double-click to reset to
 * auto, arrow keys to fine-tune. While dragging only local state changes;
 * edits are committed on pointer-up.
 */
export const TemperatureEqualizer = memo(function TemperatureEqualizer({
  chunks,
  layout,
  values,
  base,
  height,
  selectedIndex,
  disabled,
  onSelect,
  onHover,
  onCommit,
}: TemperatureEqualizerProps) {
  const { t } = useTranslation();
  const rootRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<DragState | null>(null);
  const frameRef = useRef<number | null>(null);
  const ttlRef = useRef<number | null>(null);
  // Values shown ahead of the cache (during a drag and until the edit lands).
  const [draft, setDraft] = useState<Record<number, number>>({});
  const draftRef = useRef(draft);
  draftRef.current = draft;

  const valueAt = useCallback(
    (index: number) => draftRef.current[index] ?? values[index] ?? base,
    [values, base],
  );

  // Drop local values the cache has caught up with (never mid-drag).
  useEffect(() => {
    if (dragRef.current) return;
    setDraft((current) => {
      const keys = Object.keys(current);
      if (keys.length === 0) return current;
      const next: Record<number, number> = {};
      for (const key of keys) {
        const index = Number(key);
        if (Math.abs((values[index] ?? Number.NaN) - current[index]) > 0.004) {
          next[index] = current[index];
        }
      }
      return Object.keys(next).length === keys.length ? current : next;
    });
  }, [values]);

  useEffect(
    () => () => {
      if (frameRef.current !== null) cancelAnimationFrame(frameRef.current);
      if (ttlRef.current !== null) window.clearTimeout(ttlRef.current);
    },
    [],
  );

  const armDraftTtl = () => {
    if (ttlRef.current !== null) window.clearTimeout(ttlRef.current);
    ttlRef.current = window.setTimeout(() => {
      ttlRef.current = null;
      if (!dragRef.current) setDraft({});
    }, DRAFT_TTL_MS);
  };

  const commit = (edits: TemperatureEdit[]) => {
    if (edits.length === 0) return;
    armDraftTtl();
    onCommit(edits);
  };

  // Paint at most once per frame: pointermove can fire far more often.
  const scheduleRender = () => {
    if (frameRef.current !== null) return;
    frameRef.current = requestAnimationFrame(() => {
      frameRef.current = null;
      const drag = dragRef.current;
      if (!drag) return;
      const touched = Object.fromEntries(drag.touched);
      setDraft((current) => ({ ...current, ...touched }));
    });
  };

  const yToValue = (y: number) => clampTemperature(EQ_MAX - (y / height) * (EQ_MAX - EQ_MIN));

  const pointFrom = (event: React.PointerEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  };

  const focusBar = (index: number) => {
    const bar = rootRef.current?.querySelector<HTMLElement>(`[data-index="${index}"]`);
    bar?.focus({ preventScroll: false });
  };

  const handlePointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || disabled) return;
    const { x, y } = pointFrom(event);
    const index = indexAtX(layout, x);
    if (index < 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    onHover(null);
    onSelect(index);
    focusBar(index);
    const startValue = valueAt(index);
    dragRef.current = {
      pointerId: event.pointerId,
      origin: index,
      startY: y,
      startValue,
      mode: 'press',
      lastIndex: index,
      lastY: y,
      touched: new Map(),
    };
  };

  const handlePointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const { x, y } = pointFrom(event);
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) {
      if (!disabled) onHover(indexAtX(layout, x));
      return;
    }
    const index = indexAtX(layout, x);
    if (index < 0) return;

    // Still on the pressed bar: relative vertical drag (a plain click never
    // changes the value).
    if (drag.mode !== 'paint' && index === drag.origin) {
      const dy = y - drag.startY;
      if (drag.mode === 'press' && Math.abs(dy) < DRAG_THRESHOLD_PX) return;
      drag.mode = 'relative';
      drag.touched.set(index, clampEdit(drag.startValue - (dy / height) * (EQ_MAX - EQ_MIN)));
      drag.lastY = y;
      scheduleRender();
      return;
    }

    // Painting: every bar crossed follows the pointer height, interpolated
    // between the previous and current position so fast sweeps leave no gaps.
    drag.mode = 'paint';
    const target = yToValue(y);
    const fromValue = yToValue(drag.lastY);
    const from = drag.lastIndex;
    const steps = Math.abs(index - from);
    const direction = Math.sign(index - from);
    if (steps === 0) drag.touched.set(index, target);
    for (let step = 1; step <= steps; step++) {
      drag.touched.set(
        from + direction * step,
        clampTemperature(fromValue + ((target - fromValue) * step) / steps),
      );
    }
    drag.lastIndex = index;
    drag.lastY = y;
    if (index !== selectedIndex) onSelect(index);
    scheduleRender();
  };

  const endDrag = (event: React.PointerEvent<HTMLDivElement>, keep: boolean) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    dragRef.current = null;
    if (frameRef.current !== null) {
      cancelAnimationFrame(frameRef.current);
      frameRef.current = null;
    }
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    const edits: TemperatureEdit[] = [];
    const touched: Record<number, number> = {};
    for (const [index, value] of drag.touched) {
      if (Math.abs(value - (values[index] ?? Number.NaN)) < 0.005) continue;
      edits.push({ index, value });
      touched[index] = value;
    }
    if (!keep || edits.length === 0) {
      setDraft((current) => {
        const next = { ...current };
        for (const index of drag.touched.keys()) delete next[index];
        return next;
      });
      return;
    }
    setDraft((current) => ({ ...current, ...touched }));
    commit(edits);
  };

  const handleDoubleClick = (event: React.MouseEvent<HTMLDivElement>) => {
    if (disabled) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const index = indexAtX(layout, event.clientX - rect.left);
    if (index < 0) return;
    setDraft((current) => {
      const next = { ...current };
      delete next[index];
      return next;
    });
    commit([{ index, value: null }]);
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLDivElement>, index: number) => {
    const step = event.shiftKey ? 0.05 : 0.01;
    let delta = 0;
    switch (event.key) {
      case 'ArrowUp':
        delta = step;
        break;
      case 'ArrowDown':
        delta = -step;
        break;
      case 'PageUp':
        delta = 0.05;
        break;
      case 'PageDown':
        delta = -0.05;
        break;
      case 'ArrowLeft':
      case 'ArrowRight': {
        event.preventDefault();
        const next = Math.min(
          chunks.length - 1,
          Math.max(0, index + (event.key === 'ArrowLeft' ? -1 : 1)),
        );
        if (next !== index) {
          onSelect(next);
          focusBar(next);
        }
        return;
      }
      case 'Home':
      case 'End': {
        event.preventDefault();
        const next = event.key === 'Home' ? 0 : chunks.length - 1;
        onSelect(next);
        focusBar(next);
        return;
      }
      case 'Delete':
      case 'Backspace':
        if (disabled) return;
        event.preventDefault();
        setDraft((current) => {
          const next = { ...current };
          delete next[index];
          return next;
        });
        commit([{ index, value: null }]);
        return;
      default:
        return;
    }
    event.preventDefault();
    if (disabled) return;
    const value = clampEdit(valueAt(index) + delta);
    setDraft((current) => ({ ...current, [index]: value }));
    commit([{ index, value }]);
  };

  // Stable identity so memoised bars only re-render when their own props change.
  const keyHandlerRef = useRef(handleKeyDown);
  keyHandlerRef.current = handleKeyDown;
  const onBarKeyDown = useCallback(
    (event: React.KeyboardEvent<HTMLDivElement>, index: number) =>
      keyHandlerRef.current(event, index),
    [],
  );

  const baseY = height - ((base - EQ_MIN) / (EQ_MAX - EQ_MIN)) * height;
  const tabIndex = selectedIndex ?? 0;

  return (
    // biome-ignore lint/a11y/useSemanticElements: an absolutely positioned drawing surface, not a form fieldset
    <div
      ref={rootRef}
      role="group"
      aria-label={t('audiobook.tune.equalizerLabel')}
      className={cn(
        'relative touch-none select-none border-t border-dashed border-border',
        disabled ? 'cursor-not-allowed opacity-60' : 'cursor-ns-resize',
      )}
      style={{ width: layout.width, height }}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={(event) => endDrag(event, true)}
      onPointerCancel={(event) => endDrag(event, false)}
      onLostPointerCapture={(event) => endDrag(event, true)}
      onPointerLeave={() => {
        if (!dragRef.current) onHover(null);
      }}
      onDoubleClick={handleDoubleClick}
    >
      {base >= EQ_MIN && base <= EQ_MAX && (
        <div
          className="pointer-events-none absolute inset-x-0 border-t border-dashed border-muted-foreground/30"
          style={{ top: baseY }}
        />
      )}
      {chunks.map((chunk, i) => {
        const value = draft[i] ?? values[i] ?? base;
        return (
          <Bar
            key={chunk.id}
            index={i}
            x={layout.xs[i]}
            width={layout.widths[i]}
            height={height}
            value={value}
            autoValue={chunk.auto_temperature}
            base={base}
            locked={chunk.temperature_locked}
            dirty={chunk.is_dirty}
            selected={selectedIndex === i}
            focusable={tabIndex === i}
            label={t('audiobook.tune.barLabel', { number: i + 1 })}
            valueText={t(
              chunk.temperature_locked
                ? 'audiobook.tune.barValueLocked'
                : 'audiobook.tune.barValueAuto',
              { value: formatTemperature(value) },
            )}
            onKeyDown={onBarKeyDown}
          />
        );
      })}
    </div>
  );
});

interface BarProps {
  index: number;
  x: number;
  width: number;
  height: number;
  value: number;
  autoValue: number | null;
  base: number;
  locked: boolean;
  dirty: boolean;
  selected: boolean;
  focusable: boolean;
  label: string;
  valueText: string;
  onKeyDown: (event: React.KeyboardEvent<HTMLDivElement>, index: number) => void;
}

const Bar = memo(function Bar({
  index,
  x,
  width,
  height,
  value,
  autoValue,
  base,
  locked,
  dirty,
  selected,
  focusable,
  label,
  valueText,
  onKeyDown,
}: BarProps) {
  const span = EQ_MAX - EQ_MIN;
  const fill = Math.min(1, Math.max(0.02, (value - EQ_MIN) / span));
  const gap = width >= 6 ? 2 : width >= 3 ? 1 : 0;
  const autoTop =
    autoValue !== null && Number.isFinite(autoValue)
      ? height - ((Math.min(EQ_MAX, Math.max(EQ_MIN, autoValue)) - EQ_MIN) / span) * height
      : null;

  return (
    <div
      data-index={index}
      role="slider"
      tabIndex={focusable ? 0 : -1}
      aria-label={label}
      aria-valuemin={TEMPERATURE_INPUT_MIN}
      aria-valuemax={TEMPERATURE_INPUT_MAX}
      aria-valuenow={value}
      aria-valuetext={valueText}
      className={cn(
        'absolute top-0 bottom-0 outline-none',
        selected && 'bg-accent/10',
        'focus-visible:bg-accent/20',
      )}
      style={{ left: x, width }}
      onKeyDown={(event) => onKeyDown(event, index)}
    >
      <div
        className={cn(
          'absolute bottom-0 rounded-t-[2px]',
          selected && 'ring-2 ring-accent',
          !selected && dirty && 'ring-1 ring-foreground/80',
        )}
        style={{
          left: gap / 2,
          right: gap / 2,
          height: `${fill * 100}%`,
          background: temperatureColor(value, base),
        }}
      />
      {autoTop !== null && (
        <div
          className="pointer-events-none absolute -inset-x-px h-px bg-foreground/45"
          style={{ top: autoTop }}
        />
      )}
      {locked && (
        <div className="pointer-events-none absolute top-0.5 left-1/2 h-[3px] w-[3px] -translate-x-1/2 rounded-full bg-foreground/80" />
      )}
    </div>
  );
});
