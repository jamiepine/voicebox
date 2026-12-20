import { type ReactNode, useEffect, useState } from 'react';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Slider } from '@/components/ui/slider';
import { Toggle } from '@/components/ui/toggle';
import { cn } from '@/lib/utils/cn';

interface FieldProps {
  id: string;
  label: string;
  hint?: string;
  value?: ReactNode;
  className?: string;
  children: ReactNode;
}

export function Field({ id, label, hint, value, className, children }: FieldProps) {
  return (
    <div className={cn('space-y-2', className)}>
      <div className="flex items-baseline justify-between gap-2">
        <Label htmlFor={id} className="text-xs font-medium">
          {label}
        </Label>
        {value !== undefined && (
          <span className="text-xs tabular-nums text-muted-foreground">{value}</span>
        )}
      </div>
      {children}
      {hint && <p className="text-[11px] leading-snug text-muted-foreground">{hint}</p>}
    </div>
  );
}

interface SliderFieldProps {
  id: string;
  label: string;
  hint?: string;
  value: number;
  min: number;
  max: number;
  step: number;
  format?: (value: number) => string;
  disabled?: boolean;
  onChange: (value: number) => void;
}

export function SliderField({
  id,
  label,
  hint,
  value,
  min,
  max,
  step,
  format,
  disabled,
  onChange,
}: SliderFieldProps) {
  return (
    <Field id={id} label={label} hint={hint} value={format ? format(value) : value}>
      <Slider
        id={id}
        value={[value]}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        onValueChange={([next]) => {
          if (next !== undefined) onChange(next);
        }}
      />
    </Field>
  );
}

interface ToggleFieldProps {
  id: string;
  label: string;
  hint?: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
}

export function ToggleField({ id, label, hint, checked, disabled, onChange }: ToggleFieldProps) {
  return (
    <div className="flex items-start justify-between gap-4">
      <div className="space-y-0.5">
        <Label htmlFor={id} className="text-xs font-medium">
          {label}
        </Label>
        {hint && <p className="text-[11px] leading-snug text-muted-foreground">{hint}</p>}
      </div>
      <Toggle id={id} checked={checked} disabled={disabled} onCheckedChange={onChange} />
    </div>
  );
}

interface NumberFieldProps {
  id: string;
  label: string;
  hint?: string;
  value: number | null;
  min?: number;
  max?: number;
  step?: number;
  /** When true an empty input commits `null` ("model default"). */
  nullable?: boolean;
  integer?: boolean;
  placeholder?: string;
  disabled?: boolean;
  onChange: (value: number | null) => void;
}

/**
 * Number input that commits on blur / Enter so half-typed values ("0.") are
 * never saved. Out-of-range values are clamped.
 */
export function NumberField({
  id,
  label,
  hint,
  value,
  min,
  max,
  step,
  nullable,
  integer,
  placeholder,
  disabled,
  onChange,
}: NumberFieldProps) {
  const [text, setText] = useState(value === null ? '' : String(value));

  useEffect(() => setText(value === null ? '' : String(value)), [value]);

  const commit = () => {
    const trimmed = text.trim();
    if (trimmed === '') {
      if (nullable) {
        if (value !== null) onChange(null);
      } else {
        setText(value === null ? '' : String(value));
      }
      return;
    }
    let parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) {
      setText(value === null ? '' : String(value));
      return;
    }
    if (integer) parsed = Math.round(parsed);
    if (min !== undefined) parsed = Math.max(min, parsed);
    if (max !== undefined) parsed = Math.min(max, parsed);
    setText(String(parsed));
    if (parsed !== value) onChange(parsed);
  };

  return (
    <Field id={id} label={label} hint={hint}>
      <Input
        id={id}
        type="number"
        inputMode="decimal"
        value={text}
        min={min}
        max={max}
        step={step}
        placeholder={placeholder}
        disabled={disabled}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === 'Enter') e.currentTarget.blur();
        }}
        className="h-9"
      />
    </Field>
  );
}
