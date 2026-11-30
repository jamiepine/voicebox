import { ArrowRight, Plus, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';

interface LexiconRow {
  id: number;
  written: string;
  spoken: string;
}

interface LexiconEditorProps {
  value: Record<string, string>;
  disabled?: boolean;
  onChange: (lexicon: Record<string, string>) => void;
}

let nextRowId = 1;

function toRows(lexicon: Record<string, string>): LexiconRow[] {
  return Object.entries(lexicon).map(([written, spoken]) => ({
    id: nextRowId++,
    written,
    spoken,
  }));
}

function toLexicon(rows: LexiconRow[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (const row of rows) {
    const written = row.written.trim();
    if (written) out[written] = row.spoken.trim();
  }
  return out;
}

function sameLexicon(a: Record<string, string>, b: Record<string, string>): boolean {
  const ak = Object.keys(a);
  const bk = Object.keys(b);
  return ak.length === bk.length && ak.every((k) => a[k] === b[k]);
}

/**
 * Whole-word, case-sensitive replacements applied before any other cleanup
 * ("CMA" → "C M A"). Rows are committed when an input loses focus.
 */
export function LexiconEditor({ value, disabled, onChange }: LexiconEditorProps) {
  const { t } = useTranslation();
  const [rows, setRows] = useState<LexiconRow[]>(() => toRows(value));
  const editingRef = useRef(false);

  // Follow server changes unless the user is mid-edit.
  useEffect(() => {
    if (editingRef.current) return;
    setRows((current) => (sameLexicon(toLexicon(current), value) ? current : toRows(value)));
  }, [value]);

  const commit = (next: LexiconRow[]) => {
    const lexicon = toLexicon(next);
    if (!sameLexicon(lexicon, value)) onChange(lexicon);
  };

  const updateRow = (id: number, patch: Partial<LexiconRow>) => {
    setRows((current) => current.map((row) => (row.id === id ? { ...row, ...patch } : row)));
  };

  const removeRow = (id: number) => {
    const next = rows.filter((row) => row.id !== id);
    setRows(next);
    commit(next);
  };

  return (
    <div className="space-y-2">
      {rows.length === 0 && (
        <p className="text-[11px] text-muted-foreground">{t('audiobook.settings.lexiconEmpty')}</p>
      )}
      {rows.map((row) => (
        <div key={row.id} className="flex items-center gap-2">
          <Input
            value={row.written}
            placeholder={t('audiobook.settings.lexiconWritten')}
            aria-label={t('audiobook.settings.lexiconWritten')}
            disabled={disabled}
            className="h-8 text-sm"
            onFocus={() => {
              editingRef.current = true;
            }}
            onChange={(e) => updateRow(row.id, { written: e.target.value })}
            onBlur={() => {
              editingRef.current = false;
              commit(rows);
            }}
          />
          <ArrowRight className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
          <Input
            value={row.spoken}
            placeholder={t('audiobook.settings.lexiconSpoken')}
            aria-label={t('audiobook.settings.lexiconSpoken')}
            disabled={disabled}
            className="h-8 text-sm"
            onFocus={() => {
              editingRef.current = true;
            }}
            onChange={(e) => updateRow(row.id, { spoken: e.target.value })}
            onBlur={() => {
              editingRef.current = false;
              commit(rows);
            }}
          />
          <Button
            variant="ghost"
            size="icon"
            className="h-8 w-8 shrink-0"
            disabled={disabled}
            onClick={() => removeRow(row.id)}
            aria-label={t('audiobook.settings.lexiconRemove')}
          >
            <X className="h-3.5 w-3.5" />
          </Button>
        </div>
      ))}
      <Button
        variant="outline"
        size="sm"
        disabled={disabled}
        onClick={() =>
          setRows((current) => [...current, { id: nextRowId++, written: '', spoken: '' }])
        }
      >
        <Plus className="mr-2 h-3.5 w-3.5" />
        {t('audiobook.settings.lexiconAdd')}
      </Button>
    </div>
  );
}
