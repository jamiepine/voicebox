import { Lock, LockOpen, RefreshCw, Scissors } from 'lucide-react';
import { memo, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import type { DubLine } from '@/lib/api/types';
import { formatTimecode } from '@/lib/hooks/useDub';
import { cn } from '@/lib/utils/cn';

const FIT_ISSUES = new Set(['overflow', 'tight']);

interface DubLineRowProps {
  line: DubLine;
  language: string | null;
  selected: boolean;
  playing: boolean;
  busy: boolean;
  canGenerate: boolean;
  onSelect: (line: DubLine) => void;
  onSave: (line: DubLine, translation: string) => Promise<boolean>;
  onGenerate: (line: DubLine, translation?: string) => Promise<boolean>;
  onToggleLock: (line: DubLine) => void;
  onAcceptSuggestion: (line: DubLine) => void;
  onShorten: (line: DubLine) => void;
}

export const DubLineRow = memo(function DubLineRow({
  line,
  language,
  selected,
  playing,
  busy,
  canGenerate,
  onSelect,
  onSave,
  onGenerate,
  onToggleLock,
  onAcceptSuggestion,
  onShorten,
}: DubLineRowProps) {
  const { t } = useTranslation();
  const rowRef = useRef<HTMLDivElement>(null);
  const textRef = useRef<HTMLTextAreaElement>(null);
  const saved = line.translation?.text ?? '';
  const [draft, setDraft] = useState(saved);
  const [focused, setFocused] = useState(false);
  // A draft whose save failed stays on screen (and dirty) until it is saved or discarded.
  const [unsaved, setUnsaved] = useState<{ text: string; revision: number } | null>(null);

  // Saves still in flight: until they settle, the server's text may be older than the draft.
  const [saving, setSaving] = useState(0);

  useEffect(() => {
    if (!focused && unsaved === null && saving === 0) setDraft(saved);
  }, [saved, focused, unsaved, saving]);

  useEffect(() => {
    if (selected) rowRef.current?.scrollIntoView({ block: 'nearest' });
  }, [selected]);

  // The row owns its draft's save: blur, Escape and Generate all go through these refs.
  const pendingSave = useRef<Promise<boolean> | null>(null);
  const pendingRevision = useRef(-1);
  const handedOff = useRef<string | null>(null);
  const discarding = useRef(false);
  // Bumped on every edit and discard, so a late save failure only restores the draft it sent.
  const revision = useRef(0);
  const dirty = draft.trim() !== saved.trim();

  const commit = () => {
    if (discarding.current) {
      discarding.current = false;
      return;
    }
    if (!dirty || handedOff.current === draft) return;
    const text = draft;
    const sent = revision.current;
    const save = onSave(line, text);
    pendingSave.current = save;
    pendingRevision.current = sent;
    setSaving((n) => n + 1);
    save
      .then((ok) => {
        if (ok) setUnsaved((current) => (current && current.revision <= sent ? null : current));
        else if (revision.current === sent) {
          setUnsaved({ text, revision: sent });
          setDraft(text);
        }
      })
      .finally(() => {
        if (pendingSave.current === save) pendingSave.current = null;
        setSaving((n) => n - 1);
      });
  };

  const generate = async () => {
    if (dirty && pendingSave.current && pendingRevision.current === revision.current) {
      // A blur save of this exact draft is already in flight: wait for it instead of resending.
      if (await pendingSave.current) onGenerate(line);
      return;
    }
    if (dirty) {
      // Blur skips its save while Generate's save is in flight or after it succeeded;
      // a failed save hands the draft back so blur saves it again.
      const handed = draft;
      const sent = revision.current;
      handedOff.current = handed;
      setSaving((n) => n + 1);
      const ok = await onGenerate(line, handed).finally(() => setSaving((n) => n - 1));
      if (ok) {
        setUnsaved((current) => (current && current.revision <= sent ? null : current));
      } else {
        if (handedOff.current === handed) handedOff.current = null;
        if (revision.current === sent) {
          setUnsaved({ text: handed, revision: sent });
          setDraft(handed);
        }
      }
      return;
    }
    if (pendingSave.current && !(await pendingSave.current)) return;
    onGenerate(line);
  };

  const translation = line.translation;
  const suggestion = translation?.suggestion;
  const otherIssues = line.issues.filter((issue) => !FIT_ISSUES.has(issue));

  return (
    // biome-ignore lint/a11y/useKeyWithClickEvents lint/a11y/noStaticElementInteractions: rows are reached with the editor's arrow keys
    <div
      ref={rowRef}
      data-line-id={line.id}
      onClick={() => onSelect(line)}
      className={cn(
        'grid grid-cols-[72px_minmax(0,1fr)_minmax(0,1.2fr)_auto] gap-3 border-b px-3 py-3 transition-colors',
        selected ? 'bg-accent/10' : playing ? 'bg-muted/60' : 'hover:bg-muted/30',
      )}
    >
      <div className="pt-1 text-[11px] leading-5 text-muted-foreground tabular-nums">
        <div>{formatTimecode(line.start)}</div>
        <div className="text-muted-foreground/60">{formatTimecode(line.end)}</div>
      </div>

      <div className="min-w-0 pt-1 text-sm leading-6">
        <p className="whitespace-pre-wrap break-words">{line.source_text}</p>
        {otherIssues.length > 0 && (
          <div className="mt-1.5 flex flex-wrap gap-1">
            {otherIssues.map((issue) => (
              <span
                key={issue}
                className={cn(
                  'rounded-full px-2 py-0.5 text-[11px] font-medium',
                  issue === 'low_confidence' || issue === 'check_translation'
                    ? 'bg-amber-500/15 text-amber-600 dark:text-amber-400'
                    : 'bg-destructive/15 text-destructive',
                )}
              >
                {t(`dubbing.line.issues.${issue}`)}
              </span>
            ))}
          </div>
        )}
      </div>

      <div className="min-w-0 space-y-1.5">
        {language ? (
          <Textarea
            ref={textRef}
            value={draft}
            disabled={line.locked}
            rows={Math.max(2, Math.ceil(draft.length / 48))}
            placeholder={t('dubbing.editor.translationPlaceholder')}
            onFocus={() => {
              handedOff.current = null;
              setFocused(true);
              onSelect(line);
            }}
            onBlur={() => {
              setFocused(false);
              commit();
            }}
            onChange={(event) => {
              revision.current += 1;
              setDraft(event.target.value);
            }}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
                event.preventDefault();
                if (!busy && canGenerate && (dirty ? draft : saved).trim()) generate();
              } else if (event.key === 'Escape') {
                revision.current += 1;
                discarding.current = true;
                setUnsaved(null);
                setDraft(saved);
                textRef.current?.blur();
              }
            }}
            className="min-h-0 resize-none py-1.5 text-sm leading-6"
          />
        ) : null}
        {suggestion && (
          <div className="flex items-start gap-2 rounded-md border border-dashed px-2 py-1.5 text-xs">
            <span className="text-muted-foreground">{t('dubbing.line.suggestion')}</span>
            <span className="flex-1">{suggestion}</span>
            <button
              type="button"
              className="font-medium text-accent hover:underline"
              onClick={(event) => {
                event.stopPropagation();
                onAcceptSuggestion(line);
              }}
            >
              {t('dubbing.line.accept')}
            </button>
            <button
              type="button"
              className="text-muted-foreground hover:text-foreground"
              onClick={(event) => {
                event.stopPropagation();
                revision.current += 1;
                setDraft(suggestion);
                textRef.current?.focus();
              }}
            >
              {t('dubbing.line.edit')}
            </button>
          </div>
        )}
      </div>

      <div className="flex w-[104px] flex-col items-end gap-1.5">
        <TakeBadge line={line} />
        {language && (
          <div className="flex items-center gap-0.5">
            {line.issues.includes('overflow') && !suggestion && (
              <Button
                variant="ghost"
                size="icon"
                className="h-7 w-7"
                title={t('dubbing.line.shorten')}
                aria-label={t('dubbing.line.shorten')}
                disabled={busy || line.locked}
                onClick={(event) => {
                  event.stopPropagation();
                  onShorten(line);
                }}
              >
                <Scissors className="!size-3.5" />
              </Button>
            )}
            <Button
              variant="ghost"
              size="icon"
              className="h-7 w-7"
              title={t('dubbing.line.generate')}
              aria-label={t('dubbing.line.generate')}
              disabled={busy || !canGenerate || !(dirty ? draft : saved).trim()}
              onMouseDown={(event) => event.preventDefault()}
              onClick={(event) => {
                event.stopPropagation();
                generate();
              }}
            >
              <RefreshCw className="!size-3.5" />
            </Button>
            <Button
              variant="ghost"
              size="icon"
              className={cn('h-7 w-7', line.locked && 'text-accent')}
              title={line.locked ? t('dubbing.line.unlock') : t('dubbing.line.lock')}
              aria-label={line.locked ? t('dubbing.line.unlock') : t('dubbing.line.lock')}
              onClick={(event) => {
                event.stopPropagation();
                onToggleLock(line);
              }}
            >
              {line.locked ? <Lock className="!size-3.5" /> : <LockOpen className="!size-3.5" />}
            </Button>
          </div>
        )}
      </div>
    </div>
  );
});

export function TakeBadge({ line }: { line: DubLine }) {
  const { t } = useTranslation();
  const translation = line.translation;
  if (!translation || !translation.text.trim()) return null;
  const state = translation.take_state;
  let label: string;
  let tone: string;
  if (state === 'ready') {
    if (translation.fit_status === 'overflow' && !translation.allow_overlap) {
      label = t('dubbing.line.overflow');
      tone = 'bg-destructive/15 text-destructive';
    } else if (translation.fit_status === 'tight') {
      label = t('dubbing.line.tight');
      tone = 'bg-amber-500/15 text-amber-600 dark:text-amber-400';
    } else {
      label = t('dubbing.line.fits');
      tone = 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400';
    }
  } else if (state === 'stale') {
    label = t('dubbing.line.stale');
    tone = 'bg-muted text-muted-foreground';
  } else if (state === 'queued') {
    label = t('dubbing.line.queued');
    tone = 'bg-accent/15 text-accent';
  } else if (state === 'failed') {
    label = t('dubbing.line.failed');
    tone = 'bg-destructive/15 text-destructive';
  } else {
    label = t('dubbing.line.noTake');
    tone = 'bg-muted text-muted-foreground';
  }
  return (
    <span
      className={cn('whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-medium', tone)}
    >
      {label}
    </span>
  );
}
