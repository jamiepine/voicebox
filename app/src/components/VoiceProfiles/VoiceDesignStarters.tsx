import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Loader2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { apiClient } from '@/lib/api/client';
import type { DesignStartingPoint, VoiceDescriptionReading } from '@/lib/api/types';
import { cn } from '@/lib/utils/cn';
import { activeStartingPoint, designDetailRows, designPromptToSend } from '@/lib/utils/voiceDesign';

const STARTING_POINTS_KEY = ['designStartingPoints'] as const;
const describeKey = (description: string) => ['describeVoice', description] as const;

function useDebounced<T>(value: T, ms: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return debounced;
}

function valueKey(value: string): string {
  return value.replace(/[\s-]+/g, '_');
}

function capitalise(value: string): string {
  return value.replace(/\b\w/g, (c) => c.toUpperCase());
}

interface StartingPointChipsProps {
  prompt: string;
  onPick: (description: string) => void;
}

/** Example descriptions above the design box; picking one replaces the description. */
export function DesignStartingPointChips({ prompt, onPick }: StartingPointChipsProps) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const { data } = useQuery({
    queryKey: STARTING_POINTS_KEY,
    queryFn: () => apiClient.listDesignStartingPoints(),
    staleTime: Number.POSITIVE_INFINITY,
  });
  const points = data?.starting_points;
  if (!points?.length) return null;
  const active = activeStartingPoint(prompt, points);

  const pick = (point: DesignStartingPoint) => {
    // The server already read this description; seed the summary so it flips at once.
    queryClient.setQueryData<VoiceDescriptionReading>(describeKey(point.description), {
      description: point.description,
      attributes: point.attributes,
      tips: point.tips,
    });
    onPick(point.description);
  };

  return (
    <div className="space-y-1.5">
      <div className="text-xs font-medium text-muted-foreground">
        {t('profileForm.design.startingPoints.label')}
      </div>
      <div className="flex flex-wrap gap-1.5">
        {points.map((point) => {
          const isActive = active?.id === point.id;
          return (
            <button
              key={point.id}
              type="button"
              onClick={() => pick(point)}
              aria-pressed={isActive}
              title={point.description}
              className={cn(
                'rounded-full border px-2.5 py-1 text-xs transition-colors',
                isActive
                  ? 'border-accent bg-accent text-accent-foreground'
                  : 'border-border bg-card text-muted-foreground hover:bg-muted hover:text-foreground',
              )}
            >
              {t(`profileForm.design.startingPoints.items.${point.id}`, {
                defaultValue: capitalise(point.id),
              })}
            </button>
          );
        })}
      </div>
    </div>
  );
}

interface DesignDetailsProps {
  prompt: string;
}

/**
 * What the server reads from the description that will be saved. It is
 * computed by the server from the exact text the form sends, so it can't
 * drift from what the engine receives; while an edit is in flight it shows
 * as updating rather than showing the previous reading as current.
 */
export function DesignDetailsSummary({ prompt }: DesignDetailsProps) {
  const { t } = useTranslation();
  const sent = designPromptToSend(prompt);
  const debounced = useDebounced(sent, 300);
  const { data, isFetching, isError } = useQuery({
    queryKey: describeKey(debounced),
    queryFn: () => apiClient.describeVoice(debounced),
    enabled: debounced.length > 0,
    placeholderData: (previous) => previous,
    staleTime: Number.POSITIVE_INFINITY,
    retry: false,
  });

  if (!sent) return null;
  const current = data?.description === sent.replace(/\s+/g, ' ');
  const updating = !current && (isFetching || debounced !== sent);

  return (
    <div
      className="rounded-lg border border-border bg-muted/30 px-3 py-2.5 space-y-2"
      aria-live="polite"
      aria-busy={updating}
    >
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium">{t('profileForm.design.details.title')}</span>
        {updating && (
          <span className="flex items-center gap-1 text-[11px] text-muted-foreground">
            <Loader2 className="h-3 w-3 animate-spin" />
            {t('profileForm.design.details.updating')}
          </span>
        )}
      </div>
      {isError && !data ? (
        <p className="text-xs text-muted-foreground">{t('profileForm.design.details.error')}</p>
      ) : data ? (
        <div className={cn('space-y-2 transition-opacity', updating && 'opacity-50')}>
          <dl className="grid grid-cols-5 gap-2">
            {designDetailRows(data.attributes).map(({ field, value }) => (
              <div key={field} className="min-w-0">
                <dt className="text-[10px] uppercase tracking-wide text-muted-foreground">
                  {t(`profileForm.design.details.fields.${field}`)}
                </dt>
                <dd
                  className={cn(
                    'text-xs truncate',
                    value ? 'text-foreground' : 'text-muted-foreground/60',
                  )}
                >
                  {value
                    ? t(`profileForm.design.details.values.${valueKey(value)}`, {
                        defaultValue: capitalise(value),
                      })
                    : t('profileForm.design.details.unset')}
                </dd>
              </div>
            ))}
          </dl>
          {data.attributes.tone.length > 0 && (
            <div className="flex flex-wrap gap-1">
              {data.attributes.tone.map((tone) => (
                <span
                  key={tone}
                  className="rounded-full bg-background border border-border px-2 py-0.5 text-[11px] text-muted-foreground"
                >
                  {t(`profileForm.design.details.tones.${valueKey(tone)}`, {
                    defaultValue: capitalise(tone),
                  })}
                </span>
              ))}
            </div>
          )}
        </div>
      ) : null}
    </div>
  );
}
