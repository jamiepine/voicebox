import { useMutation, useQueries, useQueryClient } from '@tanstack/react-query';
import { CircleCheck, CircleX, ListOrdered, Loader2, X } from 'lucide-react';
import { useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import type { HistoryResponse } from '@/lib/api/types';
import { formatElapsed } from '@/lib/utils/format';
import { useGenerationStore } from '@/stores/generationStore';

const ACTIVE_REFETCH_MS = 1500;

const isActive = (g: HistoryResponse) => g.status === 'loading_model' || g.status === 'generating';
const isQueued = (g: HistoryResponse) => isActive(g) && (g.queue_position ?? 0) > 0;

/** Pending, running and finished takes sent from the Generate box this session. */
export function useGenerationQueue() {
  const queueIds = useGenerationStore((s) => s.queueIds);
  const removeFromQueue = useGenerationStore((s) => s.removeFromQueue);
  const results = useQueries({
    queries: queueIds.map((id) => ({
      queryKey: ['history', 'queue', id],
      queryFn: () => apiClient.findGeneration(id),
      refetchInterval: (q: { state: { data?: HistoryResponse | null } }) =>
        q.state.data === null
          ? false
          : !q.state.data || isActive(q.state.data)
            ? ACTIVE_REFETCH_MS
            : false,
    })),
  });

  // A take deleted from History leaves the queue too. A failed poll keeps it and retries.
  const goneIds = queueIds.filter((_, i) => results[i]?.data === null);
  useEffect(() => {
    if (goneIds.length) removeFromQueue(goneIds);
  }, [goneIds, removeFromQueue]);

  const items = results.flatMap((r) => (r.data ? [r.data] : []));
  const running = items.filter((g) => isActive(g) && !isQueued(g));
  const queued = items.filter(isQueued);
  const finished = items.filter((g) => !isActive(g));
  return { items, running, queued, finished, activeCount: running.length + queued.length };
}

export function GenerationQueue() {
  const { t } = useTranslation();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const removeFromQueue = useGenerationStore((s) => s.removeFromQueue);
  const { items, running, queued, finished } = useGenerationQueue();

  const cancel = useMutation({
    mutationFn: (id: string) => apiClient.cancelGeneration(id),
    onSettled: () => queryClient.invalidateQueries({ queryKey: ['history'] }),
    onError: (err: Error) =>
      toast({
        title: t('generation.queue.cancelFailed'),
        description: err.message,
        variant: 'destructive',
      }),
  });

  if (items.length === 0) return null;

  const summary =
    running.length + queued.length > 0
      ? [
          running.length > 0 && t('generation.queue.summaryRunning', { count: running.length }),
          queued.length > 0 && t('generation.queue.summaryQueued', { count: queued.length }),
        ]
          .filter(Boolean)
          .join(' · ')
      : t('generation.queue.summaryDone', { count: finished.length });

  // Running first, then waiting in queue order, then the most recent finished.
  const ordered = [
    ...running,
    ...[...queued].sort((a, b) => (a.queue_position ?? 0) - (b.queue_position ?? 0)),
    ...[...finished].reverse(),
  ];

  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          type="button"
          className="flex items-center gap-1.5 rounded-full border border-border bg-card/80 backdrop-blur px-3 py-1 text-xs text-muted-foreground hover:text-foreground transition-colors"
          aria-label={t('generation.queue.title')}
        >
          {running.length > 0 ? (
            <Loader2 className="h-3 w-3 animate-spin text-accent" />
          ) : (
            <ListOrdered className="h-3 w-3" />
          )}
          {summary}
        </button>
      </PopoverTrigger>
      <PopoverContent side="top" align="end" className="w-80 p-0">
        <div className="flex items-center justify-between px-3 py-2 border-b">
          <span className="text-xs font-medium">{t('generation.queue.title')}</span>
          {finished.length > 0 && (
            <Button
              variant="ghost"
              size="sm"
              className="h-6 px-2 text-xs text-muted-foreground"
              onClick={() => removeFromQueue(finished.map((g) => g.id))}
            >
              {t('generation.queue.clearFinished')}
            </Button>
          )}
        </div>
        <ul className="max-h-72 overflow-y-auto divide-y">
          {ordered.map((g) => {
            const active = isActive(g);
            const failed = g.status === 'failed';
            return (
              <li key={g.id} className="flex items-center gap-2 px-3 py-2">
                <span className="shrink-0">
                  {active ? (
                    isQueued(g) ? (
                      <ListOrdered className="h-3.5 w-3.5 text-muted-foreground" />
                    ) : (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />
                    )
                  ) : failed ? (
                    <CircleX className="h-3.5 w-3.5 text-destructive" />
                  ) : (
                    <CircleCheck className="h-3.5 w-3.5 text-emerald-500" />
                  )}
                </span>
                <div className="min-w-0 flex-1">
                  <div className="truncate text-xs">{g.text}</div>
                  <div className="truncate text-[11px] text-muted-foreground">
                    {g.profile_name}
                    {' · '}
                    {active
                      ? isQueued(g)
                        ? t('history.queued', { count: g.queue_position ?? 0 })
                        : g.status === 'loading_model'
                          ? t('generation.queue.loadingModel')
                          : t('generation.queue.generating')
                      : failed
                        ? /cancel/i.test(g.error ?? '')
                          ? t('generation.queue.cancelled')
                          : t('generation.queue.failed')
                        : g.generation_seconds != null
                          ? t('history.took', { time: formatElapsed(g.generation_seconds) })
                          : t('generation.queue.done')}
                  </div>
                </div>
                {active && (
                  <Button
                    variant="ghost"
                    size="icon"
                    className="h-6 w-6 shrink-0 text-muted-foreground hover:text-foreground"
                    aria-label={t('generation.queue.cancel')}
                    title={t('generation.queue.cancel')}
                    disabled={cancel.isPending && cancel.variables === g.id}
                    onClick={() => cancel.mutate(g.id)}
                  >
                    <X className="h-3.5 w-3.5" />
                  </Button>
                )}
              </li>
            );
          })}
        </ul>
      </PopoverContent>
    </Popover>
  );
}
