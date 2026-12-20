import { useMutation, useQueryClient } from '@tanstack/react-query';
import { AlertTriangle, Loader2 } from 'lucide-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import type { DubJob, DubOptions } from '@/lib/api/types';
import { jobCounts } from '@/lib/hooks/useDub';
import { useDubStore } from '@/stores/dubStore';

const RESUMABLE = new Set(['interrupted', 'failed', 'cancelled']);

export function DubJobStrip({ active, last }: { active: DubJob | null; last: DubJob | null }) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const seedJob = useDubStore((s) => s.seedJob);
  const [dismissed, setDismissed] = useState<string | null>(null);

  const onError = (err: Error) =>
    toast({
      title: t('dubbing.editor.actionFailed'),
      description: err.message,
      variant: 'destructive',
    });
  const refresh = (job: DubJob) => {
    seedJob(job);
    queryClient.invalidateQueries({ queryKey: ['dub', 'project', job.project_id] });
  };
  const cancel = useMutation({
    mutationFn: (id: string) => apiClient.cancelDubJob(id),
    onSuccess: refresh,
    onError,
  });
  const resume = useMutation({
    mutationFn: (id: string) => apiClient.resumeDubJob(id),
    onSuccess: refresh,
    onError,
  });

  const useModel = useMutation({
    mutationFn: async ({ job, size }: { job: DubJob; size: DubOptions['translation_model'] }) => {
      await apiClient.updateDubProject(job.project_id, { options: { translation_model: size } });
      return apiClient.resumeDubJob(job.id);
    },
    onSuccess: refresh,
    onError,
  });

  if (active) {
    const counts = jobCounts(active);
    const label =
      active.kind === 'generate' && counts
        ? t('dubbing.job.generatingCount', counts)
        : active.stage_label || active.kind;
    return (
      <div className="flex items-center gap-4 bg-background px-4 py-3">
        <Loader2 className="h-4 w-4 shrink-0 animate-spin text-accent" />
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex items-baseline gap-2 text-sm">
            <span className="font-medium">{label}</span>
            {(counts ? active.stage_label : active.message) && (
              <span className="truncate text-xs text-muted-foreground">
                {counts ? active.stage_label : active.message}
              </span>
            )}
            <span className="ml-auto text-xs text-muted-foreground tabular-nums">
              {Math.round((active.progress ?? 0) * 100)}%
            </span>
          </div>
          <Progress value={(active.progress ?? 0) * 100} className="h-1.5" />
        </div>
        <Button
          variant="outline"
          size="sm"
          disabled={cancel.isPending}
          onClick={() => cancel.mutate(active.id)}
        >
          {t('dubbing.job.cancel')}
        </Button>
      </div>
    );
  }

  if (last && RESUMABLE.has(last.status) && dismissed !== last.id) {
    const reason =
      last.status === 'interrupted'
        ? last.message || t('dubbing.job.interrupted')
        : last.status === 'cancelled'
          ? t('dubbing.job.cancelled')
          : last.error || t('dubbing.job.failed');
    const action = last.result?.action as
      | { use_downloaded?: DubOptions['translation_model'][] }
      | undefined;
    const downloadedSizes =
      last.error_code === 'model_missing' ? (action?.use_downloaded ?? []) : [];
    return (
      <div className="flex items-center gap-4 bg-background px-4 py-3">
        <AlertTriangle className="h-4 w-4 shrink-0 text-amber-500" />
        <div className="min-w-0 flex-1 text-sm">
          <span className="font-medium">{last.stage_label || last.kind}</span>
          <span className="ml-2 text-xs text-muted-foreground">{reason}</span>
        </div>
        <Button variant="ghost" size="sm" onClick={() => setDismissed(last.id)}>
          {t('dubbing.job.dismiss')}
        </Button>
        {downloadedSizes.map((size) => (
          <Button
            key={size}
            variant="outline"
            size="sm"
            disabled={useModel.isPending || resume.isPending}
            onClick={() => useModel.mutate({ job: last, size })}
          >
            {t('dubbing.job.useModel', { size })}
          </Button>
        ))}
        <Button size="sm" disabled={resume.isPending || useModel.isPending} onClick={() => resume.mutate(last.id)}>
          {t('dubbing.job.resume')}
        </Button>
      </div>
    );
  }

  return null;
}
