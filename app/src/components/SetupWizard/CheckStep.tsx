import { AlertTriangle, CheckCircle2, Loader2, RefreshCw, XCircle } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import type { SetupCheck, SetupProbe, SetupProbeId } from '@/lib/api/types';
import { cn } from '@/lib/utils/cn';

const PROBE_ORDER: SetupProbeId[] = ['os', 'ram', 'disk', 'cache', 'accelerator', 'network'];

const ACCELERATOR_LABELS: Record<string, string> = {
  cuda: 'CUDA',
  rocm: 'ROCm',
  mps: 'Apple Metal (MPS)',
  mlx: 'Apple Metal (MLX)',
  xpu: 'Intel XPU',
  directml: 'DirectML',
};

interface CheckStepProps {
  check: SetupCheck | undefined;
  isFetching: boolean;
  error: Error | null;
  onRecheck: () => void;
}

export function CheckStep({ check, isFetching, error, onRecheck }: CheckStepProps) {
  const { t } = useTranslation();
  const probes = new Map(check?.probes.map((p) => [p.id, p]));

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-border/60 divide-y divide-border/60">
        {PROBE_ORDER.map((id) => {
          const probe = probes.get(id);
          return (
            <div key={id} className="flex items-start gap-3 px-4 py-3">
              <ProbeIcon status={probe && !isFetching ? probe.status : undefined} />
              <div className="w-32 shrink-0 text-sm font-medium">
                {t(`setup.check.probe.${id}`)}
              </div>
              <div
                className={cn(
                  'min-w-0 flex-1 text-sm',
                  probe?.status === 'warn' && !isFetching
                    ? 'text-amber-600 dark:text-amber-400'
                    : probe?.status === 'error' && !isFetching
                      ? 'text-destructive'
                      : 'text-muted-foreground',
                )}
              >
                {probe && !isFetching ? (
                  <span className="break-words">{describeProbe(probe, t)}</span>
                ) : (
                  <span>{t('setup.check.running')}</span>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {error && (
        <p className="text-sm text-destructive">
          {t('setup.check.failed', { error: error.message })}
        </p>
      )}

      <Button variant="outline" size="sm" onClick={onRecheck} disabled={isFetching}>
        <RefreshCw className={cn(isFetching && 'animate-spin')} />
        {t('setup.actions.recheck')}
      </Button>
    </div>
  );
}

function ProbeIcon({ status }: { status?: SetupProbe['status'] }) {
  if (!status)
    return <Loader2 className="mt-0.5 h-4 w-4 shrink-0 animate-spin text-muted-foreground" />;
  if (status === 'ok') return <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-accent" />;
  if (status === 'warn')
    return <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />;
  return <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-destructive" />;
}

function describeProbe(
  probe: SetupProbe,
  t: (key: string, options?: Record<string, unknown>) => string,
): string {
  const d = probe.detail;
  switch (probe.id) {
    case 'ram':
      return probe.status === 'warn'
        ? t('setup.check.ramLow', { value: probe.value })
        : (probe.value ?? t('common.unknown'));
    case 'disk':
      return probe.status === 'ok'
        ? (probe.value ?? t('common.unknown'))
        : t('setup.check.diskLow', { value: probe.value ?? t('common.unknown') });
    case 'cache':
      return d.writable
        ? `${t('setup.check.cacheWritable')} · ${probe.value}`
        : t('setup.check.cacheNotWritable', { error: d.error ?? probe.value });
    case 'accelerator': {
      if (d.self_test_status === 'pending') return t('setup.check.selfTestPending');
      if (d.fallback_to_cpu)
        return t('setup.check.selfTestFailed', {
          reason: (d.reason as string | null) ?? '',
        }).trim();
      const kind = d.kind as string | null;
      if (!kind) return t('setup.check.cpuOnly');
      const label = ACCELERATOR_LABELS[kind] ?? kind;
      return d.name ? `${label} · ${d.name}` : label;
    }
    case 'network': {
      if (!d.reachable) return t('setup.check.networkOffline', { host: probe.value });
      const key = probe.status === 'warn' ? 'setup.check.networkSlow' : 'setup.check.networkOk';
      return t(key, { host: probe.value, latency: d.latency_ms });
    }
    default:
      return probe.value ?? t('common.unknown');
  }
}
