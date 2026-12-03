import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Link } from '@tanstack/react-router';
import { AlertTriangle, Check, Loader2, Minus } from 'lucide-react';
import { Fragment, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import { useDubCapabilities } from '@/lib/hooks/useDub';
import { cn } from '@/lib/utils/cn';

export function DubReadinessRow({ className }: { className?: string }) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const { data: caps } = useDubCapabilities();

  const install = useMutation({
    mutationFn: (name: string) => apiClient.installDubModel(name),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['dub', 'capabilities'] }),
    onError: (err: Error) =>
      toast({
        title: t('dubbing.editor.actionFailed'),
        description: err.message,
        variant: 'destructive',
      }),
  });

  if (!caps) return null;

  const separation = caps.separation;
  const separationInstalling = separation.installing || install.isPending;

  const items: { key: string; label: string; state: ReactNode }[] = [
    {
      key: 'stt',
      label: t('dubbing.readiness.speechRecognition'),
      state: caps.speech_recognition.ready ? (
        <Ok />
      ) : (
        <span className="text-muted-foreground">{t('dubbing.readiness.downloadsOnFirstUse')}</span>
      ),
    },
    {
      key: 'speakers',
      label: t('dubbing.readiness.speakerDetection'),
      state: (
        <span className="inline-flex items-center gap-1 text-muted-foreground">
          <Minus className="h-3.5 w-3.5" />
          {t('dubbing.readiness.notYet')}
        </span>
      ),
    },
    {
      key: 'separation',
      label: t('dubbing.readiness.separation'),
      state: separation.installed ? (
        <Ok />
      ) : separationInstalling ? (
        <span className="inline-flex items-center gap-1 text-muted-foreground">
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
          {t('dubbing.readiness.installing')}
        </span>
      ) : (
        <button
          type="button"
          className="text-accent hover:underline"
          onClick={() => install.mutate(separation.name)}
        >
          {t('dubbing.readiness.install')}
        </button>
      ),
    },
    {
      key: 'llm',
      label: t('dubbing.readiness.llm'),
      state:
        caps.llm.kind === 'custom' ? (
          <Ok label={t('dubbing.readiness.custom')} />
        ) : (
          <Link to="/settings/captures" className="text-accent hover:underline">
            {t('dubbing.readiness.setUp')}
          </Link>
        ),
    },
  ];

  return (
    <div className={cn('flex flex-col items-center gap-2', className)}>
      <div className="flex flex-wrap items-center justify-center gap-x-2 gap-y-1 text-xs">
        {items.map((item, index) => (
          <Fragment key={item.key}>
            {index > 0 && <span className="text-muted-foreground/50">·</span>}
            <span className="inline-flex items-center gap-1.5">
              <span className="text-foreground/80">{item.label}</span>
              {item.state}
            </span>
          </Fragment>
        ))}
      </div>
      {!caps.ffmpeg && (
        <p className="flex items-center gap-1.5 text-xs text-destructive">
          <AlertTriangle className="h-3.5 w-3.5" />
          {t('dubbing.readiness.noFfmpeg')}
        </p>
      )}
    </div>
  );
}

function Ok({ label }: { label?: string }) {
  const { t } = useTranslation();
  return (
    <span className="inline-flex items-center gap-1 text-emerald-500">
      <Check className="h-3.5 w-3.5" />
      {label ?? t('dubbing.readiness.ready')}
    </span>
  );
}
