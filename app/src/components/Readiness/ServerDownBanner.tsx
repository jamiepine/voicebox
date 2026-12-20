import { useQueryClient } from '@tanstack/react-query';
import { Link } from '@tanstack/react-router';
import { RotateCw, ServerCrash } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { useServerHealth } from '@/lib/hooks/useServer';

/** Shown on every page while the backend can't be reached. */
export function ServerDownBanner() {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const { isError, isFetching, refetch } = useServerHealth();
  if (!isError) return null;

  return (
    <div
      role="alert"
      className="mt-4 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border border-destructive/40 bg-destructive/5 px-4 py-2.5 text-sm"
    >
      <ServerCrash className="h-4 w-4 shrink-0 text-destructive" />
      <span className="min-w-0 flex-1">{t('readiness.serverDown.title')}</span>
      <div className="flex items-center gap-2">
        <Button
          size="sm"
          disabled={isFetching}
          onClick={async () => {
            await refetch();
            queryClient.invalidateQueries();
          }}
        >
          <RotateCw className={`mr-1.5 h-3.5 w-3.5 ${isFetching ? 'animate-spin' : ''}`} />
          {t('readiness.actions.retry')}
        </Button>
        <Button size="sm" variant="outline" asChild>
          <Link to="/settings/logs">{t('readiness.serverDown.openLogs')}</Link>
        </Button>
      </div>
    </div>
  );
}
