import { Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Badge } from '@/components/ui/badge';
import type {
  AudiobookChapterStatus,
  AudiobookChunkStatus,
  AudiobookProjectStatus,
} from '@/lib/api/types';
import { cn } from '@/lib/utils/cn';

type AnyStatus = AudiobookProjectStatus | AudiobookChapterStatus | AudiobookChunkStatus;

const STATUS_CLASSES: Record<AnyStatus, string> = {
  draft: 'bg-muted/60 text-muted-foreground',
  pending: 'bg-muted/60 text-muted-foreground',
  queued: 'bg-blue-500/10 text-blue-600 dark:text-blue-400 border-blue-500/20',
  running: 'bg-accent/15 text-accent border-accent/30',
  paused: 'bg-amber-500/10 text-amber-600 dark:text-amber-400 border-amber-500/20',
  interrupted: 'bg-amber-500/10 text-amber-600 dark:text-amber-400 border-amber-500/20',
  completed: 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/20',
  done: 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/20',
  failed: 'bg-destructive/10 text-destructive border-destructive/30',
};

interface StatusBadgeProps {
  status: AnyStatus;
  className?: string;
}

export function StatusBadge({ status, className }: StatusBadgeProps) {
  const { t } = useTranslation();
  return (
    <Badge
      variant="secondary"
      className={cn(
        'h-5 px-1.5 text-[10px] gap-1 font-medium whitespace-nowrap',
        STATUS_CLASSES[status] ?? STATUS_CLASSES.pending,
        className,
      )}
    >
      {status === 'running' && <Loader2 className="h-3 w-3 animate-spin" />}
      {t(`audiobook.status.${status}`, { defaultValue: status })}
    </Badge>
  );
}
