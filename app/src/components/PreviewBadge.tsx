import { useTranslation } from 'react-i18next';
import { Badge } from '@/components/ui/badge';
import { cn } from '@/lib/utils/cn';

/** Marks a feature that ships as a preview. */
export function PreviewBadge({ className }: { className?: string }) {
  const { t } = useTranslation();
  return (
    <Badge
      variant="secondary"
      className={cn(
        'h-5 shrink-0 px-1.5 text-[10px] font-medium text-accent bg-accent/10 border border-accent/20 hover:bg-accent/10',
        className,
      )}
    >
      {t('nav.preview')}
    </Badge>
  );
}
