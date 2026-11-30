import { useTranslation } from 'react-i18next';
import { Badge } from '@/components/ui/badge';
import { cn } from '@/lib/utils/cn';

interface ModelLicenceBadgeProps {
  licence?: string;
  commercialUse?: boolean;
  className?: string;
}

/** Small badge naming a model's weights licence; non-commercial licences get a warning style. */
export function ModelLicenceBadge({ licence, commercialUse, className }: ModelLicenceBadgeProps) {
  const { t } = useTranslation();
  if (!licence) return null;
  const nonCommercial = commercialUse === false;
  return (
    <Badge
      variant="outline"
      title={
        nonCommercial
          ? t('models.licence.nonCommercialTooltip', { licence })
          : t('models.licence.tooltip', { licence })
      }
      className={cn(
        'h-4 shrink-0 whitespace-nowrap rounded-full px-1.5 py-0 text-[10px] font-medium',
        nonCommercial
          ? 'border-amber-500/40 bg-amber-500/10 text-amber-600 dark:text-amber-400'
          : 'text-muted-foreground',
        className,
      )}
    >
      {nonCommercial ? t('models.licence.nonCommercialLabel', { licence }) : licence}
    </Badge>
  );
}
