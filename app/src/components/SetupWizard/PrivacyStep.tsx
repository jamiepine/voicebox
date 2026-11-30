import { CloudOff, HardDrive, UserX } from 'lucide-react';
import { useTranslation } from 'react-i18next';

export function PrivacyStep() {
  const { t } = useTranslation();
  const rows = [
    { icon: HardDrive, text: t('setup.privacy.local') },
    { icon: CloudOff, text: t('setup.privacy.network') },
    { icon: UserX, text: t('setup.privacy.noAccount') },
  ];
  return (
    <ul className="space-y-3">
      {rows.map(({ icon: Icon, text }) => (
        <li key={text} className="flex items-start gap-3 rounded-xl border border-border/60 p-4">
          <Icon className="mt-0.5 h-4 w-4 shrink-0 text-accent" />
          <span className="text-sm text-foreground/90">{text}</span>
        </li>
      ))}
    </ul>
  );
}
