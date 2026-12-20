import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import gplText from '../../../../legal/GPL-3.0.txt?raw';
import sourceOffer from '../../../../legal/SOURCE_OFFER.md?raw';

type Section = 'sourceOffer' | 'gpl' | 'thirdParty';

interface LegalNoticesDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function LegalNoticesDialog({ open, onOpenChange }: LegalNoticesDialogProps) {
  const { t } = useTranslation();
  const [section, setSection] = useState<Section>('sourceOffer');
  const [thirdParty, setThirdParty] = useState('');

  useEffect(() => {
    if (!open || thirdParty) return;
    import('../../../../THIRD_PARTY_NOTICES.md?raw').then((mod) => setThirdParty(mod.default));
  }, [open, thirdParty]);

  const body =
    section === 'sourceOffer' ? sourceOffer : section === 'gpl' ? gplText : thirdParty || '…';

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-3xl">
        <DialogHeader>
          <DialogTitle>{t('settings.about.legal.title')}</DialogTitle>
          <DialogDescription>{t('settings.about.legal.description')}</DialogDescription>
        </DialogHeader>
        <div className="flex gap-2">
          {(['sourceOffer', 'gpl', 'thirdParty'] as const).map((key) => (
            <Button
              key={key}
              size="sm"
              variant={section === key ? 'default' : 'outline'}
              onClick={() => setSection(key)}
            >
              {t(`settings.about.legal.${key}`)}
            </Button>
          ))}
        </div>
        <pre className="max-h-[55vh] overflow-auto whitespace-pre-wrap break-words rounded-md border border-border/60 bg-muted/30 p-3 text-xs">
          {body}
        </pre>
      </DialogContent>
    </Dialog>
  );
}
