import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Loader2, Lock } from 'lucide-react';
import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Textarea } from '@/components/ui/textarea';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import type { DubPastePlan } from '@/lib/api/types';
import { cn } from '@/lib/utils/cn';

interface DubPasteDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  projectId: string;
  language: string;
  languageName: string;
}

export function DubPasteDialog({
  open,
  onOpenChange,
  projectId,
  language,
  languageName,
}: DubPasteDialogProps) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [text, setText] = useState('');
  const [previewed, setPreviewed] = useState<{ text: string; plan: DubPastePlan } | null>(null);
  const plan = previewed?.plan ?? null;

  useEffect(() => {
    if (!open) {
      setText('');
      setPreviewed(null);
    }
  }, [open]);

  const onError = (err: Error) =>
    toast({
      title: t('dubbing.editor.actionFailed'),
      description: err.message,
      variant: 'destructive',
    });

  const preview = useMutation({
    mutationFn: (submitted: string) =>
      apiClient.pasteDubTranslation(projectId, language, submitted, true),
    onSuccess: (result, submitted) => setPreviewed({ text: submitted, plan: result }),
    onError,
  });

  const apply = useMutation({
    mutationFn: (submitted: string) =>
      apiClient.pasteDubTranslation(projectId, language, submitted, false),
    onSuccess: (result) => {
      queryClient.invalidateQueries({ queryKey: ['dub'] });
      toast({ title: t('dubbing.paste.applied', { count: result.applied ?? 0 }) });
      onOpenChange(false);
    },
    onError,
  });

  const applicable = plan ? plan.rows.filter((row) => row.matched && !row.locked).length : 0;

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="flex max-h-[85vh] max-w-3xl flex-col">
        <DialogHeader>
          <DialogTitle>
            {t('dubbing.paste.title')} · {languageName}
          </DialogTitle>
          <DialogDescription>{t('dubbing.paste.description')}</DialogDescription>
        </DialogHeader>

        {plan ? (
          <div className="flex min-h-0 flex-1 flex-col gap-2">
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <span className="font-medium text-foreground">
                {t('dubbing.paste.matched', { matched: plan.matched, total: plan.rows.length })}
              </span>
              <span>· {t(`dubbing.paste.shape.${plan.shape}`)}</span>
            </div>
            {plan.unmatched.length > 0 && (
              <p className="text-xs text-amber-600 dark:text-amber-400">
                {t('dubbing.paste.unmatched', { count: plan.unmatched.length })}
              </p>
            )}
            <div className="min-h-0 flex-1 overflow-y-auto rounded-lg border">
              {plan.rows.map((row) => (
                <div
                  key={row.line_id}
                  className={cn(
                    'grid grid-cols-[32px_minmax(0,1fr)_minmax(0,1fr)_minmax(0,1fr)] gap-3 border-b px-3 py-2 text-xs',
                    !row.matched && 'opacity-50',
                  )}
                >
                  <span className="text-muted-foreground tabular-nums">{row.position + 1}</span>
                  <span className="text-muted-foreground">{row.source_text}</span>
                  <span className="text-muted-foreground line-through decoration-muted-foreground/40">
                    {row.before}
                  </span>
                  <span className="flex items-start gap-1">
                    {row.locked && (
                      <Lock className="mt-0.5 h-3 w-3 shrink-0 text-muted-foreground" />
                    )}
                    {row.after}
                  </span>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <Textarea
            value={text}
            readOnly={preview.isPending}
            onChange={(event) => setText(event.target.value)}
            placeholder={t('dubbing.paste.placeholder')}
            className="min-h-[280px] font-mono text-xs"
            autoFocus
          />
        )}

        <DialogFooter className="gap-2">
          {plan ? (
            <>
              <Button variant="outline" onClick={() => setPreviewed(null)}>
                {t('dubbing.paste.back')}
              </Button>
              <Button
                disabled={applicable === 0 || apply.isPending}
                onClick={() => previewed && apply.mutate(previewed.text)}
              >
                {apply.isPending && <Loader2 className="animate-spin" />}
                {t('dubbing.paste.apply', { count: applicable })}
              </Button>
            </>
          ) : (
            <Button
              disabled={!text.trim() || preview.isPending}
              onClick={() => preview.mutate(text)}
            >
              {preview.isPending && <Loader2 className="animate-spin" />}
              {t('dubbing.paste.preview')}
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
