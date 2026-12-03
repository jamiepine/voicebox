import { useMutation, useQuery } from '@tanstack/react-query';
import { AlertTriangle, CheckCircle2, Download, Loader2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Progress } from '@/components/ui/progress';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { apiClient } from '@/lib/api/client';
import type {
  DubExportFormat,
  DubExportRecord,
  DubProjectDetail,
  DubTextChoice,
} from '@/lib/api/types';
import { dubLanguageName, isDubJobActive } from '@/lib/hooks/useDub';
import { cn } from '@/lib/utils/cn';
import { usePlatform } from '@/platform/PlatformContext';
import { useDubStore } from '@/stores/dubStore';
import { baseName, extensionOf, pickNativeSavePath, useDubNativeFiles } from './dubSource';

const TEXT_FORMATS = new Set<DubExportFormat>(['srt', 'vtt', 'txt']);

interface DubExportDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  project: DubProjectDetail;
  language: string | null;
}

export function DubExportDialog({ open, onOpenChange, project, language }: DubExportDialogProps) {
  const { t, i18n } = useTranslation();
  const platform = usePlatform();
  const nativeFiles = useDubNativeFiles();
  const hasVideo = project.media.has_video;
  const formats: DubExportFormat[] = hasVideo
    ? ['mp4', 'wav', 'srt', 'vtt', 'txt']
    : ['wav', 'srt', 'vtt', 'txt'];

  const [format, setFormat] = useState<DubExportFormat>(formats[0]);
  const [lang, setLang] = useState<string>(language ?? project.target_languages[0] ?? '');
  const [includeOriginal, setIncludeOriginal] = useState(false);
  const [text, setText] = useState<DubTextChoice>('target');
  const [speakerPrefix, setSpeakerPrefix] = useState(false);
  const [skipMissing, setSkipMissing] = useState(false);
  const [outputPath, setOutputPath] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [record, setRecord] = useState<DubExportRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const job = useDubStore((s) => (jobId ? s.jobs[jobId] : undefined));
  const seedJob = useDubStore((s) => s.seedJob);

  useEffect(() => {
    if (open) {
      setLang(language ?? project.target_languages[0] ?? '');
      setJobId(null);
      setRecord(null);
      setError(null);
      setOutputPath(null);
    }
  }, [open, language, project.target_languages]);

  const isText = TEXT_FORMATS.has(format);
  const summary = project.languages[lang];
  const overflow = summary?.issues.overflow ?? 0;
  const issueCount = summary?.issue_count ?? 0;
  const missing = summary
    ? Math.max(0, summary.translated - summary.takes.ready - summary.takes.stale)
    : 0;

  const exportId = (job?.result?.export_id as string | undefined) ?? null;
  const { data: jobRecord } = useQuery({
    queryKey: ['dub', 'export', exportId],
    queryFn: () => apiClient.getDubExport(exportId as string),
    enabled: !!exportId && job?.status === 'done',
  });
  const finished = record ?? jobRecord ?? null;
  const running = !!job && isDubJobActive(job);
  const jobFailed =
    job && (job.status === 'failed' || job.status === 'cancelled') ? job.error || job.status : null;

  const start = useMutation({
    mutationFn: () =>
      apiClient.exportDub(project.id, {
        format,
        language: isText && text === 'source' ? null : lang,
        include_original: format === 'mp4' && includeOriginal,
        text,
        speaker_prefix: speakerPrefix,
        skip_missing: skipMissing,
        output_path: outputPath,
        overwrite: true,
      }),
    onMutate: () => {
      setError(null);
      setRecord(null);
      setJobId(null);
    },
    onSuccess: (response) => {
      if (response.export) setRecord(response.export);
      if (response.job) {
        seedJob(response.job);
        setJobId(response.job.id);
      }
    },
    onError: (err: Error) => setError(err.message),
  });

  const chooseDestination = async () => {
    const extension = format === 'mp4' ? 'mp4' : format;
    const picked = await pickNativeSavePath(
      platform,
      `${project.name}.${lang}.${extension}`,
      extension,
    );
    if (picked) setOutputPath(picked);
  };

  const downloadToDisk = async (exported: DubExportRecord) => {
    const name = baseName(exported.path);
    const extension = extensionOf(name);
    await platform.filesystem.saveFile(
      name,
      async () => {
        const response = await fetch(apiClient.getDubExportFileUrl(exported.id));
        if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
        return response.blob();
      },
      extension ? [{ name: extension.toUpperCase(), extensions: [extension] }] : undefined,
    );
  };

  const busy = start.isPending || running;

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg [&>*]:min-w-0">
        <DialogHeader>
          <DialogTitle>{t('dubbing.export.title')}</DialogTitle>
        </DialogHeader>

        <div className="grid grid-cols-2 gap-4">
          <div className="space-y-1.5">
            <div className="text-sm font-medium">{t('dubbing.export.format')}</div>
            <Select
              value={format}
              onValueChange={(v) => {
                setFormat(v as DubExportFormat);
                setOutputPath(null);
              }}
              disabled={busy}
            >
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {formats.map((value) => (
                  <SelectItem key={value} value={value}>
                    {t(`dubbing.export.formats.${value}`)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="space-y-1.5">
            <div className="text-sm font-medium">{t('dubbing.export.language')}</div>
            <Select value={lang} onValueChange={setLang} disabled={busy}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {project.target_languages.map((code) => (
                  <SelectItem key={code} value={code}>
                    {dubLanguageName(code, i18n.language)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>

        {format === 'mp4' && (
          <label
            htmlFor="dub-export-original"
            className="flex cursor-pointer items-center gap-2.5 text-sm"
          >
            <Checkbox
              id="dub-export-original"
              checked={includeOriginal}
              onCheckedChange={setIncludeOriginal}
            />
            {t('dubbing.export.includeOriginal')}
          </label>
        )}

        {isText && (
          <div className="space-y-3">
            <div className="space-y-1.5">
              <div className="text-sm font-medium">{t('dubbing.export.text')}</div>
              <div className="inline-flex rounded-full bg-muted p-0.5 text-xs">
                {(['target', 'source', 'both'] as const).map((value) => (
                  <button
                    key={value}
                    type="button"
                    onClick={() => setText(value)}
                    className={cn(
                      'rounded-full px-3 py-1 font-medium transition-colors',
                      text === value
                        ? 'bg-background text-foreground shadow-sm'
                        : 'text-muted-foreground',
                    )}
                  >
                    {t(`dubbing.export.text${value.charAt(0).toUpperCase()}${value.slice(1)}`)}
                  </button>
                ))}
              </div>
            </div>
            <label
              htmlFor="dub-export-prefix"
              className="flex cursor-pointer items-center gap-2.5 text-sm"
            >
              <Checkbox
                id="dub-export-prefix"
                checked={speakerPrefix}
                onCheckedChange={setSpeakerPrefix}
              />
              {t('dubbing.export.speakerPrefix')}
            </label>
          </div>
        )}

        <div className="space-y-1.5">
          <div className="text-sm font-medium">{t('dubbing.export.destination')}</div>
          <div className="flex items-center gap-2">
            <span className="min-w-0 flex-1 truncate rounded-md border px-3 py-2 text-xs text-muted-foreground">
              {outputPath ?? t('dubbing.export.defaultFolder')}
            </span>
            {nativeFiles && (
              <Button variant="outline" size="sm" onClick={chooseDestination} disabled={busy}>
                {t('dubbing.export.choose')}
              </Button>
            )}
          </div>
        </div>

        {!isText && (
          <div className="space-y-1.5 rounded-lg bg-muted/50 p-3 text-xs">
            {overflow > 0 && (
              <p className="flex items-center gap-1.5 text-amber-600 dark:text-amber-400">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                {t('dubbing.export.overflow', { count: overflow })}
              </p>
            )}
            {issueCount > overflow && (
              <p className="text-muted-foreground">
                {t('dubbing.export.issues', { count: issueCount - overflow })}
              </p>
            )}
            {missing > 0 && (
              <div className="space-y-1.5">
                <p className="text-muted-foreground">
                  {t('dubbing.export.missing', { count: missing })}
                </p>
                <label htmlFor="dub-export-skip" className="flex cursor-pointer items-center gap-2">
                  <Checkbox
                    id="dub-export-skip"
                    checked={skipMissing}
                    onCheckedChange={setSkipMissing}
                  />
                  {t('dubbing.export.skipMissing')}
                </label>
              </div>
            )}
            {overflow === 0 && issueCount === 0 && missing === 0 && (
              <p className="text-muted-foreground">{t('dubbing.export.noIssues')}</p>
            )}
          </div>
        )}

        {running && job && (
          <div className="space-y-1.5">
            <div className="flex justify-between text-xs text-muted-foreground">
              <span>{job.message || job.stage_label || t('dubbing.export.exporting')}</span>
              <span className="tabular-nums">{Math.round(job.progress * 100)}%</span>
            </div>
            <Progress value={job.progress * 100} className="h-1.5" />
          </div>
        )}

        {finished && (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-3 text-xs">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-500" />
            <div className="min-w-0 flex-1">
              <div className="font-medium">{t('dubbing.export.done')}</div>
              <div className="break-all text-muted-foreground">{finished.path}</div>
            </div>
            {!nativeFiles &&
              (platform.metadata.isTauri ? (
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() =>
                    downloadToDisk(finished).catch((err: Error) => setError(err.message))
                  }
                >
                  <Download />
                  {t('dubbing.export.download')}
                </Button>
              ) : (
                <Button variant="outline" size="sm" asChild>
                  <a href={apiClient.getDubExportFileUrl(finished.id)} download>
                    <Download />
                    {t('dubbing.export.download')}
                  </a>
                </Button>
              ))}
          </div>
        )}

        {(error || jobFailed) && (
          <p className="text-xs text-destructive">
            {t('dubbing.export.failed')}: {error || jobFailed}
          </p>
        )}

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            {t('common.close')}
          </Button>
          <Button onClick={() => start.mutate()} disabled={busy || !lang}>
            {busy && <Loader2 className="animate-spin" />}
            {busy ? t('dubbing.export.exporting') : t('dubbing.export.start')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
