import { Download, Gauge, Loader2, Pause, Play, Timer } from 'lucide-react';
import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Progress } from '@/components/ui/progress';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { useToast } from '@/components/ui/use-toast';
import type { AudiobookProjectDetail, VoiceProfileResponse } from '@/lib/api/types';
import {
  isProjectActive,
  useCancelAudiobookProject,
  useExportAudiobookProject,
  useStartAudiobookProject,
  useUpdateAudiobookProject,
} from '@/lib/hooks/useAudiobook';
import { useProfileSamples } from '@/lib/hooks/useProfiles';
import { formatEngineName } from '@/lib/utils/format';
import { computeProjectProgress, formatSpan, formatSpeed } from './format';
import { StatusBadge } from './StatusBadge';

/** Select value standing in for "no reference sample" (Radix forbids ""). */
const ALL_SAMPLES = '__all__';

interface ProjectHeaderProps {
  project: AudiobookProjectDetail;
  profiles: VoiceProfileResponse[];
}

export function ProjectHeader({ project, profiles }: ProjectHeaderProps) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const updateProject = useUpdateAudiobookProject();
  const startProject = useStartAudiobookProject();
  const cancelProject = useCancelAudiobookProject();
  const exportProject = useExportAudiobookProject();
  const { data: samples } = useProfileSamples(project.profile_id ?? '');
  const [name, setName] = useState(project.name);

  useEffect(() => setName(project.name), [project.name]);

  const active = isProjectActive(project);
  const progress = computeProjectProgress(project);
  const speed = formatSpeed(project.realtime_factor);
  const remainingChapters = project.chapters.filter(
    (c) => c.include && c.status !== 'completed',
  ).length;
  const hasStarted = project.chapters.some((c) => c.chunks_done > 0);
  const currentChapter = project.chapters.find((c) => c.id === project.current_chapter_id);
  const profileKnown = profiles.some((p) => p.id === project.profile_id);

  const showError = (title: string) => (error: Error) =>
    toast({ title, description: error.message, variant: 'destructive' });

  const saveName = () => {
    const trimmed = name.trim();
    if (!trimmed || trimmed === project.name) {
      setName(project.name);
      return;
    }
    updateProject.mutate(
      { projectId: project.id, data: { name: trimmed } },
      { onError: showError(t('audiobook.toast.updateFailed')) },
    );
  };

  const handleProfileChange = (profileId: string) => {
    updateProject.mutate(
      // The reference sample belongs to the old profile, so clear it too.
      { projectId: project.id, data: { profile_id: profileId, ref_sample_id: '' } },
      { onError: showError(t('audiobook.toast.updateFailed')) },
    );
  };

  const handleSampleChange = (value: string) => {
    updateProject.mutate(
      { projectId: project.id, data: { ref_sample_id: value === ALL_SAMPLES ? '' : value } },
      { onError: showError(t('audiobook.toast.updateFailed')) },
    );
  };

  const handleStart = () => {
    if (!project.profile_id) {
      toast({
        title: t('audiobook.toast.profileRequired'),
        description: t('audiobook.toast.profileRequiredDescription'),
        variant: 'destructive',
      });
      return;
    }
    startProject.mutate(
      { projectId: project.id },
      { onError: showError(t('audiobook.toast.startFailed')) },
    );
  };

  const handlePause = () => {
    cancelProject.mutate(project.id, { onError: showError(t('audiobook.toast.pauseFailed')) });
  };

  const handleExport = () => {
    exportProject.mutate(
      { projectId: project.id, name: project.name },
      { onError: showError(t('audiobook.toast.exportFailed')) },
    );
  };

  return (
    <div className="space-y-4">
      {/* Title */}
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <Input
            value={name}
            onChange={(e) => setName(e.target.value)}
            onBlur={saveName}
            onKeyDown={(e) => {
              if (e.key === 'Enter') e.currentTarget.blur();
              if (e.key === 'Escape') {
                setName(project.name);
                e.currentTarget.blur();
              }
            }}
            aria-label={t('audiobook.header.nameLabel')}
            className="h-auto border-transparent bg-transparent px-1 py-0.5 text-2xl font-bold shadow-none hover:border-border focus-visible:border-border focus-visible:ring-0 focus-visible:ring-offset-0"
          />
          <div className="mt-1 flex flex-wrap items-center gap-2 px-1 text-xs text-muted-foreground">
            <StatusBadge status={project.status} />
            {project.source_filename && <span className="truncate">{project.source_filename}</span>}
            <span>·</span>
            <span>{t('audiobook.header.chapterCount', { count: project.chapters.length })}</span>
            <span>·</span>
            <span>
              {t('audiobook.header.estAudio', { duration: formatSpan(progress.estAudioSeconds) })}
            </span>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2 pt-1">
          {active ? (
            <Button
              variant="outline"
              size="sm"
              onClick={handlePause}
              disabled={cancelProject.isPending}
            >
              {cancelProject.isPending ? (
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              ) : (
                <Pause className="mr-2 h-4 w-4" />
              )}
              {t('audiobook.header.pause')}
            </Button>
          ) : (
            <Button
              size="sm"
              onClick={handleStart}
              disabled={startProject.isPending || remainingChapters === 0 || !project.profile_id}
              title={!project.profile_id ? t('audiobook.header.profileRequired') : undefined}
            >
              {startProject.isPending ? (
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              ) : (
                <Play className="mr-2 h-4 w-4" />
              )}
              {hasStarted ? t('audiobook.header.resume') : t('audiobook.header.start')}
            </Button>
          )}
          <Button
            variant="outline"
            size="sm"
            onClick={handleExport}
            disabled={exportProject.isPending || progress.chaptersDone === 0}
            title={t('audiobook.header.exportHint')}
          >
            {exportProject.isPending ? (
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
            ) : (
              <Download className="mr-2 h-4 w-4" />
            )}
            {t('audiobook.header.export')}
          </Button>
        </div>
      </div>

      {/* Voice */}
      <div className="flex flex-wrap items-end gap-3">
        <div className="space-y-1">
          <div className="text-xs font-medium text-muted-foreground">
            {t('audiobook.header.profile')}
          </div>
          <Select
            value={project.profile_id && profileKnown ? project.profile_id : ''}
            onValueChange={handleProfileChange}
            disabled={active || updateProject.isPending}
          >
            <SelectTrigger className="h-9 w-60">
              <SelectValue placeholder={t('audiobook.header.profilePlaceholder')} />
            </SelectTrigger>
            <SelectContent>
              {profiles.map((profile) => (
                <SelectItem key={profile.id} value={profile.id}>
                  {profile.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <div className="space-y-1">
          <div className="text-xs font-medium text-muted-foreground">
            {t('audiobook.header.referenceSample')}
          </div>
          <Select
            value={project.ref_sample_id || ALL_SAMPLES}
            onValueChange={handleSampleChange}
            disabled={active || !project.profile_id || updateProject.isPending}
          >
            <SelectTrigger className="h-9 w-72">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL_SAMPLES}>{t('audiobook.header.allSamples')}</SelectItem>
              {samples?.map((sample, index) => (
                <SelectItem key={sample.id} value={sample.id}>
                  <span className="block max-w-[22rem] truncate">
                    {t('audiobook.header.sampleLabel', {
                      number: index + 1,
                      text: sample.reference_text || '…',
                    })}
                  </span>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <div className="space-y-1">
          <div className="text-xs font-medium text-muted-foreground">
            {t('audiobook.header.model')}
          </div>
          <Badge variant="outline" className="h-9 rounded-md px-3 text-sm font-medium">
            {formatEngineName(project.engine, project.model_size)}
          </Badge>
        </div>

        {!project.profile_id && (
          <p className="pb-2 text-xs text-amber-600 dark:text-amber-400">
            {t('audiobook.header.profileRequired')}
          </p>
        )}
      </div>

      {/* Overall progress */}
      <div className="rounded-lg border bg-card p-4">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-sm">
          <span className="font-medium">
            {t('audiobook.header.progress', {
              percent: Math.round(progress.fraction * 100),
            })}
          </span>
          <span className="text-muted-foreground">
            {t('audiobook.header.chaptersDone', {
              done: progress.chaptersDone,
              total: progress.chaptersIncluded,
            })}
          </span>
          <span className="text-muted-foreground">
            {t('audiobook.header.chunksDone', {
              done: progress.chunksDone,
              total: progress.chunksTotal,
            })}
          </span>
          <div className="flex-1" />
          {progress.remainingSeconds !== null && progress.remainingSeconds > 0 && (
            <span className="flex items-center gap-1.5 text-muted-foreground">
              <Timer className="h-3.5 w-3.5" />
              {t('audiobook.header.eta', { duration: formatSpan(progress.remainingSeconds) })}
            </span>
          )}
          <span className="flex items-center gap-1.5 text-muted-foreground">
            <Gauge className="h-3.5 w-3.5" />
            {speed ? t('audiobook.header.speed', { speed }) : t('audiobook.header.speedUnknown')}
          </span>
        </div>
        <Progress value={progress.fraction * 100} className="mt-3 h-2" />
        {active && currentChapter && (
          <p className="mt-2 truncate text-xs text-muted-foreground">
            {t('audiobook.header.current', {
              title: currentChapter.title,
              chunk: (project.current_chunk_index ?? currentChapter.chunks_done) + 1,
              total: currentChapter.chunks_total,
            })}
          </p>
        )}
      </div>
    </div>
  );
}
