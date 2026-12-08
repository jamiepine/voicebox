import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Link, useNavigate } from '@tanstack/react-router';
import {
  Clapperboard,
  FileAudio,
  MoreHorizontal,
  Pencil,
  Plus,
  Trash2,
  Upload,
} from 'lucide-react';
import { type DragEvent, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { PreviewBadge } from '@/components/PreviewBadge';
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { Input } from '@/components/ui/input';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import type { DubProject } from '@/lib/api/types';
import {
  dubLanguageName,
  jobCounts,
  useDubActiveJob,
  useDubEvents,
  useDubProjects,
} from '@/lib/hooks/useDub';
import { cn } from '@/lib/utils/cn';
import { formatDate, formatDuration } from '@/lib/utils/format';
import { usePlatform } from '@/platform/PlatformContext';
import { useDubStore } from '@/stores/dubStore';
import { DubImportDialog } from './DubImportDialog';
import { DubReadinessRow } from './DubReadinessRow';
import {
  baseName,
  DUB_MEDIA_ACCEPT,
  type DubSource,
  isDubMedia,
  pickNativeMedia,
  useDubNativeFiles,
  useNativeFileDrop,
} from './dubSource';

export function DubbingTab() {
  const { t } = useTranslation();
  const platform = usePlatform();
  const isTauri = platform.metadata.isTauri;
  const nativeFiles = useDubNativeFiles();
  const { toast } = useToast();
  const { data: projects, isLoading } = useDubProjects();
  const importRequested = useDubStore((s) => s.importRequested);
  const setImportRequested = useDubStore((s) => s.setImportRequested);
  const [importOpen, setImportOpen] = useState(false);
  const [source, setSource] = useState<DubSource | null>(null);
  const [dragging, setDragging] = useState(false);
  const [search, setSearch] = useState('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  useDubEvents();

  useEffect(() => {
    if (importRequested) {
      setImportRequested(false);
      setImportOpen(true);
    }
  }, [importRequested, setImportRequested]);

  const openWith = (next: DubSource | null) => {
    if (next) setSource(next);
    setImportOpen(true);
  };

  useNativeFileDrop((path) => {
    if (!path) return;
    if (nativeFiles) openWith({ kind: 'path', path, name: baseName(path) });
    else toast({ title: t('dubbing.import.remoteDrop'), variant: 'destructive' });
  }, setDragging);

  const browse = async () => {
    if (nativeFiles) {
      const picked = await pickNativeMedia(platform, t('dubbing.import.chooseFile'));
      if (picked) openWith(picked);
      return;
    }
    fileInputRef.current?.click();
  };

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    if (isTauri) return;
    const file = Array.from(event.dataTransfer.files).find((f) => isDubMedia(f.name));
    if (file) openWith({ kind: 'file', file, name: file.name });
  };

  const filtered = useMemo(() => {
    const query = search.trim().toLowerCase();
    if (!query) return projects ?? [];
    return (projects ?? []).filter((p) => p.name.toLowerCase().includes(query));
  }, [projects, search]);

  const hasProjects = (projects?.length ?? 0) > 0;

  return (
    // biome-ignore lint/a11y/noStaticElementInteractions: the whole page accepts a dropped file
    <div
      className="flex h-full min-h-0 flex-col overflow-hidden"
      onDragOver={(event) => {
        event.preventDefault();
        if (!isTauri) setDragging(true);
      }}
      onDragLeave={(event) => {
        if (event.currentTarget === event.target) setDragging(false);
      }}
      onDrop={onDrop}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept={DUB_MEDIA_ACCEPT}
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = '';
          if (file) openWith({ kind: 'file', file, name: file.name });
        }}
      />

      <div className="flex items-center gap-3 pt-8 pb-4">
        <h1 className="text-2xl font-bold">{t('dubbing.title')}</h1>
        <PreviewBadge />
        {hasProjects && (
          <div className="ml-auto flex items-center gap-2">
            <Input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder={t('dubbing.searchPlaceholder')}
              className="h-9 w-56 rounded-full text-sm"
            />
            <Button size="sm" onClick={() => openWith(null)}>
              <Plus />
              {t('dubbing.newDub')}
            </Button>
          </div>
        )}
      </div>

      {!isLoading && !hasProjects ? (
        <div className="flex flex-1 items-center justify-center pb-24">
          <div className="flex w-full max-w-xl flex-col items-center gap-6 text-center">
            <button
              type="button"
              onClick={browse}
              className={cn(
                'flex w-full flex-col items-center gap-3 rounded-2xl border-2 border-dashed px-8 py-14 transition-colors',
                dragging
                  ? 'border-accent bg-accent/5'
                  : 'border-border hover:border-muted-foreground/40',
              )}
            >
              <Upload className="h-8 w-8 text-muted-foreground" />
              <span className="text-base font-medium">{t('dubbing.empty.drop')}</span>
              <span className="text-xs text-muted-foreground">{t('dubbing.empty.formats')}</span>
            </button>
            <p className="text-sm text-muted-foreground">{t('dubbing.empty.description')}</p>
            <DubReadinessRow />
          </div>
        </div>
      ) : (
        <div className="relative min-h-0 flex-1 overflow-y-auto pb-32">
          {dragging && (
            <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center rounded-2xl border-2 border-dashed border-accent bg-background/80">
              <span className="text-base font-medium">{t('dubbing.empty.drop')}</span>
            </div>
          )}
          {filtered.length === 0 && hasProjects ? (
            <p className="py-12 text-center text-sm text-muted-foreground">
              {t('dubbing.noMatches')}
            </p>
          ) : (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(260px,1fr))] gap-4">
              {filtered.map((project) => (
                <DubProjectCard key={project.id} project={project} />
              ))}
            </div>
          )}
          {hasProjects && <DubReadinessRow className="mt-10" />}
        </div>
      )}

      <DubImportDialog
        open={importOpen}
        onOpenChange={(open) => {
          setImportOpen(open);
          if (!open) setSource(null);
        }}
        source={source}
        onSourceChange={setSource}
        onBrowse={browse}
      />
    </div>
  );
}

function DubProjectCard({ project }: { project: DubProject }) {
  const { t, i18n } = useTranslation();
  const navigate = useNavigate();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [renaming, setRenaming] = useState(false);
  const [name, setName] = useState(project.name);
  const [deleting, setDeleting] = useState(false);
  const job = useDubActiveJob(project);

  const rename = useMutation({
    mutationFn: (next: string) => apiClient.updateDubProject(project.id, { name: next }),
    onSuccess: () => {
      setRenaming(false);
      queryClient.invalidateQueries({ queryKey: ['dub'] });
    },
    onError: (err: Error) =>
      toast({
        title: t('dubbing.editor.actionFailed'),
        description: err.message,
        variant: 'destructive',
      }),
  });

  const remove = useMutation({
    mutationFn: () => apiClient.deleteDubProject(project.id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['dub', 'projects'] }),
    onError: (err: Error) =>
      toast({
        title: t('dubbing.editor.actionFailed'),
        description: err.message,
        variant: 'destructive',
      }),
  });

  const hasThumbnail = project.media.available.includes('thumbnail');
  const source = project.source_language ?? project.detected_language;
  const languages = `${source ? dubLanguageName(source, i18n.language) : t('dubbing.sourceAuto')} → ${project.target_languages
    .map((code) => dubLanguageName(code, i18n.language))
    .join(', ')}`;

  return (
    <div className="group relative overflow-hidden rounded-xl border bg-card transition-colors hover:border-muted-foreground/30">
      <Link to="/dubbing/$projectId" params={{ projectId: project.id }} className="block">
        <div className="relative aspect-video bg-muted">
          {hasThumbnail ? (
            <img
              src={apiClient.getDubMediaUrl(project.id, 'thumbnail')}
              alt=""
              className="h-full w-full object-cover"
            />
          ) : (
            <div className="flex h-full w-full items-center justify-center text-muted-foreground">
              {project.media.has_video ? (
                <Clapperboard className="h-8 w-8" />
              ) : (
                <FileAudio className="h-8 w-8" />
              )}
            </div>
          )}
          {project.media.duration ? (
            <span className="absolute bottom-2 right-2 rounded bg-black/70 px-1.5 py-0.5 text-[11px] font-medium text-white tabular-nums">
              {formatDuration(project.media.duration)}
            </span>
          ) : null}
        </div>
        <div className="space-y-1.5 p-3 pr-10">
          <div className="truncate text-sm font-medium">{project.name}</div>
          <div className="truncate text-xs text-muted-foreground">{languages}</div>
          <div className="flex items-center gap-2 text-xs">
            <DubStatusLabel project={project} job={job} />
            {project.updated_at && (
              <span className="truncate text-muted-foreground">
                · {t('dubbing.lastEdited', { time: formatDate(project.updated_at) })}
              </span>
            )}
          </div>
        </div>
      </Link>

      <div className="absolute bottom-2 right-2">
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button variant="ghost" size="icon" className="h-8 w-8" aria-label={project.name}>
              <MoreHorizontal />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            <DropdownMenuItem
              onClick={() =>
                navigate({ to: '/dubbing/$projectId', params: { projectId: project.id } })
              }
            >
              <Clapperboard className="mr-2 h-3.5 w-3.5 text-muted-foreground" />
              {t('dubbing.actions.open')}
            </DropdownMenuItem>
            <DropdownMenuItem
              onClick={() => {
                setName(project.name);
                setRenaming(true);
              }}
            >
              <Pencil className="mr-2 h-3.5 w-3.5 text-muted-foreground" />
              {t('dubbing.actions.rename')}
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            <DropdownMenuItem className="text-destructive" onClick={() => setDeleting(true)}>
              <Trash2 className="mr-2 h-3.5 w-3.5" />
              {t('dubbing.actions.delete')}
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>

      <Dialog open={renaming} onOpenChange={setRenaming}>
        <DialogContent className="max-w-sm">
          <DialogHeader>
            <DialogTitle>{t('dubbing.rename.title')}</DialogTitle>
          </DialogHeader>
          <form
            onSubmit={(event) => {
              event.preventDefault();
              if (name.trim()) rename.mutate(name.trim());
            }}
            className="space-y-4"
          >
            <Input
              value={name}
              onChange={(event) => setName(event.target.value)}
              autoFocus
              maxLength={200}
            />
            <DialogFooter>
              <Button type="submit" disabled={!name.trim() || rename.isPending}>
                {t('dubbing.rename.save')}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <AlertDialog open={deleting} onOpenChange={setDeleting}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('dubbing.delete.title', { name: project.name })}</AlertDialogTitle>
            <AlertDialogDescription>
              {t('dubbing.delete.description')}
              {project.source_copied && <> {t('dubbing.delete.copiedSource')}</>}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t('common.cancel')}</AlertDialogCancel>
            <AlertDialogAction
              className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
              onClick={() => remove.mutate()}
            >
              {t('dubbing.delete.confirm')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}

export function DubStatusLabel({
  project,
  job,
}: {
  project: DubProject;
  job: ReturnType<typeof useDubActiveJob>;
}) {
  const { t } = useTranslation();
  const status = job
    ? job.kind === 'analyze'
      ? 'preparing'
      : job.kind === 'generate'
        ? 'generating'
        : job.kind === 'export'
          ? 'exporting'
          : 'working'
    : project.status === 'preparing' || project.status === 'generating'
      ? 'ready'
      : project.status;

  let label: string;
  let tone = 'text-muted-foreground';
  switch (status) {
    case 'preparing':
      label = t('dubbing.status.preparingPercent', {
        percent: Math.round((job?.progress ?? 0) * 100),
      });
      tone = 'text-accent';
      break;
    case 'generating': {
      const counts = jobCounts(job);
      label = counts ? t('dubbing.status.generatingCount', counts) : t('dubbing.status.generating');
      tone = 'text-accent';
      break;
    }
    case 'exporting':
      label = t('dubbing.status.exporting');
      tone = 'text-accent';
      break;
    case 'working':
      label = t('dubbing.status.working');
      tone = 'text-accent';
      break;
    case 'ready':
      label = t('dubbing.status.ready');
      tone = 'text-foreground/80';
      break;
    case 'done':
      label = t('dubbing.status.done');
      tone = 'text-emerald-500';
      break;
    case 'needs_attention':
    case 'interrupted':
      label = t('dubbing.status.needsAttention');
      tone = 'text-amber-500';
      break;
    case 'empty':
      label = t('dubbing.status.empty');
      tone = 'text-amber-500';
      break;
    default:
      label = t('dubbing.status.new');
  }
  return <span className={cn('shrink-0 font-medium', tone)}>{label}</span>;
}
