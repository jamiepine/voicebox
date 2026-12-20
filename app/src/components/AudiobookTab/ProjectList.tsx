import { BookAudio, MoreHorizontal, Plus, Trash2 } from 'lucide-react';
import { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  ListPane,
  ListPaneActions,
  ListPaneHeader,
  ListPaneScroll,
  ListPaneSearch,
  ListPaneTitle,
  ListPaneTitleRow,
} from '@/components/ListPane';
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
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { useToast } from '@/components/ui/use-toast';
import type { AudiobookProjectSummary } from '@/lib/api/types';
import { useDeleteAudiobookProject } from '@/lib/hooks/useAudiobook';
import { cn } from '@/lib/utils/cn';
import { formatDate } from '@/lib/utils/format';
import { StatusBadge } from './StatusBadge';

interface ProjectListProps {
  projects: AudiobookProjectSummary[];
  isLoading: boolean;
  selectedId: string | null;
  onSelect: (projectId: string | null) => void;
  onNewFromZip: () => void;
  bottomPadding: number;
}

export function ProjectList({
  projects,
  isLoading,
  selectedId,
  onSelect,
  onNewFromZip,
  bottomPadding,
}: ProjectListProps) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const deleteProject = useDeleteAudiobookProject();
  const [search, setSearch] = useState('');
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return projects;
    return projects.filter(
      (p) => p.name.toLowerCase().includes(q) || (p.profile_name || '').toLowerCase().includes(q),
    );
  }, [projects, search]);

  const handleDeleteConfirm = () => {
    if (!deletingId) return;
    const id = deletingId;
    deleteProject.mutate(id, {
      onSuccess: () => {
        if (selectedId === id) onSelect(null);
        setDeletingId(null);
      },
      onError: (error) => {
        toast({
          title: t('audiobook.toast.deleteFailed'),
          description: error.message,
          variant: 'destructive',
        });
      },
    });
  };

  return (
    <ListPane>
      <ListPaneHeader>
        <ListPaneTitleRow>
          <ListPaneTitle>{t('audiobook.title')}</ListPaneTitle>
          <ListPaneActions>
            <Button onClick={onNewFromZip} size="sm">
              <Plus className="mr-2 h-4 w-4" />
              {t('audiobook.newFromZip')}
            </Button>
          </ListPaneActions>
        </ListPaneTitleRow>
        <ListPaneSearch
          value={search}
          onChange={setSearch}
          placeholder={t('audiobook.searchPlaceholder')}
        />
      </ListPaneHeader>

      <ListPaneScroll style={{ paddingBottom: `${bottomPadding}px` }}>
        {isLoading ? (
          <div className="px-4 py-12 text-center text-sm text-muted-foreground">
            {t('audiobook.loading')}
          </div>
        ) : projects.length === 0 ? (
          <button
            type="button"
            onClick={onNewFromZip}
            className="mx-4 w-[calc(100%-2rem)] text-center py-12 px-5 border-2 border-dashed border-muted rounded-2xl text-muted-foreground hover:border-accent/60 transition-colors"
          >
            <BookAudio className="h-12 w-12 mx-auto mb-4 opacity-50" />
            <p className="text-sm">{t('audiobook.list.emptyTitle')}</p>
            <p className="text-xs mt-2">{t('audiobook.list.emptyHint')}</p>
          </button>
        ) : filtered.length === 0 ? (
          <div className="px-4 py-12 text-center text-sm text-muted-foreground">
            <p>{t('audiobook.list.noMatches', { query: search })}</p>
          </div>
        ) : (
          <div className="px-4 pb-6 space-y-1">
            {filtered.map((project) => {
              const isActive = selectedId === project.id;
              return (
                <div key={project.id} className="relative group">
                  <button
                    type="button"
                    onClick={() => onSelect(project.id)}
                    aria-pressed={isActive}
                    className={cn(
                      'w-full text-left p-3 rounded-lg transition-colors block',
                      isActive
                        ? 'bg-muted/70 border border-border'
                        : 'border border-transparent hover:bg-muted/30',
                    )}
                  >
                    <div className="flex items-center gap-2 mb-1.5 pr-8">
                      <span className="text-[11px] text-muted-foreground font-medium">
                        {formatDate(project.updated_at)}
                      </span>
                      <div className="flex-1" />
                      <StatusBadge status={project.status} />
                    </div>
                    <div className="text-[13px] line-clamp-2 leading-snug mb-2">
                      <span className="text-foreground font-medium">{project.name}</span>
                      {project.profile_name ? (
                        <>
                          <span className="mx-1.5 text-muted-foreground/50">·</span>
                          <span className="text-muted-foreground">{project.profile_name}</span>
                        </>
                      ) : null}
                    </div>
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <Badge
                        variant="secondary"
                        className="h-5 px-1.5 text-[10px] gap-1 font-medium bg-muted/60 text-muted-foreground"
                      >
                        {t('audiobook.list.chaptersDone', {
                          done: project.chapters_done,
                          total: project.chapters_total,
                        })}
                      </Badge>
                    </div>
                  </button>
                  <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                      <Button
                        variant="ghost"
                        size="icon"
                        className="absolute top-2 right-2 h-7 w-7 opacity-0 group-hover:opacity-100 focus-visible:opacity-100 transition-opacity"
                        onClick={(e) => e.stopPropagation()}
                        aria-label={t('audiobook.list.actionsLabel', { name: project.name })}
                      >
                        <MoreHorizontal className="h-3.5 w-3.5" />
                      </Button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end">
                      <DropdownMenuItem
                        onClick={() => setDeletingId(project.id)}
                        className="text-destructive focus:text-destructive"
                      >
                        <Trash2 className="mr-2 h-4 w-4" />
                        {t('common.delete')}
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                </div>
              );
            })}
          </div>
        )}
      </ListPaneScroll>

      <AlertDialog
        open={!!deletingId}
        onOpenChange={(open) => {
          if (!open) setDeletingId(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('audiobook.deleteDialog.title')}</AlertDialogTitle>
            <AlertDialogDescription>
              {t('audiobook.deleteDialog.description')}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t('common.cancel')}</AlertDialogCancel>
            <AlertDialogAction asChild>
              <Button
                onClick={handleDeleteConfirm}
                disabled={deleteProject.isPending}
                className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
              >
                {deleteProject.isPending
                  ? t('audiobook.deleteDialog.deleting')
                  : t('common.delete')}
              </Button>
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </ListPane>
  );
}
