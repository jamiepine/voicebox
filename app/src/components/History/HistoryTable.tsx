import { useMutation, useQueryClient } from '@tanstack/react-query';
import { AnimatePresence, motion } from 'framer-motion';
import {
  AudioLines,
  Download,
  FileArchive,
  ListChecks,
  Loader2,
  MoreHorizontal,
  Play,
  RotateCcw,
  Square,
  Star,
  Trash2,
  Wand2,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { AudioBars } from '@/components/AudioBars';
import { EffectsChainEditor } from '@/components/Effects/EffectsChainEditor';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Textarea } from '@/components/ui/textarea';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import type {
  EffectConfig,
  GenerationExportFormat,
  GenerationVersionResponse,
  HistoryResponse,
} from '@/lib/api/types';
import { BOTTOM_SAFE_AREA_PADDING } from '@/lib/constants/ui';
import {
  useClearFailedGenerations,
  useDeleteGeneration,
  useExportGeneration,
  useExportGenerationAudio,
  useHistory,
  useImportGeneration,
} from '@/lib/hooks/useHistory';
import { cn } from '@/lib/utils/cn';
import { formatDate, formatDuration, formatEngineName } from '@/lib/utils/format';
import { useGenerationStore } from '@/stores/generationStore';
import { usePlayerStore } from '@/stores/playerStore';
import { RenderMetadata } from './RenderMetadata';

const isRunning = (g: HistoryResponse) => g.status === 'loading_model' || g.status === 'generating';

export function HistoryTable() {
  const { t } = useTranslation();
  const [page, setPage] = useState(0);
  const [allHistory, setAllHistory] = useState<HistoryResponse[]>([]);
  const [total, setTotal] = useState(0);
  const [isScrolled, setIsScrolled] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const loadMoreRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [importDialogOpen, setImportDialogOpen] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false);
  const [generationToDelete, setGenerationToDelete] = useState<{ id: string; name: string } | null>(
    null,
  );
  const [effectsDialogOpen, setEffectsDialogOpen] = useState(false);
  const [effectsTargetId, setEffectsTargetId] = useState<string | null>(null);
  const [effectsTargetVersions, setEffectsTargetVersions] = useState<GenerationVersionResponse[]>(
    [],
  );
  const [effectsSourceVersionId, setEffectsSourceVersionId] = useState<string | null>(null);
  const [effectsChain, setEffectsChain] = useState<EffectConfig[]>([]);
  const [applyingEffects, setApplyingEffects] = useState(false);
  const [expandedVersionsId, setExpandedVersionsId] = useState<string | null>(null);
  const [liveProgress, setLiveProgress] = useState<{
    id: string;
    status: string;
    stage?: string | null;
    progress_pct?: number | null;
    chunks_done?: number | null;
    chunks_total?: number | null;
    tokens_generated?: number | null;
    generated_seconds?: number | null;
    expected_seconds?: number | null;
  } | null>(null);
  const limit = 20;
  const { toast } = useToast();
  const queryClient = useQueryClient();

  const {
    data: historyData,
    isLoading,
    isFetching,
  } = useHistory({
    limit,
    offset: page * limit,
  });

  const deleteGeneration = useDeleteGeneration();
  const clearFailed = useClearFailedGenerations();
  const [clearFailedDialogOpen, setClearFailedDialogOpen] = useState(false);
  const [selectMode, setSelectMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [bulkDeleteOpen, setBulkDeleteOpen] = useState(false);
  const [bulkDeleting, setBulkDeleting] = useState(false);
  const exportGeneration = useExportGeneration();
  const exportGenerationAudio = useExportGenerationAudio();
  const importGeneration = useImportGeneration();
  const cancelGeneration = useMutation({
    mutationFn: (generationId: string) => apiClient.cancelGeneration(generationId),
    onSuccess: async (data) => {
      await queryClient.invalidateQueries({ queryKey: ['history'] });
      toast({
        title: 'Cancelling generation',
        description: data.message,
      });
    },
    onError: (error) => {
      toast({
        title: 'Cancel failed',
        description: error instanceof Error ? error.message : 'Could not cancel generation',
        variant: 'destructive',
      });
    },
  });
  const addPendingGeneration = useGenerationStore((state) => state.addPendingGeneration);
  const setAudioWithAutoPlay = usePlayerStore((state) => state.setAudioWithAutoPlay);
  const restartCurrentAudio = usePlayerStore((state) => state.restartCurrentAudio);
  const currentAudioId = usePlayerStore((state) => state.audioId);
  const isPlaying = usePlayerStore((state) => state.isPlaying);
  const audioUrl = usePlayerStore((state) => state.audioUrl);
  const historySource = historyData?.items ?? allHistory;
  const activeGeneration =
    historySource.filter(isRunning).find((g) => (g.queue_position ?? 0) === 0) ??
    historySource.find(isRunning) ??
    null;
  const activeGenerationId = activeGeneration?.id ?? null;

  // Subscribe to real-time SSE progress for the currently running generation.
  useEffect(() => {
    if (!activeGenerationId) {
      setLiveProgress(null);
      return;
    }
    // Reset cleanly to 0% when a new generation starts.
    setLiveProgress({
      id: activeGenerationId,
      status: activeGeneration?.status ?? 'generating',
      stage: activeGeneration?.stage ?? activeGeneration?.status ?? 'generating',
      progress_pct: 0,
      chunks_done: activeGeneration?.chunks_done ?? 0,
      chunks_total: activeGeneration?.chunks_total ?? 0,
      tokens_generated: activeGeneration?.tokens_generated ?? 0,
      generated_seconds: activeGeneration?.generated_seconds ?? 0,
      expected_seconds: activeGeneration?.expected_seconds ?? null,
    });

    const source = new EventSource(apiClient.getGenerationStatusUrl(activeGenerationId));
    source.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.status === 'completed' || data.status === 'failed' || data.status === 'not_found') {
          source.close();
          setLiveProgress(null);
          queryClient.invalidateQueries({ queryKey: ['history'] });
          return;
        }
        setLiveProgress({
          id: data.id,
          status: data.status,
          stage: data.stage ?? data.status,
          progress_pct: typeof data.progress_pct === 'number' ? data.progress_pct : null,
          chunks_done: typeof data.chunks_done === 'number' ? data.chunks_done : null,
          chunks_total: typeof data.chunks_total === 'number' ? data.chunks_total : null,
          tokens_generated:
            typeof data.tokens_generated === 'number' ? data.tokens_generated : null,
          generated_seconds:
            typeof data.generated_seconds === 'number' ? data.generated_seconds : null,
          expected_seconds:
            typeof data.expected_seconds === 'number' ? data.expected_seconds : null,
        });
      } catch {
        // Ignore malformed SSE frames
      }
    };
    source.onerror = () => {
      source.close();
    };
    return () => {
      source.close();
    };
  }, [activeGenerationId, queryClient]);
  const isPlayerVisible = !!audioUrl;

  // Update accumulated history when new data arrives
  useEffect(() => {
    if (historyData?.items) {
      setTotal(historyData.total);
      if (page === 0) {
        // Reset to first page
        setAllHistory(historyData.items);
      } else {
        // Refresh rows already shown (a refetch carries new status and queue
        // position), then append the new ones
        setAllHistory((prev) => {
          const fresh = new Map(historyData.items.map((item) => [item.id, item]));
          const existingIds = new Set(prev.map((item) => item.id));
          const newItems = historyData.items.filter((item) => !existingIds.has(item.id));
          return [...prev.map((item) => fresh.get(item.id) ?? item), ...newItems];
        });
      }
    }
  }, [historyData, page]);

  // Reset to page 0 when deletions, imports, or generation completions occur
  const pendingCount = useGenerationStore((state) => state.pendingGenerationIds.size);
  const pendingGenerationIds = useGenerationStore((state) => state.pendingGenerationIds);
  // Active rows (running, or just retried or regenerated) can't be bulk-deleted.
  const isActive = (g: HistoryResponse) => isRunning(g) || pendingGenerationIds.has(g.id);

  useEffect(() => {
    setSelectedIds((prev) => {
      const next = new Set(
        [...prev].filter((id) => {
          const gen = allHistory.find((g) => g.id === id);
          return !pendingGenerationIds.has(id) && !(gen && isRunning(gen));
        }),
      );
      return next.size === prev.size ? prev : next;
    });
  }, [allHistory, pendingGenerationIds]);
  const prevPendingCountRef = useRef(pendingCount);
  useEffect(() => {
    if (deleteGeneration.isSuccess || importGeneration.isSuccess || clearFailed.isSuccess) {
      setPage(0);
      setAllHistory([]);
    }
  }, [deleteGeneration.isSuccess, importGeneration.isSuccess, clearFailed.isSuccess]);

  useEffect(() => {
    // A generation finished (pending count decreased) — scroll back to show it
    if (
      prevPendingCountRef.current > 0 &&
      pendingCount < prevPendingCountRef.current &&
      page !== 0
    ) {
      setPage(0);
      setAllHistory([]);
    }
    prevPendingCountRef.current = pendingCount;
  }, [pendingCount, page]);

  // Intersection Observer for infinite scroll
  useEffect(() => {
    const loadMoreEl = loadMoreRef.current;
    if (!loadMoreEl) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const target = entries[0];
        if (target.isIntersecting && !isFetching && allHistory.length < total) {
          setPage((prev) => prev + 1);
        }
      },
      {
        root: scrollRef.current,
        rootMargin: '100px',
        threshold: 0.1,
      },
    );

    observer.observe(loadMoreEl);
    return () => observer.disconnect();
  }, [isFetching, allHistory.length, total]);

  // Track scroll position for gradient effect
  useEffect(() => {
    const scrollEl = scrollRef.current;
    if (!scrollEl) return;

    const handleScroll = () => {
      setIsScrolled(scrollEl.scrollTop > 0);
    };

    scrollEl.addEventListener('scroll', handleScroll);
    return () => scrollEl.removeEventListener('scroll', handleScroll);
  }, []);

  const handlePlay = (audioId: string, text: string, profileId: string) => {
    // If clicking the same audio, restart it from the beginning
    if (currentAudioId === audioId) {
      restartCurrentAudio();
    } else {
      // Otherwise, load the new audio and auto-play it
      const audioUrl = apiClient.getAudioUrl(audioId);
      setAudioWithAutoPlay(audioUrl, audioId, profileId, text.substring(0, 50));
    }
  };

  const handleDownloadAudio = (
    generationId: string,
    text: string,
    format: GenerationExportFormat = 'wav',
  ) => {
    exportGenerationAudio.mutate(
      { generationId, text, format },
      {
        onError: (error) => {
          toast({
            title: 'Failed to download audio',
            description: error.message,
            variant: 'destructive',
          });
        },
      },
    );
  };

  const handleExportPackage = (generationId: string, text: string) => {
    exportGeneration.mutate(
      { generationId, text },
      {
        onError: (error) => {
          toast({
            title: 'Failed to export generation',
            description: error.message,
            variant: 'destructive',
          });
        },
      },
    );
  };

  const handleDeleteClick = (generationId: string, profileName: string) => {
    setGenerationToDelete({ id: generationId, name: profileName });
    setDeleteDialogOpen(true);
  };

  const handleDeleteConfirm = () => {
    if (generationToDelete) {
      deleteGeneration.mutate(generationToDelete.id);
      setDeleteDialogOpen(false);
      setGenerationToDelete(null);
    }
  };

  const toggleSelected = (generationId: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(generationId)) {
        next.delete(generationId);
      } else {
        next.add(generationId);
      }
      return next;
    });
  };

  const exitSelectMode = () => {
    setSelectMode(false);
    setSelectedIds(new Set());
  };

  const handleBulkDeleteConfirm = async () => {
    setBulkDeleting(true);
    const idsToDelete = allHistory
      .filter((g) => selectedIds.has(g.id) && !isActive(g))
      .map((g) => g.id);
    const deletedIds = new Set<string>();
    for (const id of idsToDelete) {
      try {
        await apiClient.deleteGeneration(id);
        deletedIds.add(id);
      } catch (error) {
        console.error('Failed to delete generation', id, error);
      }
    }
    const failed = idsToDelete.length - deletedIds.size;
    setBulkDeleting(false);
    setBulkDeleteOpen(false);
    exitSelectMode();
    setAllHistory((prev) => prev.filter((g) => !deletedIds.has(g.id)));
    setPage(0);
    await queryClient.invalidateQueries({ queryKey: ['history'] });
    toast({
      title: t('history.bulkDelete.deleted', { count: deletedIds.size }),
      description: failed > 0 ? t('history.bulkDelete.someFailed', { count: failed }) : undefined,
      variant: failed > 0 ? 'destructive' : undefined,
    });
  };

  const handleRetry = async (generationId: string) => {
    try {
      const result = await apiClient.retryGeneration(generationId);
      addPendingGeneration(result.id);
      queryClient.invalidateQueries({ queryKey: ['history'] });
    } catch (error) {
      toast({
        title: 'Retry failed',
        description: error instanceof Error ? error.message : 'Could not retry generation',
        variant: 'destructive',
      });
    }
  };

  const handleRegenerate = async (generationId: string) => {
    try {
      await apiClient.regenerateGeneration(generationId);
      addPendingGeneration(generationId);
      queryClient.invalidateQueries({ queryKey: ['history'] });
    } catch (error) {
      toast({
        title: 'Regenerate failed',
        description: error instanceof Error ? error.message : 'Could not regenerate',
        variant: 'destructive',
      });
    }
  };

  const handleToggleFavorite = async (generationId: string) => {
    try {
      await apiClient.toggleFavorite(generationId);
      queryClient.invalidateQueries({ queryKey: ['history'] });
    } catch (error) {
      toast({
        title: 'Failed to update favorite',
        description: error instanceof Error ? error.message : 'Unknown error',
        variant: 'destructive',
      });
    }
  };

  const handleApplyEffects = (generationId: string) => {
    const gen = allHistory.find((g) => g.id === generationId);
    const versions = gen?.versions ?? [];
    setEffectsTargetId(generationId);
    setEffectsTargetVersions(versions);
    // Default to clean/original version (no effects chain)
    const cleanVersion = versions.find((v) => !v.effects_chain || v.effects_chain.length === 0);
    setEffectsSourceVersionId(cleanVersion?.id ?? null);
    setEffectsChain([]);
    setEffectsDialogOpen(true);
  };

  const handleApplyEffectsConfirm = async () => {
    if (!effectsTargetId || effectsChain.length === 0) return;
    setApplyingEffects(true);
    try {
      const newVersion = await apiClient.applyEffectsToGeneration(effectsTargetId, {
        effects_chain: effectsChain,
        source_version_id: effectsSourceVersionId ?? undefined,
        set_as_default: true,
      });
      queryClient.invalidateQueries({ queryKey: ['history'] });

      // If the player is currently on this generation, reload with the new version audio
      if (currentAudioId === effectsTargetId) {
        const gen = allHistory.find((g) => g.id === effectsTargetId);
        if (gen) {
          const versionUrl = apiClient.getVersionAudioUrl(newVersion.id);
          setAudioWithAutoPlay(
            versionUrl,
            effectsTargetId,
            gen.profile_id,
            gen.text.substring(0, 50),
          );
        }
      }

      setEffectsDialogOpen(false);
      toast({ title: 'Effects applied', description: 'A new version has been created.' });
    } catch (error) {
      toast({
        title: 'Failed to apply effects',
        description: error instanceof Error ? error.message : 'Unknown error',
        variant: 'destructive',
      });
    } finally {
      setApplyingEffects(false);
    }
  };

  const handleSwitchVersion = async (generationId: string, versionId: string) => {
    try {
      await apiClient.setDefaultVersion(generationId, versionId);
      queryClient.invalidateQueries({ queryKey: ['history'] });
    } catch (error) {
      toast({
        title: 'Failed to switch version',
        description: error instanceof Error ? error.message : 'Unknown error',
        variant: 'destructive',
      });
    }
  };

  const handlePlayVersion = (
    generationId: string,
    versionId: string,
    text: string,
    profileId: string,
  ) => {
    const audioUrl = apiClient.getVersionAudioUrl(versionId);
    setAudioWithAutoPlay(audioUrl, generationId, profileId, text.substring(0, 50));
  };

  const handleImportConfirm = () => {
    if (selectedFile) {
      importGeneration.mutate(selectedFile, {
        onSuccess: (data) => {
          setImportDialogOpen(false);
          setSelectedFile(null);
          if (fileInputRef.current) {
            fileInputRef.current.value = '';
          }
          toast({
            title: 'Generation imported',
            description: data.message || 'Generation imported successfully',
          });
        },
        onError: (error) => {
          toast({
            title: 'Failed to import generation',
            description: error.message,
            variant: 'destructive',
          });
        },
      });
    }
  };

  if (isLoading && page === 0) {
    return (
      <div className="flex items-center justify-center h-full">
        <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
      </div>
    );
  }

  const history = allHistory;
  const hasMore = allHistory.length < total;
  const failedCount = history.filter((g) => g.status === 'failed').length;
  const selectAllShown = () =>
    setSelectedIds(new Set(history.filter((g) => !isActive(g)).map((g) => g.id)));

  const handleClearFailedConfirm = () => {
    clearFailed.mutate(undefined, {
      onSuccess: (data) => {
        setClearFailedDialogOpen(false);
        toast({
          title: 'Cleared failed generations',
          description: `${data.deleted} failed ${data.deleted === 1 ? 'generation' : 'generations'} removed.`,
        });
      },
      onError: (error) => {
        setClearFailedDialogOpen(false);
        toast({
          title: 'Failed to clear',
          description: error instanceof Error ? error.message : 'Unknown error',
          variant: 'destructive',
        });
      },
    });
  };

  return (
    <div className="flex flex-col h-full min-h-0 relative">
      {history.length === 0 ? (
        <div className="text-center py-12 px-5 border-2 border-dashed mb-5 border-muted rounded-md text-muted-foreground flex-1 flex items-center justify-center">
          {t('history.empty')}
        </div>
      ) : (
        <>
          {(() => {
            const totalCount = Math.max(total, history.length);
            const completedCount = history.filter((g) => g.status === 'completed').length;
            const activeItems = history.filter(isRunning);
            const currentItem =
              activeItems.find((g) => (g.queue_position ?? 0) === 0) ?? activeItems[0] ?? null;
            const failedItemsCount = history.filter((g) => g.status === 'failed').length;
            const remainingCount = Math.max(0, totalCount - completedCount - failedItemsCount);
            const live =
              currentItem && liveProgress?.id === currentItem.id ? liveProgress : currentItem;
            const chunksDone = live?.chunks_done ?? null;
            const chunksTotal = live?.chunks_total ?? null;
            const tokensGen = live?.tokens_generated ?? null;
            const genSec = live?.generated_seconds ?? null;
            const expSec = live?.expected_seconds ?? null;
            const hasLivePct = currentItem != null && typeof live?.progress_pct === 'number';
            const currentPct = currentItem
              ? hasLivePct
                ? Math.min(100, Math.max(0, live.progress_pct as number))
                : 0
              : completedCount > 0 && remainingCount === 0
                ? 100
                : 0;
            const currentStage = currentItem
              ? (live?.stage ?? currentItem.stage ?? currentItem.status)
              : failedItemsCount > 0 && completedCount === 0
                ? 'failed'
                : 'completed';
            const statusLabel =
              currentStage === 'loading_model'
                ? 'Loading Model'
                : currentStage === 'generating'
                  ? 'Generating'
                  : currentStage === 'failed'
                    ? 'Failed'
                    : 'Completed';
            return (
              <div className="mb-2.5 rounded-md border border-border/80 bg-card px-3.5 py-3 text-xs space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] font-semibold tracking-wider uppercase text-foreground">
                      Voice Generation
                    </span>
                    <span
                      className={cn(
                        'inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium border',
                        (statusLabel === 'Generating' || statusLabel === 'Loading Model') &&
                          'bg-accent/15 text-accent border-accent/35',
                        statusLabel === 'Completed' &&
                          'bg-emerald-500/15 text-emerald-400 border-emerald-500/30',
                        statusLabel === 'Failed' &&
                          'bg-destructive/15 text-destructive border-destructive/30',
                      )}
                    >
                      {(statusLabel === 'Generating' || statusLabel === 'Loading Model') && (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      )}
                      {statusLabel}
                    </span>
                  </div>
                  <span className="font-semibold tabular-nums text-accent">
                    {currentItem && currentStage === 'loading_model'
                      ? 'Loading…'
                      : currentItem && currentStage === 'generating'
                        ? `~${currentPct.toFixed(0)}%`
                        : `${currentPct.toFixed(0)}%`}
                  </span>
                </div>

                {/* Current audio live progress bar */}
                <div className="h-2.5 w-full rounded-full bg-muted overflow-hidden">
                  <div
                    className={cn(
                      'h-full rounded-full bg-accent transition-all duration-300 ease-out',
                      currentItem && currentStage === 'loading_model' && 'w-1/5 animate-pulse',
                    )}
                    style={
                      currentItem && currentStage === 'loading_model'
                        ? undefined
                        : { width: `${Math.min(100, Math.max(0, currentPct))}%` }
                    }
                  />
                </div>

                {/* Current file details */}
                {currentItem ? (
                  <div className="space-y-1 text-[11px] text-muted-foreground">
                    <div className="truncate">
                      Current file:{' '}
                      <strong className="text-foreground">{currentItem.profile_name}</strong> —{' '}
                      {currentItem.text}
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 tabular-nums">
                      <span>
                        Generated:{' '}
                        <strong className="text-foreground">
                          {genSec != null
                            ? `${currentStage === 'generating' ? '~' : ''}${genSec.toFixed(1)}s`
                            : '0.0s'}
                        </strong>
                        {expSec != null ? ` / ~${expSec.toFixed(1)}s est.` : ''}
                        {chunksTotal != null && chunksTotal > 0
                          ? ` · Chunk ${chunksDone ?? 0} / ${chunksTotal}`
                          : ''}
                        {tokensGen != null && tokensGen > 0 ? ` · ${tokensGen} tokens` : ''}
                      </span>
                      <span>
                        Overall batch:{' '}
                        <strong className="text-foreground">
                          {completedCount} / {totalCount} files
                        </strong>
                        {remainingCount > 0 ? ` (${remainingCount} remaining)` : ''}
                      </span>
                    </div>
                  </div>
                ) : (
                  <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px] text-muted-foreground tabular-nums">
                    <span>
                      {failedItemsCount > 0 && completedCount === 0
                        ? 'Last generation failed.'
                        : 'Ready for next voice generation.'}
                    </span>
                    <span>
                      Overall batch:{' '}
                      <strong className="text-foreground">
                        {completedCount} / {totalCount} files
                      </strong>
                    </span>
                  </div>
                )}
              </div>
            );
          })()}
          <div className="flex items-center justify-between gap-2 px-1 pb-2">
            <span className="text-xs text-muted-foreground">
              {selectMode
                ? t('history.selection.selected', { count: selectedIds.size })
                : failedCount > 0
                  ? `${failedCount} failed ${failedCount === 1 ? 'generation' : 'generations'}`
                  : null}
            </span>
            <div className="flex items-center gap-1">
              {selectMode ? (
                <>
                  <Button
                    variant="ghost"
                    size="sm"
                    className="h-7 text-xs text-muted-foreground"
                    onClick={selectAllShown}
                  >
                    {t('history.selection.selectAllShown')}
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    className="h-7 text-xs text-destructive"
                    onClick={() => setBulkDeleteOpen(true)}
                    disabled={selectedIds.size === 0 || bulkDeleting}
                  >
                    <Trash2 className="h-3 w-3 mr-1.5" />
                    {t('history.selection.deleteSelected')}
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    className="h-7 text-xs text-muted-foreground"
                    onClick={exitSelectMode}
                  >
                    {t('history.selection.done')}
                  </Button>
                </>
              ) : (
                <>
                  {failedCount > 0 && (
                    <Button
                      variant="ghost"
                      size="sm"
                      className="h-7 text-xs text-muted-foreground"
                      onClick={() => setClearFailedDialogOpen(true)}
                      disabled={clearFailed.isPending}
                    >
                      <Trash2 className="h-3 w-3 mr-1.5" />
                      {clearFailed.isPending ? 'Clearing...' : 'Clear failed'}
                    </Button>
                  )}
                  <Button
                    variant="ghost"
                    size="sm"
                    className="h-7 text-xs text-muted-foreground"
                    onClick={() => setSelectMode(true)}
                  >
                    <ListChecks className="h-3 w-3 mr-1.5" />
                    {t('history.selection.select')}
                  </Button>
                </>
              )}
            </div>
          </div>
          {isScrolled && (
            <div className="absolute top-0 left-0 right-0 h-16 bg-gradient-to-b from-background to-transparent z-10 pointer-events-none" />
          )}
          <div
            ref={scrollRef}
            className={cn(
              'flex-1 min-h-0 overflow-y-auto space-y-2 pb-4',
              isPlayerVisible && BOTTOM_SAFE_AREA_PADDING,
            )}
          >
            {history.map((gen) => {
              const isCurrentlyPlaying = currentAudioId === gen.id && isPlaying;
              const isInProgress = isRunning(gen);
              const isSelected = selectedIds.has(gen.id);
              const isSelectable = selectMode && !isActive(gen);
              const isGenerating = isInProgress;
              const isQueued = isInProgress && (gen.queue_position ?? 0) > 0;
              const isFailed = gen.status === 'failed';
              const isPlayable = !isGenerating && !isFailed;
              const hasVersions = gen.versions && gen.versions.length > 1;
              const isVersionsExpanded = expandedVersionsId === gen.id;
              const isCancelling =
                cancelGeneration.isPending && cancelGeneration.variables === gen.id;
              return (
                <div
                  key={gen.id}
                  className={cn(
                    'border rounded-md bg-card transition-colors text-left w-full',
                    isCurrentlyPlaying && 'bg-muted/70',
                    isSelected && 'border-accent',
                  )}
                >
                  {/* Main row */}
                  <div
                    role={isPlayable || isSelectable ? 'button' : undefined}
                    tabIndex={isPlayable || isSelectable ? 0 : undefined}
                    className={cn(
                      'flex items-stretch gap-4 h-26 p-3 outline-none',
                      (isPlayable || isSelectable) && 'hover:bg-muted/70 cursor-pointer rounded-md',
                      isVersionsExpanded && 'rounded-b-none',
                    )}
                    aria-pressed={isSelectable ? isSelected : undefined}
                    aria-label={
                      isSelectable
                        ? t(
                            isSelected
                              ? 'history.selection.rowLabelSelected'
                              : 'history.selection.rowLabelUnselected',
                            { name: gen.profile_name, date: formatDate(gen.created_at) },
                          )
                        : isGenerating
                          ? `Generating speech for ${gen.profile_name}...`
                          : isFailed
                            ? `Generation failed for ${gen.profile_name}`
                            : isCurrentlyPlaying
                              ? `Sample from ${gen.profile_name}, ${formatDuration(gen.duration ?? 0)}, ${formatDate(gen.created_at)}. Playing. Press Enter to restart.`
                              : `Sample from ${gen.profile_name}, ${formatDuration(gen.duration ?? 0)}, ${formatDate(gen.created_at)}. Press Enter to play.`
                    }
                    onMouseDown={(e) => {
                      if (selectMode) {
                        // Buttons (the checkbox included) and the transcript handle their own clicks.
                        const target = e.target as HTMLElement;
                        if (target.closest('button') || target.closest('textarea')) return;
                        if (isSelectable) toggleSelected(gen.id);
                        return;
                      }
                      if (!isPlayable) return;
                      const target = e.target as HTMLElement;
                      if (target.closest('textarea') || window.getSelection()?.toString()) {
                        return;
                      }
                      handlePlay(gen.id, gen.text, gen.profile_id);
                    }}
                    onKeyDown={(e) => {
                      if (selectMode) {
                        const target = e.target as HTMLElement;
                        if (target.closest('textarea') || target.closest('button')) return;
                        if (isSelectable && (e.key === 'Enter' || e.key === ' ')) {
                          e.preventDefault();
                          toggleSelected(gen.id);
                        }
                        return;
                      }
                      if (!isPlayable) return;
                      const target = e.target as HTMLElement;
                      if (target.closest('textarea') || target.closest('button')) return;
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        handlePlay(gen.id, gen.text, gen.profile_id);
                      }
                    }}
                  >
                    {selectMode && (
                      <div className="flex items-center shrink-0">
                        <Checkbox
                          checked={isSelected}
                          disabled={!isSelectable}
                          onCheckedChange={() => toggleSelected(gen.id)}
                          aria-label={t('history.selection.checkboxLabel', {
                            name: gen.profile_name,
                            date: formatDate(gen.created_at),
                          })}
                        />
                      </div>
                    )}

                    {/* Status icon */}
                    <div className="flex items-center shrink-0 w-10 justify-center overflow-hidden">
                      <AudioBars
                        mode={
                          isGenerating && !isQueued
                            ? 'generating'
                            : isCurrentlyPlaying
                              ? 'playing'
                              : 'idle'
                        }
                      />
                    </div>

                    {/* Left side - Meta information */}
                    <div className="flex flex-col gap-1 w-48 shrink-0 justify-center">
                      <div className="font-medium text-sm truncate" title={gen.profile_name}>
                        {gen.profile_name}
                      </div>
                      <div className="flex items-center gap-2 text-xs text-muted-foreground">
                        <span>{gen.language}</span>
                        <span className="truncate">
                          {formatEngineName(gen.engine, gen.model_size)}
                        </span>
                        {isFailed && <span className="text-destructive">Failed</span>}
                      </div>
                      <div className="text-xs text-muted-foreground truncate">
                        {formatDate(gen.created_at)}
                      </div>
                      <div className="text-xs text-muted-foreground truncate">
                        {isInProgress ? (
                          <span className="text-accent">
                            {gen.status === 'loading_model'
                              ? 'Loading model...'
                              : isQueued
                                ? t('history.queued', { count: gen.queue_position ?? 0 })
                                : 'Generating...'}
                          </span>
                        ) : !isFailed ? (
                          <RenderMetadata
                            duration={gen.duration ?? 0}
                            renderSeconds={gen.generation_seconds}
                            sampleRate={gen.sample_rate}
                          />
                        ) : null}
                      </div>
                    </div>

                    {/* Right side - Transcript textarea */}
                    <div className="flex-1 min-w-0 flex">
                      <Textarea
                        value={gen.text}
                        className="flex-1 resize-none text-sm text-muted-foreground select-text"
                        readOnly
                        aria-label={`Transcript for sample from ${gen.profile_name}, ${formatDuration(gen.duration ?? 0)}`}
                      />
                    </div>

                    {/* Far right - Actions */}
                    <div
                      className="shrink-0 flex flex-col justify-center items-center gap-0.5"
                      onMouseDown={(e) => e.stopPropagation()}
                      onClick={(e) => e.stopPropagation()}
                    >
                      <Button
                        variant="ghost"
                        size="icon"
                        className={cn(
                          'h-6 w-6 text-muted-foreground/50 hover:bg-muted-foreground/20 hover:text-muted-foreground',
                          gen.is_favorited && 'text-accent hover:text-accent',
                        )}
                        aria-label={gen.is_favorited ? 'Unfavorite' : 'Favorite'}
                        onClick={() => handleToggleFavorite(gen.id)}
                      >
                        <Star
                          className="h-2 w-2"
                          fill={gen.is_favorited ? 'currentColor' : 'none'}
                        />
                      </Button>
                      {hasVersions && (
                        <Button
                          variant="ghost"
                          size="icon"
                          className={cn(
                            'h-6 w-6 text-muted-foreground/50 hover:bg-muted-foreground/20 hover:text-muted-foreground',
                            isVersionsExpanded && 'text-accent hover:text-accent',
                          )}
                          aria-label="Toggle versions"
                          onClick={() => setExpandedVersionsId(isVersionsExpanded ? null : gen.id)}
                        >
                          <AudioLines className="h-2 w-2" />
                        </Button>
                      )}

                      {isFailed ? (
                        <>
                          <Button
                            variant="ghost"
                            size="icon"
                            className="h-6 w-6 text-muted-foreground/50 hover:bg-muted-foreground/20 hover:text-muted-foreground"
                            aria-label="Retry generation"
                            onClick={() => handleRetry(gen.id)}
                          >
                            <RotateCcw className="h-2 w-2" />
                          </Button>
                          <Button
                            variant="ghost"
                            size="icon"
                            className="h-6 w-6 text-muted-foreground/50 hover:bg-muted-foreground/20 hover:text-muted-foreground"
                            aria-label="Delete generation"
                            disabled={deleteGeneration.isPending}
                            onClick={() => handleDeleteClick(gen.id, gen.profile_name)}
                          >
                            <Trash2 className="h-2 w-2" />
                          </Button>
                        </>
                      ) : isGenerating ? (
                        <Button
                          variant="ghost"
                          size="icon"
                          className="h-6 w-6 text-muted-foreground/50 hover:bg-muted-foreground/20 hover:text-muted-foreground"
                          aria-label="Cancel generation"
                          disabled={isCancelling}
                          onClick={() => cancelGeneration.mutate(gen.id)}
                        >
                          {isCancelling ? (
                            <Loader2 className="h-2 w-2 animate-spin" />
                          ) : (
                            <Square className="h-2 w-2" />
                          )}
                        </Button>
                      ) : (
                        <DropdownMenu>
                          <DropdownMenuTrigger asChild>
                            <Button
                              variant="ghost"
                              size="icon"
                              className="h-6 w-6 text-muted-foreground/50 hover:bg-muted-foreground/20 hover:text-muted-foreground"
                              aria-label={t('history.actions.menu')}
                              disabled={isGenerating}
                            >
                              <MoreHorizontal className="h-2 w-2" />
                            </Button>
                          </DropdownMenuTrigger>
                          <DropdownMenuContent align="end">
                            <DropdownMenuItem
                              onClick={() => handlePlay(gen.id, gen.text, gen.profile_id)}
                            >
                              <Play className="mr-2 h-4 w-4" />
                              {t('history.actions.play')}
                            </DropdownMenuItem>
                            <DropdownMenuItem
                              onClick={() => handleDownloadAudio(gen.id, gen.text)}
                              disabled={exportGenerationAudio.isPending}
                            >
                              <Download className="mr-2 h-4 w-4" />
                              {t('history.actions.exportAudio')}
                            </DropdownMenuItem>
                            <DropdownMenuItem
                              onClick={() => handleDownloadAudio(gen.id, gen.text, 'mp3')}
                              disabled={exportGenerationAudio.isPending}
                            >
                              <Download className="mr-2 h-4 w-4" />
                              {t('history.actions.exportAudioMp3')}
                            </DropdownMenuItem>
                            <DropdownMenuItem
                              onClick={() => handleExportPackage(gen.id, gen.text)}
                              disabled={exportGeneration.isPending}
                            >
                              <FileArchive className="mr-2 h-4 w-4" />
                              {t('history.actions.exportPackage')}
                            </DropdownMenuItem>
                            <DropdownMenuItem onClick={() => handleApplyEffects(gen.id)}>
                              <Wand2 className="mr-2 h-4 w-4" />
                              {t('history.actions.applyEffects')}
                            </DropdownMenuItem>
                            <DropdownMenuItem onClick={() => handleRegenerate(gen.id)}>
                              <RotateCcw className="mr-2 h-4 w-4" />
                              {t('history.actions.regenerate')}
                            </DropdownMenuItem>
                            <DropdownMenuItem
                              onClick={() => handleDeleteClick(gen.id, gen.profile_name)}
                              disabled={deleteGeneration.isPending}
                            >
                              <Trash2 className="mr-2 h-4 w-4" />
                              {t('common.delete')}
                            </DropdownMenuItem>
                          </DropdownMenuContent>
                        </DropdownMenu>
                      )}
                    </div>
                  </div>

                  {/* Expandable versions panel */}
                  <AnimatePresence>
                    {isVersionsExpanded && gen.versions && (
                      <motion.div
                        initial={{ height: 0, opacity: 0 }}
                        animate={{ height: 'auto', opacity: 1 }}
                        exit={{ height: 0, opacity: 0 }}
                        transition={{ duration: 0.2, ease: 'easeOut' }}
                        className="overflow-hidden"
                      >
                        <div className="border-t border-border/50">
                          <div className="divide-y divide-border/40">
                            {gen.versions.map((v) => {
                              // Show source provenance when effects were applied to a non-clean version
                              const sourceVersion = v.source_version_id
                                ? gen.versions?.find((sv) => sv.id === v.source_version_id)
                                : null;
                              const showSource =
                                sourceVersion &&
                                sourceVersion.effects_chain &&
                                sourceVersion.effects_chain.length > 0;

                              return (
                                <button
                                  key={v.id}
                                  type="button"
                                  className="flex items-center gap-2 w-full h-9 px-3 text-left hover:bg-muted/50 transition-colors"
                                  onClick={() => {
                                    handlePlayVersion(gen.id, v.id, gen.text, gen.profile_id);
                                    if (!v.is_default) {
                                      handleSwitchVersion(gen.id, v.id);
                                    }
                                  }}
                                >
                                  <AudioLines className="h-3 w-3 shrink-0 text-muted-foreground" />
                                  <span className="truncate text-xs font-medium">{v.label}</span>
                                  {v.effects_chain && v.effects_chain.length > 0 && (
                                    <span className="text-[10px] text-muted-foreground truncate">
                                      {v.effects_chain.map((e) => e.type).join(' → ')}
                                    </span>
                                  )}
                                  {showSource && (
                                    <span className="text-[10px] text-muted-foreground/60 truncate">
                                      from {sourceVersion.label}
                                    </span>
                                  )}
                                  <span className="flex-1" />
                                  {v.is_default && (
                                    <span className="text-[10px] bg-accent/15 text-accent px-1.5 py-0.5 rounded-full">
                                      active
                                    </span>
                                  )}
                                </button>
                              );
                            })}
                          </div>
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              );
            })}

            {/* Load more trigger element */}
            {hasMore && (
              <div ref={loadMoreRef} className="flex items-center justify-center py-4">
                {isFetching && <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />}
              </div>
            )}

            {/* End of list indicator */}
            {!hasMore && history.length > 0 && (
              <div className="text-center py-4 text-xs text-muted-foreground">
                You've reached the end
              </div>
            )}
          </div>
        </>
      )}

      <Dialog open={deleteDialogOpen} onOpenChange={setDeleteDialogOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{t('history.deleteDialog.title')}</DialogTitle>
            <DialogDescription>
              {t('history.deleteDialog.body', { name: generationToDelete?.name })}
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => {
                setDeleteDialogOpen(false);
                setGenerationToDelete(null);
              }}
            >
              {t('common.cancel')}
            </Button>
            <Button
              variant="destructive"
              onClick={handleDeleteConfirm}
              disabled={deleteGeneration.isPending}
            >
              {deleteGeneration.isPending ? t('history.deleteDialog.deleting') : t('common.delete')}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog
        open={bulkDeleteOpen}
        onOpenChange={(open) => !bulkDeleting && setBulkDeleteOpen(open)}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{t('history.bulkDelete.title', { count: selectedIds.size })}</DialogTitle>
            <DialogDescription>{t('history.bulkDelete.body')}</DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setBulkDeleteOpen(false)}
              disabled={bulkDeleting}
            >
              {t('common.cancel')}
            </Button>
            <Button variant="destructive" onClick={handleBulkDeleteConfirm} disabled={bulkDeleting}>
              {bulkDeleting ? t('history.deleteDialog.deleting') : t('common.delete')}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog open={clearFailedDialogOpen} onOpenChange={setClearFailedDialogOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{t('history.clearFailedDialog.title')}</DialogTitle>
            <DialogDescription>
              {t('history.clearFailedDialog.body', { count: failedCount })}
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setClearFailedDialogOpen(false)}>
              {t('common.cancel')}
            </Button>
            <Button
              variant="destructive"
              onClick={handleClearFailedConfirm}
              disabled={clearFailed.isPending}
            >
              {clearFailed.isPending
                ? t('history.clearFailedDialog.clearing')
                : t('history.clearFailedDialog.clearAll')}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog open={importDialogOpen} onOpenChange={setImportDialogOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{t('history.importDialog.title')}</DialogTitle>
            <DialogDescription>
              {t('history.importDialog.body', { name: selectedFile?.name })}
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => {
                setImportDialogOpen(false);
                setSelectedFile(null);
                if (fileInputRef.current) {
                  fileInputRef.current.value = '';
                }
              }}
            >
              {t('common.cancel')}
            </Button>
            <Button
              onClick={handleImportConfirm}
              disabled={importGeneration.isPending || !selectedFile}
            >
              {importGeneration.isPending
                ? t('history.importDialog.importing')
                : t('history.importDialog.action')}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog open={effectsDialogOpen} onOpenChange={setEffectsDialogOpen}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>{t('history.effectsDialog.title')}</DialogTitle>
            <DialogDescription>{t('history.effectsDialog.body')}</DialogDescription>
          </DialogHeader>
          {effectsTargetVersions.length > 1 && (
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-muted-foreground">
                {t('history.effectsDialog.sourceLabel')}
              </label>
              <Select
                value={effectsSourceVersionId ?? ''}
                onValueChange={(val) => setEffectsSourceVersionId(val || null)}
              >
                <SelectTrigger className="h-8 text-xs">
                  <SelectValue placeholder={t('history.effectsDialog.sourcePlaceholder')} />
                </SelectTrigger>
                <SelectContent>
                  {effectsTargetVersions.map((v) => (
                    <SelectItem key={v.id} value={v.id} className="text-xs">
                      {v.label}
                      {v.effects_chain && v.effects_chain.length > 0 && (
                        <span className="text-muted-foreground ml-1.5">
                          ({v.effects_chain.map((e) => e.type).join(' + ')})
                        </span>
                      )}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          )}
          <div className="py-2 max-h-80 overflow-y-auto">
            <EffectsChainEditor value={effectsChain} onChange={setEffectsChain} />
          </div>
          <DialogFooter>
            <Button variant="outline" onClick={() => setEffectsDialogOpen(false)}>
              {t('common.cancel')}
            </Button>
            <Button
              onClick={handleApplyEffectsConfirm}
              disabled={applyingEffects || effectsChain.length === 0}
            >
              {applyingEffects
                ? t('history.effectsDialog.applying')
                : t('history.effectsDialog.apply')}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
