import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiClient } from '@/lib/api/client';
import type { GenerationExportFormat, HistoryQuery } from '@/lib/api/types';
import { toFileNameSlug } from '@/lib/utils/fileName';
import { usePlatform } from '@/platform/PlatformContext';

// Queue positions only change when a job starts, so poll while any row is waiting.
const QUEUED_REFETCH_MS = 2500;

export function useHistory(query?: HistoryQuery) {
  return useQuery({
    queryKey: ['history', query],
    queryFn: () => apiClient.listHistory(query),
    refetchInterval: (q) =>
      q.state.data?.items.some(
        (item) =>
          (item.queue_position ?? 0) > 0 ||
          item.status === 'generating' ||
          item.status === 'loading_model',
      )
        ? QUEUED_REFETCH_MS
        : false,
  });
}

export function useGenerationDetail(generationId: string) {
  return useQuery({
    queryKey: ['history', generationId],
    queryFn: () => apiClient.getGeneration(generationId),
    enabled: !!generationId,
  });
}

export function useDeleteGeneration() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (generationId: string) => apiClient.deleteGeneration(generationId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['history'] });
    },
  });
}

export function useClearFailedGenerations() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: () => apiClient.clearFailedGenerations(),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['history'] });
    },
  });
}

export function useExportGeneration() {
  const platform = usePlatform();

  return useMutation({
    mutationFn: async ({ generationId, text }: { generationId: string; text: string }) => {
      const blob = await apiClient.exportGeneration(generationId);

      // Create safe filename from text. Append a short id so exports of
      // similarly-worded generations don't collide on the same filename
      // (the first 30 chars are frequently identical).
      const safeText = toFileNameSlug(text, 30);
      const filename = `generation-${safeText}-${generationId.substring(0, 8)}.voicebox.zip`;

      await platform.filesystem.saveFile(filename, blob, [
        {
          name: 'Voicebox Generation',
          extensions: ['zip'],
        },
      ]);

      return blob;
    },
  });
}

export function useExportGenerationAudio() {
  const platform = usePlatform();

  return useMutation({
    mutationFn: async ({
      generationId,
      text,
      format = 'wav',
    }: {
      generationId: string;
      text: string;
      format?: GenerationExportFormat;
    }) => {
      const blob = await apiClient.exportGenerationAudio(generationId, format);

      // Create safe filename from text. Append a short id so exports of
      // similarly-worded generations don't collide on the same filename
      // (the first 30 chars are frequently identical).
      const safeText = toFileNameSlug(text, 30);
      const filename = `${safeText}-${generationId.substring(0, 8)}.${format}`;

      await platform.filesystem.saveFile(filename, blob, [
        {
          name: 'Audio File',
          extensions: [format],
        },
      ]);

      return blob;
    },
  });
}

export function useImportGeneration() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (file: File) => apiClient.importGeneration(file),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['history'] });
    },
  });
}
