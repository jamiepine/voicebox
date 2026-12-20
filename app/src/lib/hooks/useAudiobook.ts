import { type QueryClient, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useRef, useState } from 'react';
import { create } from 'zustand';
import { apiClient } from '@/lib/api/client';
import type {
  AudiobookAudioFormat,
  AudiobookChapterDetail,
  AudiobookChapterStatus,
  AudiobookChapterUpdate,
  AudiobookChunk,
  AudiobookChunkRegenerate,
  AudiobookProjectDetail,
  AudiobookProjectStatus,
  AudiobookProjectUpdate,
  AudiobookSettings,
  AudiobookTemperatureItem,
} from '@/lib/api/types';
import { toFileNameSlug } from '@/lib/utils/fileName';
import { usePlatform } from '@/platform/PlatformContext';

/** Poll interval while a project or chapter is generating. */
export const AUDIOBOOK_POLL_MS = 1500;

const ACTIVE_PROJECT_STATUSES: AudiobookProjectStatus[] = ['queued', 'running'];
const ACTIVE_CHAPTER_STATUSES: AudiobookChapterStatus[] = ['queued', 'running'];

export const audiobookKeys = {
  all: ['audiobook'] as const,
  projects: () => ['audiobook', 'projects'] as const,
  project: (projectId: string | null) => ['audiobook', 'project', projectId] as const,
  projectPrefix: () => ['audiobook', 'project'] as const,
  chapter: (chapterId: string | null) => ['audiobook', 'chapter', chapterId] as const,
  chapterPrefix: () => ['audiobook', 'chapter'] as const,
};

export function isProjectActive(project?: AudiobookProjectDetail | null): boolean {
  if (!project) return false;
  if (ACTIVE_PROJECT_STATUSES.includes(project.status)) return true;
  return project.chapters.some((c) => ACTIVE_CHAPTER_STATUSES.includes(c.status));
}

export function isChapterActive(status?: AudiobookChapterStatus | null): boolean {
  return !!status && ACTIVE_CHAPTER_STATUSES.includes(status);
}

function storeProject(queryClient: QueryClient, project: AudiobookProjectDetail) {
  queryClient.setQueryData(audiobookKeys.project(project.id), project);
  queryClient.invalidateQueries({ queryKey: audiobookKeys.projects() });
  // Settings changes replan untouched chapters (new text and chunk ids) and
  // start/reorder change chapter state, so cached chapter details are stale.
  queryClient.invalidateQueries({ queryKey: audiobookKeys.chapterPrefix() });
}

/**
 * Client-side audio versions, bumped whenever a file is rewritten in place
 * (restitch, chunk regeneration). Used as a cache-buster so an `<audio>`
 * element reloads even when the new file has exactly the same duration.
 */
const useAudioVersionStore = create<{
  versions: Record<string, number>;
  bump: (id: string) => void;
}>((set) => ({
  versions: {},
  bump: (id) =>
    set((state) => ({ versions: { ...state.versions, [id]: (state.versions[id] ?? 0) + 1 } })),
}));

export function bumpAudiobookAudioVersion(id: string) {
  useAudioVersionStore.getState().bump(id);
}

export function useAudiobookAudioVersion(id: string): number {
  return useAudioVersionStore((state) => state.versions[id] ?? 0);
}

/**
 * Chunks whose regeneration outlived the request (the endpoint returned them
 * still `pending`). Their chapter detail is polled until they settle.
 */
const regeneratingChunkIds = new Set<string>();

function hasRegeneratingChunk(chapter?: AudiobookChapterDetail): boolean {
  if (!chapter) return false;
  let waiting = false;
  for (const chunk of chapter.chunks) {
    if (!regeneratingChunkIds.has(chunk.id)) continue;
    if (chunk.status === 'pending') waiting = true;
    else regeneratingChunkIds.delete(chunk.id);
  }
  return waiting;
}

function storeChapter(queryClient: QueryClient, chapter: AudiobookChapterDetail) {
  queryClient.setQueryData(audiobookKeys.chapter(chapter.id), chapter);
  // Chapter detail does not carry its project id; refresh every cached project.
  queryClient.invalidateQueries({ queryKey: audiobookKeys.projectPrefix() });
  queryClient.invalidateQueries({ queryKey: audiobookKeys.projects() });
}

// ── Queries ───────────────────────────────────────────────────────────

export function useAudiobookProjects() {
  return useQuery({
    queryKey: audiobookKeys.projects(),
    queryFn: () => apiClient.listAudiobookProjects(),
    refetchInterval: (query) =>
      query.state.data?.some((p) => ACTIVE_PROJECT_STATUSES.includes(p.status)) ? 5000 : false,
  });
}

export function useAudiobookProject(projectId: string | null) {
  return useQuery({
    queryKey: audiobookKeys.project(projectId),
    queryFn: () => apiClient.getAudiobookProject(projectId!),
    enabled: !!projectId,
    refetchInterval: (query) => (isProjectActive(query.state.data) ? AUDIOBOOK_POLL_MS : false),
  });
}

export function useAudiobookChapter(chapterId: string | null) {
  return useQuery({
    queryKey: audiobookKeys.chapter(chapterId),
    // Temperature edits not confirmed yet are laid over every fetch, so a poll
    // answered with pre-edit state never undoes them.
    queryFn: async () =>
      overlayUnsavedTemperatures(await apiClient.getAudiobookChapter(chapterId!)),
    enabled: !!chapterId,
    // Always reload on open: text and chunk ids change when settings replan.
    staleTime: 0,
    refetchOnMount: 'always',
    // Chapter detail carries all chunk texts, so poll it a little slower.
    refetchInterval: (query) =>
      isChapterActive(query.state.data?.status) || hasRegeneratingChunk(query.state.data)
        ? 2500
        : false,
  });
}

// ── Project mutations ─────────────────────────────────────────────────

export function useImportAudiobook() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({
      file,
      profileId,
      name,
      onUploadProgress,
      signal,
    }: {
      file: File;
      profileId?: string | null;
      name?: string;
      onUploadProgress?: (fraction: number) => void;
      signal?: AbortSignal;
    }) => apiClient.importAudiobookZip(file, { profileId, name, onUploadProgress, signal }),
    onSuccess: (project) => storeProject(queryClient, project),
  });
}

export function useUpdateAudiobookProject() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ projectId, data }: { projectId: string; data: AudiobookProjectUpdate }) =>
      apiClient.updateAudiobookProject(projectId, data),
    onSuccess: (project) => storeProject(queryClient, project),
  });
}

export function useReorderAudiobookChapters() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ projectId, chapterIds }: { projectId: string; chapterIds: string[] }) =>
      apiClient.reorderAudiobookChapters(projectId, chapterIds),
    onMutate: async ({ projectId, chapterIds }) => {
      // Optimistic reorder so the dragged row does not snap back while saving.
      await queryClient.cancelQueries({ queryKey: audiobookKeys.project(projectId) });
      const previous = queryClient.getQueryData<AudiobookProjectDetail>(
        audiobookKeys.project(projectId),
      );
      if (previous) {
        const byId = new Map(previous.chapters.map((c) => [c.id, c]));
        const reordered = chapterIds
          .map((id) => byId.get(id))
          .filter((c): c is NonNullable<typeof c> => !!c)
          .map((c, index) => ({ ...c, chapter_index: index }));
        queryClient.setQueryData<AudiobookProjectDetail>(audiobookKeys.project(projectId), {
          ...previous,
          chapters: reordered,
        });
      }
      return { previous };
    },
    onError: (_error, { projectId }, context) => {
      if (context?.previous) {
        queryClient.setQueryData(audiobookKeys.project(projectId), context.previous);
      }
    },
    onSuccess: (project) => storeProject(queryClient, project),
  });
}

export function useDeleteAudiobookProject() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (projectId: string) => apiClient.deleteAudiobookProject(projectId),
    onSuccess: (_, projectId) => {
      queryClient.removeQueries({ queryKey: audiobookKeys.project(projectId) });
      queryClient.invalidateQueries({ queryKey: audiobookKeys.projects() });
    },
  });
}

export function useStartAudiobookProject() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ projectId, chapterIds }: { projectId: string; chapterIds?: string[] }) =>
      apiClient.startAudiobookProject(projectId, chapterIds),
    onSuccess: (project) => storeProject(queryClient, project),
  });
}

export function useCancelAudiobookProject() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (projectId: string) => apiClient.cancelAudiobookProject(projectId),
    onSuccess: (project) => storeProject(queryClient, project),
  });
}

/** Bytes per Tauri IPC write when streaming the book zip to disk. */
const EXPORT_WRITE_CHUNK_BYTES = 4 * 1024 * 1024;

/** Re-chunk a byte stream into pieces of about `chunkBytes` (fewer, larger IPC writes). */
function coalesceStream(
  source: ReadableStream<Uint8Array>,
  chunkBytes: number,
): ReadableStream<Uint8Array> {
  const reader = source.getReader();
  return new ReadableStream<Uint8Array>({
    async pull(controller) {
      const parts: Uint8Array[] = [];
      let size = 0;
      while (size < chunkBytes) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value);
        size += value.byteLength;
      }
      if (size === 0) {
        controller.close();
        return;
      }
      if (parts.length === 1) {
        controller.enqueue(parts[0]);
        return;
      }
      const merged = new Uint8Array(size);
      let offset = 0;
      for (const part of parts) {
        merged.set(part, offset);
        offset += part.byteLength;
      }
      controller.enqueue(merged);
    },
    cancel(reason) {
      return reader.cancel(reason);
    },
  });
}

/**
 * Stream the book zip straight to a file picked in the save dialog. The zip
 * can be gigabytes, so it must never be buffered whole in the webview (or
 * copied over IPC in one piece, as `saveFile` does).
 */
async function streamExportToDisk(projectId: string, filename: string): Promise<string | null> {
  const { save } = await import('@tauri-apps/plugin-dialog');
  const { writeFile } = await import('@tauri-apps/plugin-fs');

  const filePath = await save({
    defaultPath: filename,
    filters: [{ name: 'Zip Archive', extensions: ['zip'] }],
  });
  if (!filePath) return null;

  const response = await apiClient.fetchAudiobookProjectExport(projectId);
  if (!response.body) throw new Error('Export returned no data');
  await writeFile(filePath, coalesceStream(response.body, EXPORT_WRITE_CHUNK_BYTES));
  return filePath;
}

export function useExportAudiobookProject() {
  const platform = usePlatform();

  return useMutation({
    mutationFn: async ({ projectId, name }: { projectId: string; name: string }) => {
      const filename = `${toFileNameSlug(name, 60) || 'audiobook'}.zip`;
      if (platform.metadata.isTauri) {
        return streamExportToDisk(projectId, filename);
      }
      // Browsers keep large Blobs disk-backed, so the regular download path is fine there.
      return platform.filesystem.saveFile(
        filename,
        () => apiClient.exportAudiobookProject(projectId),
        [{ name: 'Zip Archive', extensions: ['zip'] }],
      );
    },
  });
}

// ── Chapter mutations ─────────────────────────────────────────────────

export function useUpdateAudiobookChapter() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ chapterId, data }: { chapterId: string; data: AudiobookChapterUpdate }) =>
      apiClient.updateAudiobookChapter(chapterId, data),
    onSuccess: (chapter) => storeChapter(queryClient, chapter),
  });
}

export function useSetAudiobookChapterText() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ chapterId, cleanText }: { chapterId: string; cleanText: string }) =>
      apiClient.setAudiobookChapterText(chapterId, cleanText),
    onSuccess: (chapter) => storeChapter(queryClient, chapter),
  });
}

export function useStartAudiobookChapter() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (chapterId: string) => apiClient.startAudiobookChapter(chapterId),
    onSuccess: (chapter) => storeChapter(queryClient, chapter),
  });
}

export function useRestitchAudiobookChapter() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (chapterId: string) => apiClient.restitchAudiobookChapter(chapterId),
    onSuccess: (chapter) => {
      bumpAudiobookAudioVersion(chapter.id);
      storeChapter(queryClient, chapter);
    },
  });
}

export function useDownloadAudiobookChapter() {
  const platform = usePlatform();

  return useMutation({
    mutationFn: async ({
      chapterId,
      title,
      index,
      format = 'wav',
    }: {
      chapterId: string;
      title: string;
      index: number;
      format?: AudiobookAudioFormat;
    }) => {
      const number = String(index + 1).padStart(2, '0');
      const filename = `${number}-${toFileNameSlug(title, 60) || 'chapter'}.${format}`;
      return platform.filesystem.saveFile(
        filename,
        () => apiClient.exportAudiobookChapterAudio(chapterId, format),
        [{ name: 'Audio File', extensions: [format] }],
      );
    },
  });
}

// ── Chunk mutations ───────────────────────────────────────────────────

/**
 * Regenerate one chunk. The endpoint answers 200 even when the chunk ended
 * `failed` or is still `pending` (its wait timed out), so callers must check
 * the returned chunk's status. A `pending` chunk keeps its chapter polling.
 */
export function useRegenerateAudiobookChunk() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({
      chunkId,
      data,
    }: {
      chunkId: string;
      /** The chunk's chapter, whose stitched audio is rewritten on success. */
      chapterId: string;
      data?: AudiobookChunkRegenerate;
    }) => apiClient.regenerateAudiobookChunk(chunkId, data),
    onSuccess: (chunk, { chapterId }) => {
      // Patch the cached chapter right away so the chunk's new status shows
      // before the refetch lands.
      queryClient.setQueryData<AudiobookChapterDetail>(audiobookKeys.chapter(chapterId), (prev) =>
        prev ? { ...prev, chunks: prev.chunks.map((c) => (c.id === chunk.id ? chunk : c)) } : prev,
      );
      if (chunk.status === 'pending') {
        regeneratingChunkIds.add(chunk.id);
      } else {
        regeneratingChunkIds.delete(chunk.id);
      }
      if (chunk.status === 'done') {
        bumpAudiobookAudioVersion(chunk.id);
        bumpAudiobookAudioVersion(chapterId);
      }
      queryClient.invalidateQueries({ queryKey: audiobookKeys.chapterPrefix() });
      queryClient.invalidateQueries({ queryKey: audiobookKeys.projectPrefix() });
    },
  });
}

// ── Per-chunk temperature (expressiveness equalizer) ──────────────────

/** Qwen's own sampling temperature, used when nothing else sets one. */
export const AUDIOBOOK_MODEL_TEMPERATURE = 0.9;

/** Edits are batched and sent this long after the last change. */
export const AUDIOBOOK_TEMPERATURE_DEBOUNCE_MS = 400;

type TemperatureSettings = Pick<AudiobookSettings, 'auto_temperature' | 'temperature'>;

/** Temperature a chunk is generated with: chunk → project override → model default. */
export function chunkEffectiveTemperature(
  chunk: Pick<AudiobookChunk, 'temperature' | 'effective_temperature'>,
  settings?: Partial<TemperatureSettings> | null,
): number {
  return (
    chunk.effective_temperature ??
    chunk.temperature ??
    settings?.temperature ??
    AUDIOBOOK_MODEL_TEMPERATURE
  );
}

function isChunkDirty(
  chunk: AudiobookChunk,
  effective: number,
  settings?: Partial<TemperatureSettings> | null,
): boolean {
  if (chunk.status !== 'done') return false;
  // A pre-v2 take has no temperature_used: it was made at the project temperature, else the model default.
  const used = chunk.temperature_used ?? settings?.temperature ?? AUDIOBOOK_MODEL_TEMPERATURE;
  return Math.abs(effective - used) > 0.005;
}

/**
 * Apply temperature edits locally, mirroring the server rules, so bars move
 * immediately. `null` unlocks a chunk and returns it to its auto preset.
 */
export function applyTemperatureEdits(
  chapter: AudiobookChapterDetail,
  edits: ReadonlyMap<string, number | null>,
  settings?: Partial<TemperatureSettings> | null,
): AudiobookChapterDetail {
  if (edits.size === 0) return chapter;
  const autoOn = settings?.auto_temperature ?? true;
  let changed = false;
  const chunks = chapter.chunks.map((chunk) => {
    if (!edits.has(chunk.id)) return chunk;
    changed = true;
    const edit = edits.get(chunk.id) ?? null;
    const temperature = edit ?? (autoOn ? chunk.auto_temperature : null);
    const effective = temperature ?? settings?.temperature ?? AUDIOBOOK_MODEL_TEMPERATURE;
    return {
      ...chunk,
      temperature,
      temperature_locked: edit !== null,
      effective_temperature: effective,
      is_dirty: isChunkDirty(chunk, effective, settings),
    };
  });
  if (!changed) return chapter;
  return { ...chapter, chunks, dirty_count: chunks.filter((c) => c.is_dirty).length };
}

type UnsavedTemperatures = () => {
  edits: Map<string, number | null>;
  settings?: Partial<TemperatureSettings> | null;
};

/** Per chapter: editors with temperature edits that are pending or in flight. */
const unsavedTemperatureSources = new Map<string, Set<UnsavedTemperatures>>();

function overlayUnsavedTemperatures(chapter: AudiobookChapterDetail): AudiobookChapterDetail {
  const sources = unsavedTemperatureSources.get(chapter.id);
  if (!sources) return chapter;
  let result = chapter;
  for (const source of sources) {
    const { edits, settings } = source();
    result = applyTemperatureEdits(result, edits, settings);
  }
  return result;
}

interface TemperatureEditorOptions {
  settings?: Partial<TemperatureSettings> | null;
  onError?: (error: Error) => void;
}

/**
 * Optimistic, debounced and batched per-chunk temperature edits for one
 * chapter. `queue` updates the cached chapter right away; the edits are sent
 * together in one `PUT /temperatures` {@link AUDIOBOOK_TEMPERATURE_DEBOUNCE_MS}
 * after the last change. Requests are serialised so a later batch never lands
 * before an earlier one. Pending edits are flushed on unmount.
 */
export function useAudiobookTemperatureEditor(
  chapterId: string | null,
  { settings, onError }: TemperatureEditorOptions = {},
) {
  const queryClient = useQueryClient();
  const pendingRef = useRef(new Map<string, number | null>());
  // Sent but not answered yet: re-applied on top of every server answer.
  const inflightRef = useRef(new Map<string, number | null>());
  const timerRef = useRef<number | null>(null);
  const chainRef = useRef<Promise<void>>(Promise.resolve());
  const savingRef = useRef(0);
  const [isSaving, setIsSaving] = useState(false);
  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;

  const send = useCallback(
    async (id: string, batch: Map<string, number | null>) => {
      const key = audiobookKeys.chapter(id);
      const forget = () => {
        for (const [chunkId, value] of batch) {
          if (inflightRef.current.get(chunkId) === value) inflightRef.current.delete(chunkId);
        }
      };
      try {
        const updated = await apiClient.setAudiobookChunkTemperatures(
          id,
          [...batch].map(([chunk_id, temperature]) => ({ chunk_id, temperature })),
        );
        // A poll sent before the PUT landed would otherwise replace this answer.
        await queryClient.cancelQueries({ queryKey: key });
        forget();
        const overlay = new Map([...inflightRef.current, ...pendingRef.current]);
        queryClient.setQueryData(key, applyTemperatureEdits(updated, overlay, settingsRef.current));
        queryClient.invalidateQueries({ queryKey: audiobookKeys.projectPrefix() });
      } catch (error) {
        forget();
        queryClient.invalidateQueries({ queryKey: key });
        onErrorRef.current?.(error instanceof Error ? error : new Error(String(error)));
      }
    },
    [queryClient],
  );

  const flush = useCallback((): Promise<void> => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    const batch = pendingRef.current;
    if (!chapterId || batch.size === 0) return chainRef.current;
    pendingRef.current = new Map();
    for (const [chunkId, value] of batch) inflightRef.current.set(chunkId, value);
    savingRef.current += 1;
    setIsSaving(true);
    const id = chapterId;
    chainRef.current = chainRef.current
      .then(() => send(id, batch))
      .finally(() => {
        savingRef.current = Math.max(0, savingRef.current - 1);
        if (savingRef.current === 0) setIsSaving(false);
      });
    return chainRef.current;
  }, [chapterId, send]);

  const flushRef = useRef(flush);
  flushRef.current = flush;

  const queue = useCallback(
    async (items: AudiobookTemperatureItem[]) => {
      if (!chapterId || items.length === 0) return;
      const key = audiobookKeys.chapter(chapterId);
      const edits = new Map<string, number | null>();
      for (const item of items) {
        const value = item.temperature === null ? null : Math.round(item.temperature * 100) / 100;
        edits.set(item.chunk_id, value);
        pendingRef.current.set(item.chunk_id, value);
      }
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      timerRef.current = window.setTimeout(
        () => flushRef.current(),
        AUDIOBOOK_TEMPERATURE_DEBOUNCE_MS,
      );
      // A poll landing after the optimistic patch would undo it.
      await queryClient.cancelQueries({ queryKey: key });
      queryClient.setQueryData<AudiobookChapterDetail>(key, (prev) =>
        prev ? applyTemperatureEdits(prev, edits, settingsRef.current) : prev,
      );
    },
    [chapterId, queryClient],
  );

  // Never drop edits: send what is pending when the editor goes away.
  useEffect(
    () => () => {
      if (timerRef.current !== null) flushRef.current();
    },
    [],
  );

  // Let chapter fetches see this editor's unsaved edits (see useAudiobookChapter).
  // Declared after the flush effect so, on unmount, its cleanup chains onto
  // the final flush.
  useEffect(() => {
    if (!chapterId) return;
    const source: UnsavedTemperatures = () => ({
      edits: new Map([...inflightRef.current, ...pendingRef.current]),
      settings: settingsRef.current,
    });
    let sources = unsavedTemperatureSources.get(chapterId);
    if (!sources) {
      sources = new Set();
      unsavedTemperatureSources.set(chapterId, sources);
    }
    sources.add(source);
    return () => {
      // Keep overlaying until the last request of this editor has answered.
      chainRef.current.finally(() => {
        const current = unsavedTemperatureSources.get(chapterId);
        if (!current) return;
        current.delete(source);
        if (current.size === 0) unsavedTemperatureSources.delete(chapterId);
      });
    };
  }, [chapterId]);

  return { queue, flush, isSaving };
}

export function useAutoAudiobookTemperatures() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (chapterId: string) => apiClient.autoAudiobookChapterTemperatures(chapterId),
    onSuccess: (chapter) => storeChapter(queryClient, chapter),
  });
}

/** Unlock every edited chunk, then re-run the expressiveness pass. */
export function useResetAudiobookTemperatures() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: async ({
      chapterId,
      lockedChunkIds,
    }: {
      chapterId: string;
      lockedChunkIds: string[];
    }) => {
      if (lockedChunkIds.length > 0) {
        await apiClient.setAudiobookChunkTemperatures(
          chapterId,
          lockedChunkIds.map((chunk_id) => ({ chunk_id, temperature: null })),
        );
      }
      return apiClient.autoAudiobookChapterTemperatures(chapterId);
    },
    onSuccess: (chapter) => storeChapter(queryClient, chapter),
    onError: (_error, { chapterId }) =>
      queryClient.invalidateQueries({ queryKey: audiobookKeys.chapter(chapterId) }),
  });
}

/** Regenerate every dirty chunk of a chapter; the job restitches afterwards. */
export function useRegenerateDirtyAudiobookChunks() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (chapterId: string) => apiClient.regenerateDirtyAudiobookChunks(chapterId),
    onSuccess: (chapter) => storeChapter(queryClient, chapter),
  });
}
