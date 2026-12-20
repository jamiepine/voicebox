import { useCallback, useEffect, useRef, useState } from 'react';
import { apiClient } from '@/lib/api/client';
import type { ModelProgress, SetupTier } from '@/lib/api/types';
import { useServerStore } from '@/stores/serverStore';

export type StarterDownloadPhase = 'idle' | 'downloading' | 'done' | 'error';

export interface StarterDownloadState {
  phase: StarterDownloadPhase;
  tierId: SetupTier['id'] | null;
  /** Model currently receiving bytes, for the "Downloading X" line. */
  currentModel: string | null;
  bytesDone: number;
  bytesTotal: number;
  /** Bytes per second over the last few seconds, null until measurable. */
  speed: number | null;
  /** Seconds left at the current speed, null until measurable. */
  eta: number | null;
  error: string | null;
}

const MB = 1024 * 1024;
const SPEED_WINDOW_MS = 5000;
const STATUS_POLL_MS = 2000;

const IDLE: StarterDownloadState = {
  phase: 'idle',
  tierId: null,
  currentModel: null,
  bytesDone: 0,
  bytesTotal: 0,
  speed: null,
  eta: null,
  error: null,
};

interface ModelTrack {
  name: string;
  displayName: string;
  estimate: number;
  current: number;
  total: number;
  done: boolean;
}

/**
 * Download every model in a starter tier and report one aggregate progress.
 *
 * Progress comes from the per-model SSE stream; a status poll confirms
 * completion in case the stream drops its final event.
 */
export function useStarterDownload() {
  const serverUrl = useServerStore((s) => s.serverUrl);
  const [state, setState] = useState<StarterDownloadState>(IDLE);
  const tracks = useRef<ModelTrack[]>([]);
  const sources = useRef<EventSource[]>([]);
  const poll = useRef<ReturnType<typeof setInterval> | null>(null);
  const samples = useRef<Array<{ t: number; bytes: number }>>([]);
  const tierRef = useRef<SetupTier['id'] | null>(null);

  const teardown = useCallback(() => {
    for (const source of sources.current) source.close();
    sources.current = [];
    if (poll.current) clearInterval(poll.current);
    poll.current = null;
  }, []);

  useEffect(() => teardown, [teardown]);

  const publish = useCallback(() => {
    const list = tracks.current;
    const bytesTotal = list.reduce((sum, m) => sum + (m.total || m.estimate), 0);
    const bytesDone = list.reduce(
      (sum, m) => sum + (m.done ? m.total || m.estimate : m.current),
      0,
    );
    const now = Date.now();
    samples.current.push({ t: now, bytes: bytesDone });
    samples.current = samples.current.filter((s) => now - s.t <= SPEED_WINDOW_MS);
    const first = samples.current[0];
    const elapsed = (now - first.t) / 1000;
    const speed = elapsed >= 1 ? Math.max(0, (bytesDone - first.bytes) / elapsed) : null;
    const eta = speed && speed > 0 ? Math.max(0, (bytesTotal - bytesDone) / speed) : null;
    const allDone = list.length > 0 && list.every((m) => m.done);
    const active = list.find((m) => !m.done);
    setState((prev) =>
      prev.phase === 'error'
        ? prev
        : {
            phase: allDone ? 'done' : 'downloading',
            tierId: tierRef.current,
            currentModel: active?.displayName ?? null,
            bytesDone,
            bytesTotal,
            speed,
            eta,
            error: null,
          },
    );
    if (allDone) teardown();
  }, [teardown]);

  const fail = useCallback(
    (error: string) => {
      teardown();
      setState((prev) => ({ ...prev, phase: 'error', error }));
    },
    [teardown],
  );

  const start = useCallback(
    async (tier: SetupTier) => {
      teardown();
      tierRef.current = tier.id;
      samples.current = [];
      tracks.current = tier.models.map((m) => ({
        name: m.model_name,
        displayName: m.display_name,
        estimate: m.size_mb * MB,
        current: 0,
        total: 0,
        done: m.downloaded,
      }));
      setState({ ...IDLE, phase: 'downloading', tierId: tier.id });
      publish();
      if (tracks.current.every((m) => m.done)) return;

      for (const track of tracks.current.filter((m) => !m.done)) {
        const source = new EventSource(`${serverUrl}/models/progress/${track.name}`);
        source.onmessage = (event) => {
          try {
            const progress = JSON.parse(event.data) as ModelProgress;
            if (progress.status === 'error') {
              fail(progress.error || 'Download failed');
              return;
            }
            if (progress.total > 0) {
              track.total = progress.total;
              track.current = Math.min(progress.current, progress.total);
            }
            if (progress.status === 'complete') track.done = true;
            publish();
          } catch {
            // Ignore malformed events; the status poll still confirms completion.
          }
        };
        sources.current.push(source);
      }

      poll.current = setInterval(async () => {
        try {
          const [{ models }, tasks] = await Promise.all([
            apiClient.getModelStatus(),
            apiClient.getActiveTasks(),
          ]);
          for (const track of tracks.current) {
            if (models.find((m) => m.model_name === track.name)?.downloaded) track.done = true;
            const task = tasks.downloads.find((d) => d.model_name === track.name);
            if (task?.status === 'error') {
              fail(task.error || 'Download failed');
              return;
            }
          }
          publish();
        } catch {
          // Server busy; try again on the next tick.
        }
      }, STATUS_POLL_MS);

      try {
        for (const track of tracks.current.filter((m) => !m.done)) {
          await apiClient.triggerModelDownload(track.name);
        }
      } catch (e) {
        fail(e instanceof Error ? e.message : String(e));
      }
    },
    [serverUrl, publish, fail, teardown],
  );

  const cancel = useCallback(async () => {
    const pending = tracks.current.filter((m) => !m.done);
    teardown();
    setState(IDLE);
    await Promise.allSettled(pending.map((m) => apiClient.cancelDownload(m.name)));
  }, [teardown]);

  return { state, start, cancel };
}
