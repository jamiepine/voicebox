import { create } from 'zustand';
import type { DubJob, DubJobEvent } from '@/lib/api/types';

interface DubState {
  jobs: Record<string, DubJob>;
  importRequested: boolean;
  upsertJob: (event: DubJobEvent) => DubJob;
  seedJob: (job: DubJob) => void;
  setImportRequested: (requested: boolean) => void;
}

export const useDubStore = create<DubState>((set, get) => ({
  jobs: {},
  importRequested: false,
  upsertJob: (event) => {
    const { job_id, ...rest } = event;
    const previous = get().jobs[job_id];
    const defined = Object.fromEntries(
      Object.entries(rest).filter(([, value]) => value !== undefined && value !== null),
    );
    const base: Partial<DubJob> = previous ?? {
      steps: [],
      done_steps: [],
      params: {},
      progress: 0,
      kind: '',
      status: 'running',
    };
    const job = { ...base, ...defined, id: job_id } as DubJob;
    set((state) => ({ jobs: { ...state.jobs, [job_id]: job } }));
    return job;
  },
  seedJob: (job) => {
    const previous = get().jobs[job.id];
    if (previous) {
      const previousActive = previous.status === 'queued' || previous.status === 'running';
      const incomingActive = job.status === 'queued' || job.status === 'running';
      if (!previousActive && incomingActive) return;
      if (previous.status === job.status && previous.progress >= job.progress) return;
    }
    set((state) => ({ jobs: { ...state.jobs, [job.id]: { ...previous, ...job } } }));
  },
  setImportRequested: (requested) => set({ importRequested: requested }),
}));
