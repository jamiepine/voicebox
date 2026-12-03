import { create } from 'zustand';
import type { DubJob, DubJobEvent } from '@/lib/api/types';

interface DubState {
  jobs: Record<string, DubJob>;
  importRequested: boolean;
  upsertJob: (event: DubJobEvent) => DubJob;
  seedJob: (job: DubJob) => void;
  reconcileProject: (projectId: string, snapshot: DubJob[], hasActive: boolean) => void;
  setImportRequested: (requested: boolean) => void;
}

function isActive(job: DubJob): boolean {
  return job.status === 'queued' || job.status === 'running';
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
  reconcileProject: (projectId, snapshot, hasActive) => {
    const { seedJob } = get();
    for (const job of snapshot) seedJob(job);
    if (hasActive || snapshot.length === 0) return;
    // The server has no running job for this project, so any job cached as running
    // that it already knew about (created no later than its newest job) has settled
    // without us hearing the event. Newer jobs were queued after the snapshot.
    const horizon = snapshot.reduce(
      (newest, job) => ((job.created_at ?? '') > newest ? (job.created_at ?? '') : newest),
      '',
    );
    const known = new Set(snapshot.map((job) => job.id));
    const stale = Object.values(get().jobs).filter(
      (job) =>
        job.project_id === projectId &&
        !known.has(job.id) &&
        isActive(job) &&
        !!job.created_at &&
        job.created_at <= horizon,
    );
    if (stale.length === 0) return;
    set((state) => {
      const jobs = { ...state.jobs };
      for (const job of stale) delete jobs[job.id];
      return { jobs };
    });
  },
  setImportRequested: (requested) => set({ importRequested: requested }),
}));
