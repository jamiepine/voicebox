import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo } from 'react';
import { apiClient } from '@/lib/api/client';
import type { DubJob, DubJobEvent, DubProject, DubProjectDetail } from '@/lib/api/types';
import { useDubStore } from '@/stores/dubStore';

const ACTIVE_JOB_STATUSES = new Set(['queued', 'running']);
const LIVE_REFRESH_MS = 4_000;

export function isDubJobActive(job: DubJob | null | undefined): boolean {
  return !!job && ACTIVE_JOB_STATUSES.has(job.status);
}

export function useDubCapabilities() {
  return useQuery({
    queryKey: ['dub', 'capabilities'],
    queryFn: () => apiClient.getDubCapabilities(),
    staleTime: 10_000,
    refetchInterval: (query) =>
      query.state.data?.models.some((model) => model.installing) ? LIVE_REFRESH_MS : false,
  });
}

export function useDubProjects() {
  return useQuery({
    queryKey: ['dub', 'projects'],
    queryFn: () => apiClient.listDubProjects(),
    select: (data) => data.projects,
    refetchInterval: (query) =>
      query.state.data?.projects.some((p) => isDubJobActive(p.active_job))
        ? LIVE_REFRESH_MS
        : false,
  });
}

export function useDubProject(projectId: string) {
  return useQuery({
    queryKey: ['dub', 'project', projectId],
    queryFn: () => apiClient.getDubProject(projectId),
    refetchInterval: (query) =>
      isDubJobActive(query.state.data?.active_job) ? LIVE_REFRESH_MS : false,
  });
}

export function useDubLines(projectId: string, language: string | null) {
  return useQuery({
    queryKey: ['dub', 'lines', projectId, language],
    queryFn: () => apiClient.getDubLines(projectId, language),
    select: (data) => data.lines,
  });
}

export function useDubPlan(projectId: string, language: string | null) {
  return useQuery({
    queryKey: ['dub', 'plan', projectId, language],
    queryFn: () => apiClient.getDubPlan(projectId, language as string),
    enabled: !!language,
  });
}

/** The newest known state of a project's running job: live events win over the last fetch. */
export function useDubActiveJob(project: DubProject | undefined): DubJob | null {
  const jobs = useDubStore((s) => s.jobs);
  const reconcileProject = useDubStore((s) => s.reconcileProject);
  const fetched = project?.active_job ?? null;
  const last = project?.last_job ?? null;
  const recent = project && 'jobs' in project ? (project as DubProjectDetail).jobs : null;

  useEffect(() => {
    if (!project) return;
    const snapshot = [...(recent ?? [])];
    for (const job of [last, fetched]) {
      if (job && !snapshot.some((known) => known.id === job.id)) snapshot.push(job);
    }
    reconcileProject(project.id, snapshot, !!fetched);
  }, [project, recent, fetched, last, reconcileProject]);

  return useMemo(() => {
    if (!project) return null;
    const live = Object.values(jobs)
      .filter((job) => job.project_id === project.id && isDubJobActive(job))
      .sort((a, b) => (a.created_at ?? '').localeCompare(b.created_at ?? ''));
    if (live.length > 0) return live[live.length - 1];
    if (fetched && jobs[fetched.id] && !isDubJobActive(jobs[fetched.id])) return null;
    return fetched;
  }, [jobs, project, fetched]);
}

/** Follow GET /dub/events and keep the dub queries fresh while jobs run. */
export function useDubEvents() {
  const queryClient = useQueryClient();
  const upsertJob = useDubStore((s) => s.upsertJob);

  useEffect(() => {
    const source = new EventSource(apiClient.getDubEventsUrl());
    let lastRefresh = 0;

    const refresh = (projectId: string) => {
      queryClient.invalidateQueries({ queryKey: ['dub', 'projects'] });
      queryClient.invalidateQueries({ queryKey: ['dub', 'project', projectId] });
      queryClient.invalidateQueries({ queryKey: ['dub', 'lines', projectId] });
      queryClient.invalidateQueries({ queryKey: ['dub', 'plan', projectId] });
    };

    source.addEventListener('job', (message) => {
      let event: DubJobEvent;
      try {
        event = JSON.parse((message as MessageEvent).data);
      } catch {
        return;
      }
      if (!event.job_id || !event.project_id) return;
      const job = upsertJob(event);
      const now = Date.now();
      if (!isDubJobActive(job)) {
        refresh(event.project_id);
        if (job.kind === 'analyze' || job.kind === 'translate' || job.kind === 'shorten') {
          queryClient.invalidateQueries({ queryKey: ['dub', 'capabilities'] });
        }
      } else if (now - lastRefresh > LIVE_REFRESH_MS) {
        lastRefresh = now;
        refresh(event.project_id);
      }
    });

    return () => source.close();
  }, [queryClient, upsertJob]);
}

/** "Generating 3 of 12" → { done: 3, total: 12 }. */
export function jobCounts(job: DubJob | null | undefined): { done: number; total: number } | null {
  const match = job?.message?.match(/(\d+)\s+of\s+(\d+)/);
  if (!match) return null;
  return { done: Number(match[1]), total: Number(match[2]) };
}

export const DUB_LANGUAGE_CODES = [
  'ar',
  'cs',
  'da',
  'de',
  'el',
  'en',
  'es',
  'fi',
  'fr',
  'he',
  'hi',
  'hu',
  'id',
  'it',
  'ja',
  'ko',
  'ms',
  'nl',
  'no',
  'pl',
  'pt',
  'pt-BR',
  'ro',
  'ru',
  'sv',
  'sw',
  'th',
  'tr',
  'uk',
  'vi',
  'zh',
] as const;

const displayNames = new Map<string, Intl.DisplayNames>();

export function dubLanguageName(code: string | null | undefined, locale: string): string {
  if (!code) return '';
  let names = displayNames.get(locale);
  if (!names) {
    try {
      names = new Intl.DisplayNames([locale, 'en'], { type: 'language' });
    } catch {
      return code;
    }
    displayNames.set(locale, names);
  }
  try {
    return names.of(code) ?? code;
  } catch {
    return code;
  }
}

export function formatTimecode(seconds: number): string {
  const total = Math.max(0, seconds);
  const mins = Math.floor(total / 60);
  const secs = total - mins * 60;
  return `${mins}:${secs.toFixed(1).padStart(4, '0')}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (!bytes) return '';
  const units = ['B', 'KB', 'MB', 'GB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value >= 10 || unit === 0 ? 0 : 1)} ${units[unit]}`;
}
