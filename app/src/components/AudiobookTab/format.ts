import type {
  AudiobookChapterSummary,
  AudiobookProjectDetail,
  AudiobookProjectSummary,
  VoiceProfileResponse,
} from '@/lib/api/types';

/** "1:02:03" for long audio, "12:34" under an hour. */
export function formatClock(seconds?: number | null): string {
  if (seconds === undefined || seconds === null || !Number.isFinite(seconds)) return '–';
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  return `${m}:${String(s).padStart(2, '0')}`;
}

/** Coarse human duration for estimates: "2h 05m", "14m", "45s". */
export function formatSpan(seconds?: number | null): string {
  if (seconds === undefined || seconds === null || !Number.isFinite(seconds)) return '–';
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m`;
  if (m > 0) return `${m}m`;
  return `${total}s`;
}

export function formatSpeed(realtimeFactor?: number | null): string | null {
  if (!realtimeFactor || !Number.isFinite(realtimeFactor) || realtimeFactor <= 0) return null;
  return `${realtimeFactor >= 10 ? realtimeFactor.toFixed(0) : realtimeFactor.toFixed(1)}×`;
}

export function chapterFraction(chapter: AudiobookChapterSummary): number {
  if (chapter.status === 'completed') return 1;
  if (!chapter.chunks_total) return 0;
  return Math.min(1, chapter.chunks_done / chapter.chunks_total);
}

/** Remaining generation time for one chapter, using the server ETA when present. */
export function chapterRemainingSeconds(
  chapter: AudiobookChapterSummary,
  realtimeFactor?: number | null,
): number | null {
  if (chapter.status === 'completed') return 0;
  if (chapter.eta_seconds !== undefined && chapter.eta_seconds !== null) {
    return chapter.eta_seconds;
  }
  if (!realtimeFactor || realtimeFactor <= 0) return null;
  const remainingAudio = chapter.est_seconds * (1 - chapterFraction(chapter));
  return remainingAudio / realtimeFactor;
}

export interface ProjectProgress {
  chunksDone: number;
  chunksTotal: number;
  chaptersDone: number;
  chaptersIncluded: number;
  fraction: number;
  estAudioSeconds: number;
  remainingSeconds: number | null;
}

export function computeProjectProgress(project: AudiobookProjectDetail): ProjectProgress {
  const included = project.chapters.filter((c) => c.include);
  let chunksDone = 0;
  let chunksTotal = 0;
  let estAudioSeconds = 0;
  let remainingSeconds: number | null = 0;

  for (const chapter of included) {
    chunksTotal += chapter.chunks_total;
    const isDone = chapter.status === 'completed';
    chunksDone += isDone
      ? chapter.chunks_total
      : Math.min(chapter.chunks_done, chapter.chunks_total);
    estAudioSeconds += isDone && chapter.duration ? chapter.duration : chapter.est_seconds;
    const remaining = chapterRemainingSeconds(chapter, project.realtime_factor);
    if (remaining === null) {
      remainingSeconds = null;
    } else if (remainingSeconds !== null) {
      remainingSeconds += remaining;
    }
  }

  return {
    chunksDone,
    chunksTotal,
    chaptersDone: included.filter((c) => c.status === 'completed').length,
    chaptersIncluded: included.length,
    fraction: chunksTotal > 0 ? chunksDone / chunksTotal : 0,
    estAudioSeconds,
    remainingSeconds,
  };
}

/** Profiles usable for voice cloning (Qwen clone path). Falls back to all profiles. */
export function cloneableProfiles(profiles?: VoiceProfileResponse[]): VoiceProfileResponse[] {
  if (!profiles) return [];
  const cloned = profiles.filter((p) => (p.voice_type ?? 'cloned') === 'cloned');
  return cloned.length > 0 ? cloned : profiles;
}

/**
 * Pick the profile to pre-select for a new project: the one used by the most
 * recently updated audiobook project, then the globally selected profile, then
 * the first available one.
 */
export function pickDefaultProfileId(
  profiles: VoiceProfileResponse[],
  projects: AudiobookProjectSummary[] | undefined,
  globalProfileId: string | null,
): string | null {
  if (profiles.length === 0) return null;
  const ids = new Set(profiles.map((p) => p.id));
  const recent = [...(projects ?? [])]
    .filter((p) => p.profile_id && ids.has(p.profile_id))
    .sort((a, b) => (a.updated_at < b.updated_at ? 1 : a.updated_at > b.updated_at ? -1 : 0));
  if (recent.length > 0 && recent[0].profile_id) return recent[0].profile_id;
  if (globalProfileId && ids.has(globalProfileId)) return globalProfileId;
  return profiles[0].id;
}
