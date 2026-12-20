import type { HistoryResponse, VoiceProfileResponse } from '@/lib/api/types';

/**
 * Voices in the order they were last used for a take, then the rest by most
 * recently changed, capped at `limit`.
 */
export function rankRecentVoices(
  profiles: VoiceProfileResponse[],
  history: HistoryResponse[],
  limit: number,
): VoiceProfileResponse[] {
  const byId = new Map(profiles.map((profile) => [profile.id, profile]));
  const ranked: VoiceProfileResponse[] = [];
  const seen = new Set<string>();

  for (const take of history) {
    const profile = byId.get(take.profile_id);
    if (!profile || seen.has(profile.id)) continue;
    seen.add(profile.id);
    ranked.push(profile);
    if (ranked.length >= limit) return ranked;
  }

  const rest = profiles
    .filter((profile) => !seen.has(profile.id))
    .sort((a, b) => b.updated_at.localeCompare(a.updated_at));
  return [...ranked, ...rest].slice(0, limit);
}
