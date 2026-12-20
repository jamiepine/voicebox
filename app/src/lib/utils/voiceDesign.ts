import type { DesignStartingPoint, VoiceDesignAttributes } from '@/lib/api/types';

/** The rows of the Details summary, in display order. */
export const DESIGN_DETAIL_FIELDS = ['gender', 'age', 'pitch', 'pace', 'accent'] as const;

export type DesignDetailField = (typeof DESIGN_DETAIL_FIELDS)[number];

/** The description exactly as the profile form sends it to the server. */
export function designPromptToSend(prompt: string): string {
  return prompt.trim();
}

/** The starting point whose description is the current prompt, if any. */
export function activeStartingPoint(
  prompt: string,
  points: readonly DesignStartingPoint[] | undefined,
): DesignStartingPoint | undefined {
  const sent = designPromptToSend(prompt);
  if (!sent) return undefined;
  return points?.find((point) => point.description === sent);
}

/** One summary row per field: the value read from the description, or null when it says nothing. */
export function designDetailRows(
  attributes: VoiceDesignAttributes,
): { field: DesignDetailField; value: string | null }[] {
  return DESIGN_DETAIL_FIELDS.map((field) => ({ field, value: attributes[field] }));
}
