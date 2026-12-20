import type { EngineCapabilities, VoiceProfileResponse } from '@/lib/api/types';
import { INSTRUCT_ENGINES } from '@/lib/constants/engines';

/** Capabilities the Models page can filter engines by. */
export type EngineCapabilityFilter = 'instruct' | 'tags' | 'cloning' | 'presets' | 'design';

export const ENGINE_CAPABILITY_FILTERS: readonly EngineCapabilityFilter[] = [
  'instruct',
  'tags',
  'cloning',
  'presets',
  'design',
];

export function isEngineCapabilityFilter(value: unknown): value is EngineCapabilityFilter {
  return (
    typeof value === 'string' && ENGINE_CAPABILITY_FILTERS.includes(value as EngineCapabilityFilter)
  );
}

/** Whether an engine has the capability a Models filter asks for. */
export function engineHas(caps: EngineCapabilities, filter: EngineCapabilityFilter): boolean {
  switch (filter) {
    case 'instruct':
      return caps.instruct;
    case 'tags':
      return caps.paralinguistic_tags.length > 0;
    case 'cloning':
      return caps.voice_types.includes('cloned');
    case 'presets':
      return caps.voice_types.includes('preset');
    case 'design':
      return caps.voice_types.includes('designed');
  }
}

/**
 * Whether the engine follows delivery instructions. Until `GET /engines`
 * answers, the app's own list stands in so the box never flashes a control.
 */
export function supportsInstruct(caps: EngineCapabilities | undefined, engine: string): boolean {
  return caps ? caps.instruct : INSTRUCT_ENGINES.has(engine);
}

/** Tags the engine performs; until the server answers, only Chatterbox Turbo does. */
export function performedTags(
  caps: EngineCapabilities | undefined,
  engine: string,
  vocabulary: readonly string[],
): ReadonlySet<string> {
  if (caps) return new Set(caps.paralinguistic_tags);
  return new Set(engine === 'chatterbox_turbo' ? vocabulary : []);
}

/** Engines whose only voices are built-in presets: they get a preset picker. */
export function isPresetOnly(caps: EngineCapabilities | undefined): boolean {
  return !!caps && caps.voice_types.length === 1 && caps.voice_types[0] === 'preset';
}

/** Languages for the engine's selected model size (TADA 1B is English-only, 3B isn't). */
export function languagesFor(
  caps: EngineCapabilities | undefined,
  modelSize: string | undefined,
): string[] | undefined {
  if (!caps || caps.models.length === 0) return undefined;
  const model =
    caps.models.find((m) => m.model_size != null && m.model_size === modelSize) ?? caps.models[0];
  return model.languages;
}

const DEFAULT_DESIGN_ENGINE = 'qwen_voice_design';

/**
 * Preset and designed voices only exist on their own engine, so they can only
 * speak that engine's languages. Cloned voices work with any engine: null.
 * Mirrors backend profiles.default_engine_for_profile.
 */
export function profileBoundEngine(
  profile: Pick<VoiceProfileResponse, 'voice_type' | 'default_engine' | 'preset_engine'>,
): string | null {
  if (profile.voice_type !== 'preset' && profile.voice_type !== 'designed') return null;
  return (
    profile.default_engine ||
    profile.preset_engine ||
    (profile.voice_type === 'designed' ? DEFAULT_DESIGN_ENGINE : 'qwen')
  );
}

/**
 * Target languages ("pt-BR" checks "pt") the voice can't speak, in the order
 * given. Empty while engine capabilities are still loading.
 */
export function languagesVoiceCannotSpeak(
  profile: Pick<VoiceProfileResponse, 'voice_type' | 'default_engine' | 'preset_engine'>,
  engines: ReadonlyMap<string, EngineCapabilities>,
  languages: readonly string[],
): string[] {
  const engine = profileBoundEngine(profile);
  if (!engine) return [];
  const caps = engines.get(engine);
  if (!caps) return engines.size === 0 ? [] : [...languages];
  const spoken = new Set(caps.models.flatMap((model) => model.languages));
  return languages.filter((code) => !spoken.has(code.split('-')[0]));
}

const TAG_IN_TEXT = /\[([a-z][a-z ]*[a-z])\]/gi;

/** Known tags in the text that this engine would read aloud instead of performing, in order. */
export function tagsReadAloud(
  text: string,
  vocabulary: readonly string[],
  performed: ReadonlySet<string>,
): string[] {
  const known = new Set(vocabulary);
  const found: string[] = [];
  for (const match of text.matchAll(TAG_IN_TEXT)) {
    const tag = match[1].toLowerCase();
    if (known.has(tag) && !performed.has(tag) && !found.includes(tag)) found.push(tag);
  }
  return found;
}

/** "24 kHz", "44.1 kHz". */
export function formatSampleRate(hz: number): string {
  const khz = hz / 1000;
  return `${Number.isInteger(khz) ? khz : khz.toFixed(1)} kHz`;
}

/** Seconds of compute per second of audio; under 1 is faster than real time. */
export function realTimeFactor(renderSeconds: number, audioSeconds: number): number | null {
  if (!(audioSeconds > 0) || !(renderSeconds >= 0)) return null;
  return renderSeconds / audioSeconds;
}

/** Length of a take: "4.2s" under a minute, "1m 23s" above. */
export function formatAudioLength(seconds: number): string {
  if (seconds < 59.95) return `${Math.max(0, seconds).toFixed(1)}s`;
  const total = Math.round(seconds);
  return `${Math.floor(total / 60)}m ${total % 60}s`;
}
