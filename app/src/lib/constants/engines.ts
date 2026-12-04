/** Engine capability sets shared across the generation UI and its form hook. */

/**
 * Engines whose model actually honours the `instruct` field.
 *
 * Base Qwen3-TTS accepts the kwarg and silently ignores it, so it stays out.
 *
 * The members read the field differently: Qwen CustomVoice and Qwen
 * VoiceDesign take free-form prose ("speak in an angry tone"; VoiceDesign
 * layers it on top of the profile's stored design prompt), while OmniVoice
 * takes a closed vocabulary of attributes ("female, low pitch, british
 * accent") and raises on anything outside it.
 */
export const INSTRUCT_ENGINES: ReadonlySet<string> = new Set([
  'qwen_custom_voice',
  'qwen_voice_design',
  'omnivoice',
]);

/** Whether the given engine should show and forward the instruct field. */
/** The backend model_name (as in /models/status) for an engine and size. */
export function ttsModelName(engine: string | undefined, modelSize: string | undefined): string {
  switch (engine) {
    case 'luxtts':
      return 'luxtts';
    case 'chatterbox':
      return 'chatterbox-tts';
    case 'chatterbox_turbo':
      return 'chatterbox-turbo';
    case 'tada':
      return modelSize === '3B' ? 'tada-3b-ml' : 'tada-1b';
    case 'kokoro':
      return 'kokoro';
    case 'qwen_voice_design':
      return 'qwen-voice-design-1.7B';
    case 'omnivoice':
      return 'omnivoice';
    case 'zonos3':
      return 'zonos3-mini';
    case 'qwen_custom_voice':
      return `qwen-custom-voice-${modelSize === '0.6B' ? '0.6B' : '1.7B'}`;
    default:
      return `qwen-tts-${modelSize === '0.6B' ? '0.6B' : '1.7B'}`;
  }
}

export function engineSupportsInstruct(engine: string | undefined): boolean {
  return engine !== undefined && INSTRUCT_ENGINES.has(engine);
}
