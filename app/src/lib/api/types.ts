// API Types matching backend Pydantic models
import type { LanguageCode } from '@/lib/constants/languages';

export type VoiceType = 'cloned' | 'preset' | 'designed';

export interface VoiceProfileCreate {
  name: string;
  description?: string;
  language: LanguageCode;
  voice_type?: VoiceType;
  preset_engine?: string;
  preset_voice_id?: string;
  design_prompt?: string;
  default_engine?: string;
  default_model_size?: string;
  /** Free-form character prompt used by compose and the `/generate` personality-rewrite path. */
  personality?: string;
}

export interface VoiceProfileResponse {
  id: string;
  name: string;
  description?: string;
  language: string;
  avatar_path?: string;
  effects_chain?: EffectConfig[];
  voice_type: VoiceType;
  preset_engine?: string;
  preset_voice_id?: string;
  design_prompt?: string;
  default_engine?: string;
  default_model_size?: string;
  personality?: string | null;
  generation_count: number;
  sample_count: number;
  created_at: string;
  updated_at: string;
}

/** Response returned by /profiles/{id}/compose. */
export interface PersonalityTextResponse {
  text: string;
  model_size: string;
}

export interface PresetVoice {
  voice_id: string;
  name: string;
  gender: 'male' | 'female';
  language: string;
}

/** What one TTS engine can do (GET /engines). */
export interface EngineCapabilities {
  engine: string;
  display_name: string;
  models: {
    model_name: string;
    display_name: string;
    /** Null for engines with a single model. */
    model_size: string | null;
    languages: string[];
  }[];
  instruct: boolean;
  instruct_style: 'prose' | 'attributes' | null;
  paralinguistic_tags: string[];
  voice_types: ('cloned' | 'preset' | 'designed')[];
  unavailable_reason: string | null;
}

/** What Voicebox reads from a voice description (backend services/voice_design.py). */
export interface VoiceDesignAttributes {
  gender: string | null;
  age: string | null;
  pitch: string | null;
  pace: string | null;
  accent: string | null;
  tone: string[];
}

export interface VoiceDescriptionReading {
  description: string;
  attributes: VoiceDesignAttributes;
  tips: string[];
}

export interface DesignStartingPoint extends VoiceDescriptionReading {
  id: string;
}

export interface ProfileSampleCreate {
  reference_text: string;
}

export interface ProfileSampleResponse {
  id: string;
  profile_id: string;
  audio_path: string;
  reference_text: string;
}

export interface EffectConfig {
  type: string;
  enabled: boolean;
  params: Record<string, number>;
}

export interface GenerationRequest {
  profile_id: string;
  text: string;
  language: LanguageCode;
  seed?: number;
  model_size?: '1.7B' | '0.6B' | '1B' | '3B';
  engine?:
    | 'qwen'
    | 'qwen_custom_voice'
    | 'qwen_voice_design'
    | 'luxtts'
    | 'chatterbox'
    | 'chatterbox_turbo'
    | 'tada'
    | 'kokoro'
    | 'omnivoice'
    | 'zonos3';
  instruct?: string;
  /** When true and the profile has a personality prompt, input text is rewritten in-character before TTS. */
  personality?: boolean;
  max_chunk_chars?: number;
  crossfade_ms?: number;
  normalize?: boolean;
  effects_chain?: EffectConfig[];
  /** Return 409 instead of downloading a missing model. The app always sets it. */
  require_downloaded?: boolean;
}

export interface GenerationVersionResponse {
  id: string;
  generation_id: string;
  label: string;
  audio_path: string;
  effects_chain?: EffectConfig[];
  source_version_id?: string;
  is_default: boolean;
  created_at: string;
}

export interface GenerationResponse {
  id: string;
  profile_id: string;
  text: string;
  language: string;
  audio_path?: string;
  duration?: number;
  seed?: number;
  instruct?: string;
  engine?: string;
  model_size?: string;
  status: 'loading_model' | 'generating' | 'completed' | 'failed';
  error?: string;
  is_favorited?: boolean;
  created_at: string;
  versions?: GenerationVersionResponse[];
  active_version_id?: string;
  /** How long the last successful run took, in seconds (includes model loading). */
  generation_seconds?: number | null;
  /** Jobs ahead of this one in the generation queue; 0 while running. */
  queue_position?: number | null;
  /** Sample rate of the rendered audio in Hz. */
  sample_rate?: number | null;
}

export interface HistoryQuery {
  profile_id?: string;
  search?: string;
  limit?: number;
  offset?: number;
}

export interface HistoryResponse extends GenerationResponse {
  profile_name: string;
  versions?: GenerationVersionResponse[];
  active_version_id?: string;
}

export interface HistoryListResponse {
  items: HistoryResponse[];
  total: number;
}

export type WhisperModelSize = 'base' | 'small' | 'medium' | 'large' | 'turbo';

/** Every speech-to-text model id: a Whisper size or Parakeet. */
export type SttModel = WhisperModelSize | 'parakeet-v3';

export type Qwen3ModelSize = '0.6B' | '1.7B' | '4B';

export type CaptureSource = 'dictation' | 'recording' | 'file';

/**
 * Snapshot of the accessibility-focused UI element at chord-start. Emitted
 * from Rust as part of the ``dictate:start`` payload so the frontend can
 * pass it back to ``paste_final_text`` once the final text is ready.
 */
export interface FocusSnapshot {
  pid: number;
  bundle_id: string | null;
  role: string | null;
}

export interface RefinementFlags {
  smart_cleanup: boolean;
  self_correction: boolean;
  preserve_technical: boolean;
}

export interface CaptureResponse {
  id: string;
  audio_path: string;
  source: CaptureSource;
  language?: string | null;
  duration_ms?: number | null;
  transcript_raw: string;
  transcript_refined?: string | null;
  stt_model?: string | null;
  llm_model?: string | null;
  refinement_flags?: RefinementFlags | null;
  has_timestamps?: boolean;
  created_at: string;
}

export interface CaptureListResponse {
  items: CaptureResponse[];
  total: number;
}

/**
 * Response of ``POST /captures``. Adds ``auto_refine`` and ``allow_auto_paste``
 * — the server's current settings captured at request time — so the client
 * can decide whether to chain a refine call and whether to fire the
 * synthetic-paste pipeline without relying on its own (possibly stale) copy
 * of capture_settings.
 */
export interface CaptureCreateResponse extends CaptureResponse {
  auto_refine: boolean;
  allow_auto_paste: boolean;
}

export interface CaptureRefineRequest {
  flags?: RefinementFlags;
  model_size?: Qwen3ModelSize;
}

export interface CaptureRetranscribeRequest {
  model?: SttModel;
  language?: LanguageCode;
}

export interface CaptureSettings {
  stt_model: SttModel;
  language: string;
  auto_refine: boolean;
  llm_model: Qwen3ModelSize;
  smart_cleanup: boolean;
  self_correction: boolean;
  preserve_technical: boolean;
  allow_auto_paste: boolean;
  default_playback_voice_id: string | null;
  /** Whether the global keyboard hotkey is armed. Off by default — turning
   *  this on triggers the macOS Input Monitoring TCC prompt. */
  hotkey_enabled: boolean;
  /** keytap key names. Defaults are platform-specific right-hand modifiers. */
  chord_push_to_talk_keys: string[];
  /** keytap key names. Toggle adds Space to the platform-specific PTT chord. */
  chord_toggle_to_talk_keys: string[];
  /**
   * Optional OpenAI-compatible endpoint that overrides the built-in Qwen3
   * LLM for refinement / personality rewriting. When set, backend calls hit
   * `POST {custom_llm_endpoint}/chat/completions` with the model named by
   * ``custom_llm_model``; leaving it null keeps the on-device Qwen path.
   */
  custom_llm_endpoint: string | null;
  custom_llm_model: string | null;
  /**
   * Whether a custom LLM API key is currently stored on the server. The raw
   * key value never rides the response — this flag replaces it — so the
   * settings UI can show a "Configured" indicator without letting the
   * frontend rehydrate the secret into state or leak it to a browser cache.
   * Writes still go through ``CaptureSettingsUpdate.custom_llm_api_key``.
   */
  custom_llm_api_key_configured: boolean;
}

export type CaptureSettingsUpdate = Partial<
  Omit<CaptureSettings, 'custom_llm_api_key_configured'>
> & {
  /** Write-only: setting this to a non-empty string stores it, ``null`` clears it. */
  custom_llm_api_key?: string | null;
};

/**
 * One row in the dictation readiness checklist. ``model_name`` is the
 * canonical id understood by ``POST /models/download`` so the UI can wire a
 * one-click "Download" button without a second lookup.
 */
export interface ModelReadiness {
  ready: boolean;
  model_name: string;
  display_name: string;
  size: string;
  size_mb?: number | null;
}

/** Backend half of the dictation readiness check. The frontend combines this
 *  with TCC permission state into the full checklist used by useDictationReadiness. */
export interface CaptureReadinessResponse {
  stt: ModelReadiness;
  llm: ModelReadiness;
}

export interface GenerationSettings {
  max_chunk_chars: number;
  crossfade_ms: number;
  normalize_audio: boolean;
  autoplay_on_generate: boolean;
  device_preference?: DevicePreference;
}

export type DevicePreference = 'auto' | 'cpu' | 'cuda' | 'xpu' | 'directml' | 'mps' | 'mlx';

export type GenerationSettingsUpdate = Partial<GenerationSettings>;

export interface TranscriptionRequest {
  language?: LanguageCode;
  model?: SttModel;
}

export interface TranscriptWord {
  word: string;
  start: number;
  end: number;
  probability?: number | null;
}

export interface TranscriptSegment {
  id: number;
  start: number;
  end: number;
  text: string;
  words?: TranscriptWord[] | null;
}

export interface TranscriptionResponse {
  text: string;
  duration: number;
  language?: string | null;
  segments?: TranscriptSegment[] | null;
}

export type TranscriptFileFormat = 'srt' | 'vtt' | 'txt';

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_downloaded?: boolean;
  model_size?: string;
  gpu_available: boolean;
  gpu_type?: string;
  vram_used_mb?: number;
  backend_type?: string;
  backend_variant?: string; // "cpu", "cuda", or "rocm"
  supports_rocm?: boolean; // AMD GPU on Windows or Linux (/dev/kfd) — the ROCm backend is applicable
  cloud_enabled?: boolean; // VOICEBOX_CLOUD_ENABLED on the backend — show the Cloud section
  accelerator?: AcceleratorReport;
}

export interface AcceleratorWarning {
  code: string;
  message: string;
}

export interface AcceleratorSelfTest {
  kind: string;
  device: string;
  name?: string | null;
  status: 'pending' | 'passed' | 'failed';
  reason_code?: string | null;
  reason?: string | null;
  suggested_fix?: string | null;
  duration_ms?: number | null;
  details: Record<string, unknown>;
  warnings: AcceleratorWarning[];
}

export type CapabilityId = 'speech' | 'dictation' | 'transcription' | 'writing_help';
export type CapabilityState =
  | 'ready'
  | 'not_downloaded'
  | 'downloading'
  | 'loading'
  | 'needs_setup'
  | 'error';

// One row of GET /system/readiness (schema_version 1).
export interface CapabilityReadiness {
  id: CapabilityId;
  label: string;
  state: CapabilityState;
  engine?: string | null;
  model_name?: string | null;
  display_name?: string | null;
  size_mb?: number | null;
  progress?: number | null;
  remote: boolean;
  reason?: string | null;
  fix?: 'download' | 'retry' | 'choose_another' | null;
}

export interface ReadinessResponse {
  schema_version: number;
  capabilities: CapabilityReadiness[];
  accelerator: {
    selected: string;
    status: string;
    fallback_to_cpu: boolean;
    reason?: string | null;
    suggested_fix?: string | null;
  };
}

// GPU self-test outcome from /health and /system/accelerator.
export interface AcceleratorReport {
  available: { kind: string; device: string; name?: string | null }[];
  preference: DevicePreference;
  preference_source: 'default' | 'settings' | 'env' | 'force_cpu_env';
  selected: string;
  selected_name?: string | null;
  fallback_to_cpu: boolean;
  status: 'not_run' | 'pending' | 'passed' | 'failed' | 'skipped';
  reason_code?: string | null;
  reason?: string | null;
  suggested_fix?: string | null;
  warnings: AcceleratorWarning[];
  self_tests: AcceleratorSelfTest[];
  checked_at?: string | null;
}

export interface CudaDownloadProgress {
  model_name: string;
  current: number;
  total: number;
  progress: number;
  filename?: string;
  status: 'downloading' | 'extracting' | 'complete' | 'error';
  timestamp: string;
  error?: string;
}

export interface CudaStatus {
  available: boolean; // CUDA binary exists on disk
  active: boolean; // Currently running the CUDA binary
  binary_path: string | null;
  cuda_libs_version: string | null;
  download_supported: boolean; // Platform has a matching release asset
  unsupported_reason: string | null;
  downloading: boolean; // Download in progress
  download_progress?: CudaDownloadProgress;
}

export interface RocmDownloadProgress {
  model_name: string;
  current: number;
  total: number;
  progress: number;
  filename?: string;
  status: 'downloading' | 'extracting' | 'complete' | 'error';
  timestamp: string;
  error?: string;
}

export interface RocmStatus {
  available: boolean; // ROCm binary exists on disk
  active: boolean; // Currently running the ROCm binary
  binary_path?: string;
  rocm_libs_version?: string;
  downloading: boolean; // Download in progress
  download_progress?: RocmDownloadProgress;
}

export interface ModelProgress {
  model_name: string;
  current: number;
  total: number;
  progress: number;
  filename?: string;
  status: 'downloading' | 'extracting' | 'complete' | 'error';
  timestamp: string;
  error?: string;
}

export interface ModelStatus {
  model_name: string;
  display_name: string;
  hf_repo_id?: string; // HuggingFace repository ID
  licence?: string; // Weights licence, e.g. "Apache-2.0"
  commercial_use?: boolean; // Whether the licence permits commercial use
  downloaded: boolean;
  downloading: boolean; // True if download is in progress
  size_mb?: number;
  loaded: boolean;
  engine?: string;
  available?: boolean;
  unavailable_reason?: string;
}

export interface HuggingFaceModelInfo {
  id: string;
  author: string;
  lastModified: string;
  pipeline_tag?: string;
  library_name?: string;
  downloads: number;
  likes: number;
  tags: string[];
  cardData?: {
    license?: string;
    language?: string[];
    pipeline_tag?: string;
  };
}

export interface ModelStatusListResponse {
  models: ModelStatus[];
}

export interface ModelDownloadRequest {
  model_name: string;
}

export interface ActiveDownloadTask {
  model_name: string;
  status: string;
  started_at: string;
  error?: string;
  progress?: number; // 0-100 percentage
  current?: number; // bytes downloaded
  total?: number; // total bytes
  filename?: string; // current file being downloaded
}

export interface ActiveGenerationTask {
  task_id: string;
  profile_id: string;
  text_preview: string;
  started_at: string;
}

export interface ActiveTasksResponse {
  downloads: ActiveDownloadTask[];
  generations: ActiveGenerationTask[];
}

export interface StoryCreate {
  name: string;
  description?: string;
}

export interface StoryResponse {
  id: string;
  name: string;
  description?: string;
  created_at: string;
  updated_at: string;
  item_count: number;
}

export type GenerationExportFormat = 'wav' | 'mp3';
export type StoryExportFormat = 'wav' | 'mp3' | 'm4b';

export interface StoryItemDetail {
  id: string;
  story_id: string;
  generation_id: string;
  version_id?: string;
  start_time_ms: number;
  track: number;
  trim_start_ms: number;
  trim_end_ms: number;
  created_at: string;
  profile_id: string;
  profile_name: string;
  text: string;
  language: string;
  audio_path: string;
  duration: number;
  seed?: number;
  instruct?: string;
  engine?: string;
  volume: number;
  generation_created_at: string;
  versions?: GenerationVersionResponse[];
  active_version_id?: string;
}

export interface StoryItemVolumeUpdate {
  volume: number;
}

export interface StoryItemVersionUpdate {
  version_id: string | null;
}

export interface StoryDetailResponse {
  id: string;
  name: string;
  description?: string;
  created_at: string;
  updated_at: string;
  items: StoryItemDetail[];
}

export interface StoryItemCreate {
  generation_id: string;
  start_time_ms?: number;
  track?: number;
}

export interface StoryItemUpdateTime {
  generation_id: string;
  start_time_ms: number;
}

export interface StoryItemBatchUpdate {
  updates: StoryItemUpdateTime[];
}

export interface StoryItemReorder {
  generation_ids: string[];
}

export interface StoryItemMove {
  start_time_ms: number;
  track: number;
}

export interface StoryItemTrim {
  trim_start_ms: number;
  trim_end_ms: number;
}

export interface StoryItemSplit {
  split_time_ms: number;
}

// Effects

export interface EffectPresetResponse {
  id: string;
  name: string;
  description?: string;
  effects_chain: EffectConfig[];
  is_builtin: boolean;
  created_at: string;
}

export interface EffectPresetCreate {
  name: string;
  description?: string;
  effects_chain: EffectConfig[];
}

export interface EffectPresetUpdate {
  name?: string;
  description?: string;
  effects_chain?: EffectConfig[];
}

export interface AvailableEffectParam {
  default: number;
  min: number;
  max: number;
  step: number;
  description: string;
}

export interface AvailableEffect {
  type: string;
  label: string;
  description: string;
  params: Record<string, AvailableEffectParam>;
}

export interface AvailableEffectsResponse {
  effects: AvailableEffect[];
}

export interface ApplyEffectsRequest {
  effects_chain: EffectConfig[];
  source_version_id?: string;
  label?: string;
  set_as_default?: boolean;
}

/* ─── MCP ─────────────────────────────────────────────────────────────── */

export interface MCPClientBinding {
  client_id: string;
  label: string | null;
  profile_id: string | null;
  default_engine: string | null;
  default_personality: boolean;
  last_seen_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface MCPClientBindingUpsert {
  client_id: string;
  label?: string | null;
  profile_id?: string | null;
  default_engine?: string | null;
  default_personality?: boolean;
}

export interface MCPClientBindingListResponse {
  items: MCPClientBinding[];
}

/* ─── Cloud (backup & sync) ───────────────────────────────────────────── */

export interface CloudLoginStartResponse {
  authorize_url: string;
}

export interface CloudStatus {
  connected: boolean;
  device_name: string | null;
  account_user_id: string | null;
  key_prefix: string | null;
  connected_at: string | null;
  dashboard_url: string;
}

/* ─── Audiobook (long-form chapter generation from script zips) ───────── */

export type AudiobookProjectStatus =
  | 'draft'
  | 'queued'
  | 'running'
  | 'paused'
  | 'completed'
  | 'failed';

export type AudiobookChapterStatus =
  | 'pending'
  | 'queued'
  | 'running'
  | 'paused'
  | 'interrupted'
  | 'completed'
  | 'failed';

export type AudiobookChunkStatus = 'pending' | 'done' | 'failed';

export type AudiobookChunkKind = 'heading' | 'body';

export type AudiobookStutterStyle = 'drop' | 'comma' | 'ellipsis' | 'keep';

export type AudiobookOutputFormat = 'wav' | 'mp3' | 'both';

export interface AudiobookSettings {
  target_chars: number;
  min_chars: number;
  max_chars: number;
  sentence_gap_ms: number;
  paragraph_gap_ms: number;
  heading_gap_ms: number;
  stutter_style: AudiobookStutterStyle;
  expand_numbers: boolean;
  expand_abbreviations: boolean;
  split_fused_headings: boolean;
  lexicon: Record<string, string>;
  /** Sampling overrides — null means "use the model default". */
  temperature: number | null;
  top_p: number | null;
  top_k: number | null;
  repetition_penalty: number | null;
  batch_size: number;
  max_retries: number;
  validate_duration: boolean;
  target_lufs: number;
  apply_profile_effects: boolean;
  output_format: AudiobookOutputFormat;
  /** Silence inserted before the corrected word of a stutter; 0 = off. */
  stutter_pause_ms: number;
  /** Run the expressiveness pass (per-chunk temperature presets) at import/replan. */
  auto_temperature: boolean;
  temperature_base: number;
  /** Scales every chunk's deviation from the base (0 = flat, 2 = double). */
  expressiveness: number;
  temperature_min: number;
  temperature_max: number;
  /** Transcribe each new chunk with Whisper and retry it above `max_wer`. */
  verify_with_whisper: boolean;
  max_wer: number;
}

export interface AudiobookProjectUpdate {
  name?: string;
  profile_id?: string;
  /** Empty string clears the reference sample (use all profile samples). */
  ref_sample_id?: string;
  engine?: string;
  model_size?: string;
  language?: string;
  seed?: number;
  settings?: Partial<AudiobookSettings>;
}

/** What follows a chunk; the stitcher turns it into a pause from the current gap settings. */
export type AudiobookChunkBoundary = 'sentence' | 'paragraph' | 'heading' | 'end';

export interface AudiobookChunk {
  id: string;
  chunk_index: number;
  text: string;
  kind: AudiobookChunkKind;
  pause_after_ms: number;
  seed: number | null;
  status: AudiobookChunkStatus;
  attempts: number;
  duration?: number | null;
  error?: string | null;
  has_audio: boolean;
  boundary: AudiobookChunkBoundary | null;
  /** Per-chunk temperature (auto preset or user value); null = settings/model default. */
  temperature: number | null;
  /** Value proposed by the expressiveness pass. */
  auto_temperature: number | null;
  /** True once the user edited the value (auto passes leave it alone). */
  temperature_locked: boolean;
  temperature_note: string | null;
  /** Temperature the stored take was generated with (null for pre-v2 takes = 0.9). */
  temperature_used: number | null;
  /** chunk.temperature → settings.temperature → model default. */
  effective_temperature: number | null;
  /** Done, but generated with a different temperature than the current one. */
  is_dirty: boolean;
  /** Whisper word error rate of the stored take (0-1). */
  wer: number | null;
  transcript: string | null;
  /** Stutters found in the chunk text. */
  stutter_count: number;
  /** Stutter pauses located in the audio (null = not analysed yet). */
  stutter_cuts_count: number | null;
  /** Start of this chunk in the stitched chapter file, in seconds. */
  offset_seconds: number | null;
}

export interface AudiobookChange {
  rule: string;
  before: string;
  after: string;
  paragraph: number;
}

export interface AudiobookChapterSummary {
  id: string;
  chapter_index: number;
  include: boolean;
  title: string;
  words: number;
  chunks_total: number;
  chunks_done: number;
  status: AudiobookChapterStatus;
  duration?: number | null;
  error?: string | null;
  has_audio: boolean;
  warnings_count: number;
  changes_count: number;
  est_seconds: number;
  gen_seconds?: number | null;
  eta_seconds?: number | null;
  /** Done chunks whose temperature changed since they were generated. */
  dirty_count: number;
  /** Mean Whisper WER over chunks that were verified. */
  avg_wer: number | null;
}

export interface AudiobookChapterDetail extends AudiobookChapterSummary {
  raw_text: string;
  clean_text: string;
  changes: AudiobookChange[];
  warnings: string[];
  chunks: AudiobookChunk[];
}

export interface AudiobookProjectSummary {
  id: string;
  name: string;
  profile_id: string | null;
  profile_name?: string | null;
  status: AudiobookProjectStatus;
  chapters_total: number;
  chapters_done: number;
  created_at: string;
  updated_at: string;
}

export interface AudiobookProjectDetail extends AudiobookProjectSummary {
  ref_sample_id?: string | null;
  engine: string;
  model_size: string;
  language: string;
  seed: number;
  settings: AudiobookSettings;
  source_filename?: string | null;
  chapters: AudiobookChapterSummary[];
  current_chapter_id?: string | null;
  current_chunk_index?: number | null;
  /** Measured audio seconds per generation second (e.g. 1.3 = 1.3× realtime). */
  realtime_factor?: number | null;
  import_warnings: string[];
}

export interface AudiobookChapterUpdate {
  title?: string;
  include?: boolean;
}

export interface AudiobookChunkRegenerate {
  text?: string;
  seed?: number;
}

export interface AudiobookTemperatureItem {
  chunk_id: string;
  /** null unlocks the chunk and returns it to its auto preset. */
  temperature: number | null;
}

export interface AudiobookTemperaturesUpdate {
  items: AudiobookTemperatureItem[];
}

export type AudiobookAudioFormat = 'wav' | 'mp3';
