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
  /** Live per-chunk / per-token generation progress while active (0-100). */
  progress_pct?: number | null;
  chunks_done?: number | null;
  chunks_total?: number | null;
  tokens_generated?: number | null;
  generated_seconds?: number | null;
  expected_seconds?: number | null;
  stage?: string | null;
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

/* ─── First-run setup ─────────────────────────────────────────────────── */

export type SetupTierId = 'light' | 'balanced' | 'best';

export interface SetupStatus {
  completed: boolean;
  outcome: 'finished' | 'skipped' | 'existing_install' | null;
  completed_at: string | null;
  starter_tier: SetupTierId | null;
  starter_profile_id: string | null;
}

export interface SetupCompleteRequest {
  skipped: boolean;
  starter_tier?: SetupTierId;
  starter_profile_id?: string;
}

export type SetupProbeId = 'os' | 'ram' | 'disk' | 'cache' | 'accelerator' | 'network';

export interface SetupProbe {
  id: SetupProbeId;
  status: 'ok' | 'warn' | 'error';
  value: string | null;
  detail: Record<string, unknown>;
}

export interface SetupTierModel {
  model_name: string;
  display_name: string;
  size_mb: number;
  licence: string | null;
  commercial_use: boolean | null;
  downloaded: boolean;
}

export interface SetupTier {
  id: SetupTierId;
  models: SetupTierModel[];
  voice: {
    engine: NonNullable<GenerationRequest['engine']>;
    voice_id: string;
    name: string;
    language: LanguageCode;
    model_size: GenerationRequest['model_size'] | null;
  };
  total_mb: number;
  remaining_mb: number;
  ready: boolean;
  disabled_reason: 'disk' | 'offline' | 'unavailable' | null;
  unavailable_reason: string | null;
}

export interface SetupCheck {
  probes: SetupProbe[];
  accelerator: string | null;
  accelerator_name: string | null;
  accelerator_source: 'self_test' | 'health';
  ram_total_mb: number | null;
  disk_free_mb: number | null;
  cache_dir: string;
  online: boolean;
  tiers: SetupTier[];
  recommended_tier: SetupTierId | null;
  checked_at: string;
}

export type DubBackgroundMode = 'separate' | 'voice_only' | 'voice_over';
export type DubVoiceMode = 'clone' | 'library';
export type DubProjectStatus =
  | 'new'
  | 'empty'
  | 'preparing'
  | 'generating'
  | 'exporting'
  | 'working'
  | 'ready'
  | 'done'
  | 'needs_attention'
  | 'interrupted';
export type DubJobStatus =
  | 'queued'
  | 'running'
  | 'done'
  | 'failed'
  | 'cancelled'
  | 'interrupted';
export type DubTakeState = 'ready' | 'stale' | 'failed' | 'queued' | 'none';
export type DubFitStatus = 'fits' | 'tight' | 'overflow' | string;
export type DubLineIssue =
  | 'overflow'
  | 'tight'
  | 'translation_failed'
  | 'synthesis_failed'
  | 'missing_voice'
  | 'empty_translation'
  | 'wrong_language'
  | 'check_translation'
  | 'low_confidence';
export type DubExportFormat = 'mp4' | 'wav' | 'srt' | 'vtt' | 'txt';
export type DubTextChoice = 'target' | 'source' | 'both';

export interface DubOptions {
  background: DubBackgroundMode;
  background_level: number;
  duck_background: boolean;
  voice: DubVoiceMode;
  voice_profile_id: string | null;
  engine: string | null;
  model_size: string | null;
  whisper_model: string | null;
  speakers: number | null;
  fit_auto: boolean;
  phrase_pace: boolean;
  translation_model: '0.6B' | '1.7B' | '4B';
}

export interface DubJob {
  id: string;
  project_id: string;
  kind: string;
  language: string | null;
  status: DubJobStatus;
  stage: string | null;
  stage_label: string | null;
  progress: number;
  message: string | null;
  error: string | null;
  error_code: string | null;
  steps: string[];
  done_steps: string[];
  params: Record<string, unknown>;
  result: Record<string, unknown> | null;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface DubJobEvent extends Partial<DubJob> {
  job_id: string;
  project_id: string;
}

export interface DubMediaSummary {
  duration: number | null;
  size: number | null;
  has_video: boolean;
  width: number | null;
  height: number | null;
  video_codec: string | null;
  web_playable: boolean;
  available: string[];
}

export interface DubLanguageSummary {
  language: string;
  lines: number;
  translated: number;
  takes: Record<DubTakeState, number>;
  issues: Partial<Record<DubLineIssue, number>>;
  issue_count: number;
  mixed: boolean;
}

export interface DubSpeaker {
  id: string;
  label: string;
  name: string;
  color: string;
  voice_mode: DubVoiceMode;
  profile_id: string | null;
  clone_profile_id: string | null;
  engine: string | null;
  model_size: string | null;
  gain_db: number | null;
  reference: unknown;
}

export interface DubProject {
  id: string;
  name: string;
  source_kind: 'video' | 'audio' | 'subtitles' | string;
  source_path: string | null;
  source_missing: boolean;
  source_copied: boolean;
  source_language: string | null;
  detected_language: string | null;
  target_languages: string[];
  options: DubOptions;
  status: DubProjectStatus;
  media: DubMediaSummary;
  line_count: number;
  consent_at: string | null;
  created_at: string | null;
  updated_at: string | null;
  active_job: DubJob | null;
  last_job: DubJob | null;
}

export interface DubProjectDetail extends DubProject {
  languages: Record<string, DubLanguageSummary>;
  glossary: unknown[];
  speakers: DubSpeaker[];
  jobs: DubJob[];
  warnings: { code: string; message: string }[];
}

export interface DubSubtitleInput {
  text: string;
  role: 'source' | 'target';
  language?: string | null;
}

export interface DubProjectCreate {
  path?: string | null;
  name?: string | null;
  source_language?: string | null;
  target_languages: string[];
  options?: Partial<DubOptions>;
  copy_source?: boolean;
  subtitles?: DubSubtitleInput | null;
  subtitles_role?: 'source' | 'target';
  consent: boolean;
  auto_generate?: boolean;
}

export interface DubTranslation {
  take_state: DubTakeState;
  language: string;
  text: string;
  origin: string | null;
  budget_chars: number | null;
  status: string | null;
  error: string | null;
  flags: string[];
  suggestion: string | null;
  allow_overlap: boolean;
  generation_id: string | null;
  take_status: string | null;
  take_error: string | null;
  take_duration: number | null;
  slot_seconds: number | null;
  fit_ratio: number | null;
  fit_factor: number | null;
  fit_status: DubFitStatus | null;
}

export interface DubLine {
  id: string;
  position: number;
  start: number;
  end: number;
  speaker_id: string | null;
  source_text: string;
  words: unknown;
  locked: boolean;
  direction: string | null;
  voice_profile_id: string | null;
  flags: string[];
  translation: DubTranslation | null;
  issues: DubLineIssue[];
}

export interface DubLineEdit {
  id: string;
  source_text?: string;
  translation?: string;
  locked?: boolean;
  allow_overlap?: boolean;
  accept_suggestion?: boolean;
}

export interface DubLinesPatchResponse {
  lines: DubLine[];
  deleted: string[];
  stale: number;
}

export interface DubPlan {
  language: string;
  generate: number;
  line_ids: string[];
  reuse: number;
  issues: Partial<Record<DubLineIssue, number>>;
}

export interface DubPastePlanRow {
  line_id: string;
  position: number;
  source_text: string;
  before: string;
  after: string | null;
  matched: boolean;
  locked: boolean;
  /** Matched and not locked: Apply writes this row. */
  applies: boolean;
}

export interface DubPastePlan {
  shape: 'timed' | 'numbered' | 'plain';
  rows: DubPastePlanRow[];
  unmatched: string[];
  matched: number;
  applies: number;
  applied?: number;
}

export interface DubModelStatus {
  name: string;
  display_name: string;
  role: string;
  size_mb: number;
  licence: string;
  credit: string;
  source_url: string;
  installed: boolean;
  installing: boolean;
  progress_name: string;
}

export interface DubCapabilities {
  ffmpeg: boolean;
  speech_recognition: { ready: boolean; downloaded: string[]; default: string | null };
  speaker_detection: { ready: boolean; available: boolean };
  llm: {
    kind: 'custom' | 'builtin';
    model: string;
    ready: boolean;
    notice: string | null;
    size?: string;
    sizes?: { size: string; model: string; downloaded: boolean; size_mb: number | null }[];
  };
  separation: DubModelStatus;
  models: DubModelStatus[];
  stages: string[];
}

export interface DubExportRequest {
  language?: string | null;
  format: DubExportFormat;
  output_path?: string | null;
  overwrite?: boolean;
  include_original?: boolean;
  original_only?: boolean;
  skip_missing?: boolean;
  text?: DubTextChoice;
  speaker_prefix?: boolean;
}

export interface DubExportRecord {
  id: string;
  project_id: string;
  format: string;
  languages: string[] | null;
  path: string;
  size: number | null;
  created_at: string | null;
  url: string;
}

export interface DubExportResponse {
  export: DubExportRecord | null;
  job: DubJob | null;
}
