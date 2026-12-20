import type { LanguageCode } from '@/lib/constants/languages';
import { useServerStore } from '@/stores/serverStore';
import type {
  ActiveTasksResponse,
  ApplyEffectsRequest,
  AvailableEffectsResponse,
  CudaStatus,
  DesignStartingPoint,
  EffectConfig,
  EffectPresetCreate,
  EffectPresetResponse,
  EngineCapabilities,
  GenerationExportFormat,
  GenerationRequest,
  GenerationResponse,
  GenerationVersionResponse,
  HealthResponse,
  HistoryListResponse,
  HistoryQuery,
  HistoryResponse,
  ModelDownloadRequest,
  ModelStatusListResponse,
  ReadinessResponse,
  PresetVoice,
  PersonalityTextResponse,
  ProfileSampleResponse,
  RocmStatus,
  SetupCheck,
  SetupCompleteRequest,
  SetupStatus,
  SetupTierId,
  StoryCreate,
  StoryDetailResponse,
  StoryItemBatchUpdate,
  StoryItemCreate,
  StoryExportFormat,
  StoryItemDetail,
  StoryItemMove,
  StoryItemReorder,
  StoryItemSplit,
  StoryItemTrim,
  StoryItemVersionUpdate,
  StoryItemVolumeUpdate,
  StoryResponse,
  TranscriptFileFormat,
  TranscriptionResponse,
  VoiceDescriptionReading,
  VoiceProfileCreate,
  VoiceProfileResponse,
  SttModel,
  CaptureListResponse,
  CaptureResponse,
  CaptureCreateResponse,
  CaptureReadinessResponse,
  CaptureRefineRequest,
  CaptureRetranscribeRequest,
  CaptureSettings,
  CaptureSettingsUpdate,
  CaptureSource,
  GenerationSettings,
  GenerationSettingsUpdate,
  MCPClientBinding,
  MCPClientBindingListResponse,
  MCPClientBindingUpsert,
  CloudLoginStartResponse,
  CloudStatus,
  AudiobookAudioFormat,
  AudiobookChapterDetail,
  AudiobookChapterUpdate,
  AudiobookChunk,
  AudiobookChunkRegenerate,
  AudiobookProjectDetail,
  AudiobookProjectSummary,
  AudiobookProjectUpdate,
  AudiobookTemperatureItem,
} from './types';

function formatErrorDetail(detail: unknown, fallback: string): string {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((e: Record<string, unknown>) => e.msg || e.message || JSON.stringify(e))
      .join('; ');
  }
  if (detail && typeof detail === 'object') {
    const obj = detail as Record<string, unknown>;
    if (typeof obj.message === 'string') return obj.message;
    return JSON.stringify(detail);
  }
  return fallback;
}

class ApiClient {
  private getBaseUrl(): string {
    const serverUrl = useServerStore.getState().serverUrl;
    return serverUrl;
  }

  private async request<T>(endpoint: string, options?: RequestInit): Promise<T> {
    const url = `${this.getBaseUrl()}${endpoint}`;
    const response = await fetch(url, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...options?.headers,
      },
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.json();
  }

  // Health
  async getHealth(): Promise<HealthResponse> {
    return this.request<HealthResponse>('/health');
  }

  // First-run setup
  async getSetupStatus(): Promise<SetupStatus> {
    return this.request<SetupStatus>('/setup/status');
  }

  async getSetupCheck(refresh = false): Promise<SetupCheck> {
    return this.request<SetupCheck>(`/setup/check${refresh ? '?refresh=true' : ''}`);
  }

  async createStarterProfile(tier: SetupTierId): Promise<VoiceProfileResponse> {
    return this.request<VoiceProfileResponse>('/setup/starter-profile', {
      method: 'POST',
      body: JSON.stringify({ tier }),
    });
  }

  async completeSetup(data: SetupCompleteRequest): Promise<SetupStatus> {
    return this.request<SetupStatus>('/setup/complete', {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }

  // Profiles
  async createProfile(data: VoiceProfileCreate): Promise<VoiceProfileResponse> {
    return this.request<VoiceProfileResponse>('/profiles', {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }

  async listProfiles(): Promise<VoiceProfileResponse[]> {
    return this.request<VoiceProfileResponse[]>('/profiles');
  }

  async getProfile(profileId: string): Promise<VoiceProfileResponse> {
    return this.request<VoiceProfileResponse>(`/profiles/${profileId}`);
  }

  async listPresetVoices(engine: string): Promise<{ engine: string; voices: PresetVoice[] }> {
    return this.request<{ engine: string; voices: PresetVoice[] }>(`/profiles/presets/${engine}`);
  }

  async listEngines(): Promise<{ engines: EngineCapabilities[] }> {
    return this.request<{ engines: EngineCapabilities[] }>('/engines');
  }

  async listDesignStartingPoints(): Promise<{ starting_points: DesignStartingPoint[] }> {
    return this.request<{ starting_points: DesignStartingPoint[] }>(
      '/profiles/design/starting-points',
    );
  }

  async describeVoice(description: string): Promise<VoiceDescriptionReading> {
    return this.request<VoiceDescriptionReading>('/profiles/design/describe', {
      method: 'POST',
      body: JSON.stringify({ description }),
    });
  }

  async updateProfile(profileId: string, data: VoiceProfileCreate): Promise<VoiceProfileResponse> {
    return this.request<VoiceProfileResponse>(`/profiles/${profileId}`, {
      method: 'PUT',
      body: JSON.stringify(data),
    });
  }

  async deleteProfile(profileId: string): Promise<void> {
    await this.request<void>(`/profiles/${profileId}`, {
      method: 'DELETE',
    });
  }

  // ── Personality-driven text generation ─────────────────────────────
  // Compose produces a fresh in-character utterance the UI drops into
  // the generate textarea. Rewrite now happens server-side inside
  // `/generate` when `personality: true` is passed in the request body.

  async composeWithPersonality(profileId: string): Promise<PersonalityTextResponse> {
    return this.request<PersonalityTextResponse>(`/profiles/${profileId}/compose`, {
      method: 'POST',
    });
  }

  async addProfileSample(
    profileId: string,
    file: File,
    referenceText: string,
  ): Promise<ProfileSampleResponse> {
    const url = `${this.getBaseUrl()}/profiles/${profileId}/samples`;
    const formData = new FormData();
    formData.append('file', file);
    formData.append('reference_text', referenceText);

    const response = await fetch(url, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.json();
  }

  async listProfileSamples(profileId: string): Promise<ProfileSampleResponse[]> {
    return this.request<ProfileSampleResponse[]>(`/profiles/${profileId}/samples`);
  }

  async deleteProfileSample(sampleId: string): Promise<void> {
    await this.request<void>(`/profiles/samples/${sampleId}`, {
      method: 'DELETE',
    });
  }

  async updateProfileSample(
    sampleId: string,
    referenceText: string,
  ): Promise<ProfileSampleResponse> {
    return this.request<ProfileSampleResponse>(`/profiles/samples/${sampleId}`, {
      method: 'PUT',
      body: JSON.stringify({ reference_text: referenceText }),
    });
  }

  async exportProfile(profileId: string): Promise<Blob> {
    const url = `${this.getBaseUrl()}/profiles/${profileId}/export`;
    const response = await fetch(url);

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.blob();
  }

  async importProfile(file: File): Promise<VoiceProfileResponse> {
    const url = `${this.getBaseUrl()}/profiles/import`;
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(url, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.json();
  }

  async uploadAvatar(profileId: string, file: File): Promise<VoiceProfileResponse> {
    const url = `${this.getBaseUrl()}/profiles/${profileId}/avatar`;
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(url, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.json();
  }

  async deleteAvatar(profileId: string): Promise<void> {
    await this.request<void>(`/profiles/${profileId}/avatar`, {
      method: 'DELETE',
    });
  }

  // Generation
  async generateSpeech(data: GenerationRequest): Promise<GenerationResponse> {
    return this.request<GenerationResponse>('/generate', {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }

  async retryGeneration(generationId: string): Promise<GenerationResponse> {
    return this.request<GenerationResponse>(`/generate/${generationId}/retry`, {
      method: 'POST',
    });
  }

  async cancelGeneration(generationId: string): Promise<{ message: string }> {
    return this.request<{ message: string }>(`/generate/${generationId}/cancel`, {
      method: 'POST',
    });
  }

  async regenerateGeneration(generationId: string): Promise<GenerationResponse> {
    return this.request<GenerationResponse>(`/generate/${generationId}/regenerate`, {
      method: 'POST',
    });
  }

  async importAudio(file: File): Promise<GenerationResponse> {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${this.getBaseUrl()}/generate/import`, {
      method: 'POST',
      body: form,
    });
    if (!res.ok) {
      const detail = await res.text().catch(() => res.statusText);
      throw new Error(detail || `HTTP ${res.status}`);
    }
    return res.json();
  }

  async toggleFavorite(generationId: string): Promise<{ is_favorited: boolean }> {
    return this.request<{ is_favorited: boolean }>(`/history/${generationId}/favorite`, {
      method: 'POST',
    });
  }

  // History
  async listHistory(query?: HistoryQuery): Promise<HistoryListResponse> {
    const params = new URLSearchParams();
    if (query?.profile_id) params.append('profile_id', query.profile_id);
    if (query?.search) params.append('search', query.search);
    if (query?.limit) params.append('limit', query.limit.toString());
    if (query?.offset) params.append('offset', query.offset.toString());

    const queryString = params.toString();
    const endpoint = queryString ? `/history?${queryString}` : '/history';

    return this.request<HistoryListResponse>(endpoint);
  }

  async getGeneration(generationId: string): Promise<HistoryResponse> {
    return this.request<HistoryResponse>(`/history/${generationId}`);
  }

  /** Like getGeneration, but resolves to null when the take no longer exists (404). Other failures still throw. */
  async findGeneration(generationId: string): Promise<HistoryResponse | null> {
    const response = await fetch(`${this.getBaseUrl()}/history/${generationId}`);
    if (response.status === 404) return null;
    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: response.statusText }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }
    return response.json();
  }

  async deleteGeneration(generationId: string): Promise<void> {
    await this.request<void>(`/history/${generationId}`, {
      method: 'DELETE',
    });
  }

  async clearFailedGenerations(): Promise<{ deleted: number }> {
    return this.request<{ deleted: number }>(`/history/failed`, {
      method: 'DELETE',
    });
  }

  async exportGeneration(generationId: string): Promise<Blob> {
    const url = `${this.getBaseUrl()}/history/${generationId}/export`;
    const response = await fetch(url);

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.blob();
  }

  async exportGenerationAudio(
    generationId: string,
    format: GenerationExportFormat = 'wav',
  ): Promise<Blob> {
    const url = `${this.getBaseUrl()}/history/${generationId}/export-audio?format=${format}`;
    const response = await fetch(url);

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.blob();
  }

  async importGeneration(file: File): Promise<{
    id: string;
    profile_id: string;
    profile_name: string;
    text: string;
    message: string;
  }> {
    const url = `${this.getBaseUrl()}/history/import`;
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(url, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.json();
  }

  // Generation status SSE
  getGenerationStatusUrl(generationId: string): string {
    return `${this.getBaseUrl()}/generate/${generationId}/status`;
  }

  // Audio
  getAudioUrl(audioId: string): string {
    return `${this.getBaseUrl()}/audio/${audioId}`;
  }

  getSampleUrl(sampleId: string): string {
    return `${this.getBaseUrl()}/samples/${sampleId}`;
  }

  // Transcription
  async transcribeAudio(
    file: File,
    language?: LanguageCode,
    model?: SttModel,
  ): Promise<TranscriptionResponse> {
    const formData = new FormData();
    formData.append('file', file);
    if (language) {
      formData.append('language', language);
    }
    if (model) {
      formData.append('model', model);
    }

    const url = `${this.getBaseUrl()}/transcribe`;
    const response = await fetch(url, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.json();
  }

  // Captures
  async listCaptures(limit = 50, offset = 0): Promise<CaptureListResponse> {
    return this.request<CaptureListResponse>(
      `/captures?limit=${limit}&offset=${offset}`,
    );
  }

  async getCapture(captureId: string): Promise<CaptureResponse> {
    return this.request<CaptureResponse>(`/captures/${captureId}`);
  }

  async createCapture(
    file: File,
    options?: {
      source?: CaptureSource;
      language?: LanguageCode;
      sttModel?: SttModel;
    },
  ): Promise<CaptureCreateResponse> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('source', options?.source ?? 'file');
    if (options?.language) formData.append('language', options.language);
    if (options?.sttModel) formData.append('stt_model', options.sttModel);

    const url = `${this.getBaseUrl()}/captures`;
    const response = await fetch(url, { method: 'POST', body: formData });
    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }
    return response.json();
  }

  async deleteCapture(captureId: string): Promise<{ message: string }> {
    return this.request<{ message: string }>(`/captures/${captureId}`, {
      method: 'DELETE',
    });
  }

  async refineCapture(
    captureId: string,
    body: CaptureRefineRequest,
  ): Promise<CaptureResponse> {
    return this.request<CaptureResponse>(`/captures/${captureId}/refine`, {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  async retranscribeCapture(
    captureId: string,
    body: CaptureRetranscribeRequest,
  ): Promise<CaptureResponse> {
    return this.request<CaptureResponse>(`/captures/${captureId}/retranscribe`, {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  getCaptureAudioUrl(captureId: string): string {
    return `${this.getBaseUrl()}/captures/${captureId}/audio`;
  }

  async getCaptureTranscriptFile(captureId: string, format: TranscriptFileFormat): Promise<string> {
    const url = `${this.getBaseUrl()}/captures/${captureId}/transcript?format=${format}`;
    const response = await fetch(url);
    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }
    return response.text();
  }

  // Settings
  async getCaptureSettings(): Promise<CaptureSettings> {
    return this.request<CaptureSettings>('/settings/captures');
  }

  async getCaptureReadiness(): Promise<CaptureReadinessResponse> {
    return this.request<CaptureReadinessResponse>('/capture/readiness');
  }

  async updateCaptureSettings(patch: CaptureSettingsUpdate): Promise<CaptureSettings> {
    return this.request<CaptureSettings>('/settings/captures', {
      method: 'PUT',
      body: JSON.stringify(patch),
    });
  }

  async getGenerationSettings(): Promise<GenerationSettings> {
    return this.request<GenerationSettings>('/settings/generation');
  }

  async updateGenerationSettings(
    patch: GenerationSettingsUpdate,
  ): Promise<GenerationSettings> {
    return this.request<GenerationSettings>('/settings/generation', {
      method: 'PUT',
      body: JSON.stringify(patch),
    });
  }

  // MCP bindings — per-MCP-client voice/engine/personality mapping.
  async listMCPBindings(): Promise<MCPClientBindingListResponse> {
    return this.request<MCPClientBindingListResponse>('/mcp/bindings');
  }

  async upsertMCPBinding(
    data: MCPClientBindingUpsert,
  ): Promise<MCPClientBinding> {
    return this.request<MCPClientBinding>('/mcp/bindings', {
      method: 'PUT',
      body: JSON.stringify(data),
    });
  }

  async deleteMCPBinding(clientId: string): Promise<{ deleted: string }> {
    return this.request<{ deleted: string }>(
      `/mcp/bindings/${encodeURIComponent(clientId)}`,
      { method: 'DELETE' },
    );
  }

  // Model Management
  async getReadiness(speechModel?: string): Promise<ReadinessResponse> {
    const query = speechModel ? `?speech_model=${encodeURIComponent(speechModel)}` : '';
    return this.request<ReadinessResponse>(`/system/readiness${query}`);
  }

  async getModelStatus(): Promise<ModelStatusListResponse> {
    return this.request<ModelStatusListResponse>('/models/status');
  }

  async getModelsCacheDir(): Promise<{ path: string }> {
    return this.request<{ path: string }>('/models/cache-dir');
  }

  async migrateModels(
    destination: string,
  ): Promise<{ source: string; destination: string; moved: number; errors: string[] }> {
    return this.request('/models/migrate', {
      method: 'POST',
      body: JSON.stringify({ destination }),
    });
  }

  getMigrationProgressUrl(): string {
    return `${this.getBaseUrl()}/models/migrate/progress`;
  }

  async triggerModelDownload(modelName: string): Promise<{ message: string }> {
    console.log(
      '[API] triggerModelDownload called for:',
      modelName,
      'at',
      new Date().toISOString(),
    );
    const result = await this.request<{ message: string }>('/models/download', {
      method: 'POST',
      body: JSON.stringify({ model_name: modelName } as ModelDownloadRequest),
    });
    console.log('[API] triggerModelDownload response:', result);
    return result;
  }

  async deleteModel(modelName: string): Promise<{ message: string }> {
    return this.request<{ message: string }>(`/models/${modelName}`, {
      method: 'DELETE',
    });
  }

  async unloadModel(modelName: string): Promise<{ message: string }> {
    return this.request<{ message: string }>(`/models/${modelName}/unload`, {
      method: 'POST',
    });
  }

  async cancelDownload(modelName: string): Promise<{ message: string }> {
    return this.request<{ message: string }>('/models/download/cancel', {
      method: 'POST',
      body: JSON.stringify({ model_name: modelName } as ModelDownloadRequest),
    });
  }

  // Task Management
  async getActiveTasks(): Promise<ActiveTasksResponse> {
    return this.request<ActiveTasksResponse>('/tasks/active');
  }

  async clearAllTasks(): Promise<{ message: string }> {
    return this.request<{ message: string }>('/tasks/clear', { method: 'POST' });
  }

  // Audio Channels
  async listChannels(): Promise<
    Array<{
      id: string;
      name: string;
      is_default: boolean;
      device_ids: string[];
      created_at: string;
    }>
  > {
    return this.request('/channels');
  }

  async createChannel(data: { name: string; device_ids: string[] }): Promise<{
    id: string;
    name: string;
    is_default: boolean;
    device_ids: string[];
    created_at: string;
  }> {
    return this.request('/channels', {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }

  async updateChannel(
    channelId: string,
    data: {
      name?: string;
      device_ids?: string[];
    },
  ): Promise<{
    id: string;
    name: string;
    is_default: boolean;
    device_ids: string[];
    created_at: string;
  }> {
    return this.request(`/channels/${channelId}`, {
      method: 'PUT',
      body: JSON.stringify(data),
    });
  }

  async deleteChannel(channelId: string): Promise<{ message: string }> {
    return this.request(`/channels/${channelId}`, {
      method: 'DELETE',
    });
  }

  async getChannelVoices(channelId: string): Promise<{ profile_ids: string[] }> {
    return this.request(`/channels/${channelId}/voices`);
  }

  async setChannelVoices(channelId: string, profileIds: string[]): Promise<{ message: string }> {
    return this.request(`/channels/${channelId}/voices`, {
      method: 'PUT',
      body: JSON.stringify({ profile_ids: profileIds }),
    });
  }

  async getProfileChannels(profileId: string): Promise<{ channel_ids: string[] }> {
    return this.request(`/profiles/${profileId}/channels`);
  }

  async setProfileChannels(profileId: string, channelIds: string[]): Promise<{ message: string }> {
    return this.request(`/profiles/${profileId}/channels`, {
      method: 'PUT',
      body: JSON.stringify({ channel_ids: channelIds }),
    });
  }

  // CUDA Backend Management
  async getCudaStatus(): Promise<CudaStatus> {
    return this.request<CudaStatus>('/backend/cuda-status');
  }

  async downloadCudaBackend(): Promise<{ message: string; progress_key: string }> {
    return this.request<{ message: string; progress_key: string }>('/backend/download-cuda', {
      method: 'POST',
    });
  }

  async deleteCudaBackend(): Promise<{ message: string }> {
    return this.request<{ message: string }>('/backend/cuda', {
      method: 'DELETE',
    });
  }

  // ROCm Backend Management
  async getRocmStatus(): Promise<RocmStatus> {
    return this.request<RocmStatus>('/backend/rocm-status');
  }

  async downloadRocmBackend(): Promise<{ message: string; progress_key: string }> {
    return this.request<{ message: string; progress_key: string }>('/backend/download-rocm', {
      method: 'POST',
    });
  }

  async deleteRocmBackend(): Promise<{ message: string }> {
    return this.request<{ message: string }>('/backend/rocm', {
      method: 'DELETE',
    });
  }

  // Stories
  async listStories(): Promise<StoryResponse[]> {
    return this.request<StoryResponse[]>('/stories');
  }

  async createStory(data: StoryCreate): Promise<StoryResponse> {
    return this.request<StoryResponse>('/stories', {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }

  async getStory(storyId: string): Promise<StoryDetailResponse> {
    return this.request<StoryDetailResponse>(`/stories/${storyId}`);
  }

  async updateStory(storyId: string, data: StoryCreate): Promise<StoryResponse> {
    return this.request<StoryResponse>(`/stories/${storyId}`, {
      method: 'PUT',
      body: JSON.stringify(data),
    });
  }

  async deleteStory(storyId: string): Promise<void> {
    await this.request<void>(`/stories/${storyId}`, {
      method: 'DELETE',
    });
  }

  async addStoryItem(storyId: string, data: StoryItemCreate): Promise<StoryItemDetail> {
    return this.request<StoryItemDetail>(`/stories/${storyId}/items`, {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }

  async removeStoryItem(storyId: string, itemId: string): Promise<void> {
    await this.request<void>(`/stories/${storyId}/items/${itemId}`, {
      method: 'DELETE',
    });
  }

  async updateStoryItemTimes(storyId: string, data: StoryItemBatchUpdate): Promise<void> {
    await this.request<void>(`/stories/${storyId}/items/times`, {
      method: 'PUT',
      body: JSON.stringify(data),
    });
  }

  async reorderStoryItems(storyId: string, data: StoryItemReorder): Promise<StoryItemDetail[]> {
    return this.request<StoryItemDetail[]>(`/stories/${storyId}/items/reorder`, {
      method: 'PUT',
      body: JSON.stringify(data),
    });
  }

  async moveStoryItem(
    storyId: string,
    itemId: string,
    data: StoryItemMove,
  ): Promise<StoryItemDetail> {
    return this.request<StoryItemDetail>(`/stories/${storyId}/items/${itemId}/move`, {
      method: 'PUT',
      body: JSON.stringify(data),
    });
  }

  async trimStoryItem(
    storyId: string,
    itemId: string,
    data: StoryItemTrim,
  ): Promise<StoryItemDetail> {
    return this.request<StoryItemDetail>(`/stories/${storyId}/items/${itemId}/trim`, {
      method: 'PUT',
      body: JSON.stringify(data),
    });
  }

  async updateStoryItemVolume(
    storyId: string,
    itemId: string,
    data: StoryItemVolumeUpdate,
  ): Promise<StoryItemDetail> {
    return this.request<StoryItemDetail>(`/stories/${storyId}/items/${itemId}/volume`, {
      method: 'PUT',
      body: JSON.stringify(data),
    });
  }

  async splitStoryItem(
    storyId: string,
    itemId: string,
    data: StoryItemSplit,
  ): Promise<StoryItemDetail[]> {
    return this.request<StoryItemDetail[]>(`/stories/${storyId}/items/${itemId}/split`, {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }

  async duplicateStoryItem(storyId: string, itemId: string): Promise<StoryItemDetail> {
    return this.request<StoryItemDetail>(`/stories/${storyId}/items/${itemId}/duplicate`, {
      method: 'POST',
    });
  }

  async setStoryItemVersion(
    storyId: string,
    itemId: string,
    data: StoryItemVersionUpdate,
  ): Promise<StoryItemDetail> {
    return this.request<StoryItemDetail>(`/stories/${storyId}/items/${itemId}/version`, {
      method: 'PUT',
      body: JSON.stringify(data),
    });
  }

  async exportStoryAudio(storyId: string, format: StoryExportFormat = 'wav'): Promise<Blob> {
    const params = new URLSearchParams({ format });
    if (format !== 'wav') params.set('chapters', 'auto');
    const url = `${this.getBaseUrl()}/stories/${storyId}/export-audio?${params}`;
    const response = await fetch(url);

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.blob();
  }

  // Effects & Versions
  async getAvailableEffects(): Promise<AvailableEffectsResponse> {
    return this.request<AvailableEffectsResponse>('/effects/available');
  }

  async listEffectPresets(): Promise<EffectPresetResponse[]> {
    return this.request<EffectPresetResponse[]>('/effects/presets');
  }

  async createEffectPreset(data: EffectPresetCreate): Promise<EffectPresetResponse> {
    return this.request<EffectPresetResponse>('/effects/presets', {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }

  async updateEffectPreset(
    presetId: string,
    data: { name?: string; description?: string; effects_chain?: EffectConfig[] },
  ): Promise<EffectPresetResponse> {
    return this.request<EffectPresetResponse>(`/effects/presets/${presetId}`, {
      method: 'PUT',
      body: JSON.stringify(data),
    });
  }

  async deleteEffectPreset(presetId: string): Promise<void> {
    await this.request<void>(`/effects/presets/${presetId}`, {
      method: 'DELETE',
    });
  }

  async listGenerationVersions(generationId: string): Promise<GenerationVersionResponse[]> {
    return this.request<GenerationVersionResponse[]>(`/generations/${generationId}/versions`);
  }

  async applyEffectsToGeneration(
    generationId: string,
    data: ApplyEffectsRequest,
  ): Promise<GenerationVersionResponse> {
    return this.request<GenerationVersionResponse>(
      `/generations/${generationId}/versions/apply-effects`,
      {
        method: 'POST',
        body: JSON.stringify(data),
      },
    );
  }

  async setDefaultVersion(
    generationId: string,
    versionId: string,
  ): Promise<GenerationVersionResponse> {
    return this.request<GenerationVersionResponse>(
      `/generations/${generationId}/versions/${versionId}/set-default`,
      { method: 'PUT' },
    );
  }

  async deleteGenerationVersion(generationId: string, versionId: string): Promise<void> {
    await this.request<void>(`/generations/${generationId}/versions/${versionId}`, {
      method: 'DELETE',
    });
  }

  getVersionAudioUrl(versionId: string): string {
    return `${this.getBaseUrl()}/audio/version/${versionId}`;
  }

  async updateProfileEffects(
    profileId: string,
    effectsChain: EffectConfig[] | null,
  ): Promise<VoiceProfileResponse> {
    return this.request<VoiceProfileResponse>(`/profiles/${profileId}/effects`, {
      method: 'PUT',
      body: JSON.stringify({ effects_chain: effectsChain }),
    });
  }

  async previewEffects(generationId: string, effectsChain: EffectConfig[]): Promise<Blob> {
    const url = `${this.getBaseUrl()}/effects/preview/${generationId}`;
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ effects_chain: effectsChain }),
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.blob();
  }

  // Cloud (backup & sync) — browser-based device login. startCloudLogin opens
  // the system browser server-side; the UI then polls getCloudStatus until the
  // backend completes the exchange and the link goes live.
  async getCloudStatus(): Promise<CloudStatus> {
    return this.request<CloudStatus>('/cloud/status');
  }

  async startCloudLogin(): Promise<CloudLoginStartResponse> {
    return this.request<CloudLoginStartResponse>('/cloud/login/start', { method: 'POST' });
  }

  async disconnectCloud(): Promise<CloudStatus> {
    return this.request<CloudStatus>('/cloud/disconnect', { method: 'POST' });
  }

  // ── Audiobook ──────────────────────────────────────────────────────
  // Zip import uses XMLHttpRequest (not fetch) so the UI can show upload
  // progress for large script archives. No Content-Type header is set so
  // the browser adds the multipart boundary itself.

  importAudiobookZip(
    file: File,
    options: {
      profileId?: string | null;
      name?: string;
      onUploadProgress?: (fraction: number) => void;
      signal?: AbortSignal;
    } = {},
  ): Promise<AudiobookProjectDetail> {
    const url = `${this.getBaseUrl()}/audiobook/import`;
    const formData = new FormData();
    formData.append('file', file);
    if (options.profileId) formData.append('profile_id', options.profileId);
    if (options.name) formData.append('name', options.name);

    return new Promise<AudiobookProjectDetail>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', url);

      const onAbort = () => xhr.abort();
      if (options.signal) {
        if (options.signal.aborted) {
          reject(new DOMException('Upload cancelled', 'AbortError'));
          return;
        }
        options.signal.addEventListener('abort', onAbort, { once: true });
      }
      const cleanup = () => options.signal?.removeEventListener('abort', onAbort);

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && options.onUploadProgress) {
          options.onUploadProgress(event.total > 0 ? event.loaded / event.total : 0);
        }
      };
      xhr.upload.onload = () => options.onUploadProgress?.(1);

      xhr.onload = () => {
        cleanup();
        let body: unknown = null;
        try {
          body = xhr.responseText ? JSON.parse(xhr.responseText) : null;
        } catch {
          body = null;
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(body as AudiobookProjectDetail);
          return;
        }
        const detail =
          body && typeof body === 'object' && 'detail' in body
            ? (body as { detail: unknown }).detail
            : xhr.statusText;
        reject(new Error(formatErrorDetail(detail, `HTTP error! status: ${xhr.status}`)));
      };
      xhr.onerror = () => {
        cleanup();
        reject(new Error('Network error while uploading the zip'));
      };
      xhr.onabort = () => {
        cleanup();
        reject(new DOMException('Upload cancelled', 'AbortError'));
      };

      xhr.send(formData);
    });
  }

  async listAudiobookProjects(): Promise<AudiobookProjectSummary[]> {
    return this.request<AudiobookProjectSummary[]>('/audiobook/projects');
  }

  async getAudiobookProject(projectId: string): Promise<AudiobookProjectDetail> {
    return this.request<AudiobookProjectDetail>(`/audiobook/projects/${projectId}`);
  }

  async updateAudiobookProject(
    projectId: string,
    data: AudiobookProjectUpdate,
  ): Promise<AudiobookProjectDetail> {
    return this.request<AudiobookProjectDetail>(`/audiobook/projects/${projectId}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    });
  }

  async reorderAudiobookChapters(
    projectId: string,
    chapterIds: string[],
  ): Promise<AudiobookProjectDetail> {
    return this.request<AudiobookProjectDetail>(`/audiobook/projects/${projectId}/reorder`, {
      method: 'POST',
      body: JSON.stringify({ chapter_ids: chapterIds }),
    });
  }

  async deleteAudiobookProject(projectId: string): Promise<{ ok: boolean }> {
    return this.request<{ ok: boolean }>(`/audiobook/projects/${projectId}`, {
      method: 'DELETE',
    });
  }

  async startAudiobookProject(
    projectId: string,
    chapterIds?: string[],
  ): Promise<AudiobookProjectDetail> {
    return this.request<AudiobookProjectDetail>(`/audiobook/projects/${projectId}/start`, {
      method: 'POST',
      body: JSON.stringify(chapterIds ? { chapter_ids: chapterIds } : {}),
    });
  }

  async cancelAudiobookProject(projectId: string): Promise<AudiobookProjectDetail> {
    return this.request<AudiobookProjectDetail>(`/audiobook/projects/${projectId}/cancel`, {
      method: 'POST',
    });
  }

  /**
   * Start the book zip download and return the unread response so the caller
   * can stream `response.body` to disk (the zip can be gigabytes).
   */
  async fetchAudiobookProjectExport(projectId: string): Promise<Response> {
    const url = `${this.getBaseUrl()}/audiobook/projects/${projectId}/export`;
    const response = await fetch(url);

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response;
  }

  async exportAudiobookProject(projectId: string): Promise<Blob> {
    const response = await this.fetchAudiobookProjectExport(projectId);
    return response.blob();
  }

  async getAudiobookChapter(chapterId: string): Promise<AudiobookChapterDetail> {
    return this.request<AudiobookChapterDetail>(`/audiobook/chapters/${chapterId}`);
  }

  async updateAudiobookChapter(
    chapterId: string,
    data: AudiobookChapterUpdate,
  ): Promise<AudiobookChapterDetail> {
    return this.request<AudiobookChapterDetail>(`/audiobook/chapters/${chapterId}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    });
  }

  async setAudiobookChapterText(
    chapterId: string,
    cleanText: string,
  ): Promise<AudiobookChapterDetail> {
    return this.request<AudiobookChapterDetail>(`/audiobook/chapters/${chapterId}/text`, {
      method: 'PUT',
      body: JSON.stringify({ clean_text: cleanText }),
    });
  }

  async startAudiobookChapter(chapterId: string): Promise<AudiobookChapterDetail> {
    return this.request<AudiobookChapterDetail>(`/audiobook/chapters/${chapterId}/start`, {
      method: 'POST',
    });
  }

  async restitchAudiobookChapter(chapterId: string): Promise<AudiobookChapterDetail> {
    return this.request<AudiobookChapterDetail>(`/audiobook/chapters/${chapterId}/restitch`, {
      method: 'POST',
    });
  }

  /** Set (or with `temperature: null`, unlock) per-chunk temperatures in one batch. */
  async setAudiobookChunkTemperatures(
    chapterId: string,
    items: AudiobookTemperatureItem[],
  ): Promise<AudiobookChapterDetail> {
    return this.request<AudiobookChapterDetail>(`/audiobook/chapters/${chapterId}/temperatures`, {
      method: 'PUT',
      body: JSON.stringify({ items }),
    });
  }

  /** Re-run the expressiveness pass for the chapter's unlocked chunks. */
  async autoAudiobookChapterTemperatures(chapterId: string): Promise<AudiobookChapterDetail> {
    return this.request<AudiobookChapterDetail>(
      `/audiobook/chapters/${chapterId}/auto-temperature`,
      { method: 'POST' },
    );
  }

  /** Queue the chapter's dirty chunks for regeneration (then restitch). */
  async regenerateDirtyAudiobookChunks(chapterId: string): Promise<AudiobookChapterDetail> {
    return this.request<AudiobookChapterDetail>(
      `/audiobook/chapters/${chapterId}/regenerate-dirty`,
      { method: 'POST' },
    );
  }

  /**
   * Stream URL for a finished chapter. `version` is only a cache-buster so a
   * restitched/regenerated file is not served from the browser cache.
   */
  getAudiobookChapterAudioUrl(
    chapterId: string,
    format: AudiobookAudioFormat = 'wav',
    version?: string | number,
  ): string {
    const params = new URLSearchParams();
    if (format !== 'wav') params.set('format', format);
    if (version !== undefined) params.set('v', String(version));
    const query = params.toString();
    return `${this.getBaseUrl()}/audiobook/chapters/${chapterId}/audio${query ? `?${query}` : ''}`;
  }

  async exportAudiobookChapterAudio(
    chapterId: string,
    format: AudiobookAudioFormat = 'wav',
  ): Promise<Blob> {
    const response = await fetch(this.getAudiobookChapterAudioUrl(chapterId, format));

    if (!response.ok) {
      const error = await response.json().catch(() => ({
        detail: response.statusText,
      }));
      throw new Error(formatErrorDetail(error.detail, `HTTP error! status: ${response.status}`));
    }

    return response.blob();
  }

  async regenerateAudiobookChunk(
    chunkId: string,
    data: AudiobookChunkRegenerate = {},
  ): Promise<AudiobookChunk> {
    return this.request<AudiobookChunk>(`/audiobook/chunks/${chunkId}/regenerate`, {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }

  getAudiobookChunkAudioUrl(chunkId: string, version?: string | number): string {
    const query = version !== undefined ? `?v=${encodeURIComponent(String(version))}` : '';
    return `${this.getBaseUrl()}/audiobook/chunks/${chunkId}/audio${query}`;
  }
}

export const apiClient = new ApiClient();
