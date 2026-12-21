import {
  Check,
  ChevronDown,
  FolderOpen,
  Info,
  Keyboard,
  Laptop,
  Lock,
  Mic,
  RefreshCw,
  Square,
  Volume2,
} from 'lucide-react';
import { useQuery } from '@tanstack/react-query';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { AccessibilityNotice } from '@/components/AccessibilityGate/AccessibilityGate';
import { InputMonitoringNotice } from '@/components/InputMonitoringGate/InputMonitoringGate';
import { CapturePill, type PillState } from '@/components/CapturePill/CapturePill';
import { DictationReadinessChecklist } from '@/components/CapturesTab/DictationReadinessChecklist';
import { ChordPicker } from '@/components/ChordPicker/ChordPicker';
import { Button } from '@/components/ui/button';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { Input } from '@/components/ui/input';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Toggle } from '@/components/ui/toggle';
import { useToast } from '@/components/ui/use-toast';
import { useDictationReadiness } from '@/lib/hooks/useDictationReadiness';
import { dubLanguageName } from '@/lib/hooks/useDub';
import { useCaptureSettings } from '@/lib/hooks/useSettings';
import { useProfiles } from '@/lib/hooks/useProfiles';
import { usePlatform } from '@/platform/PlatformContext';
import { useServerStore } from '@/stores/serverStore';
import { useUIStore } from '@/stores/uiStore';
import { cn } from '@/lib/utils/cn';
import { defaultChordKeys, displayLabelForKey, modifierSideHint } from '@/lib/utils/keyCodes';
import { apiClient } from '@/lib/api/client';
import type { Qwen3ModelSize, SttModel, VoiceProfileResponse } from '@/lib/api/types';
import { PARAKEET_MODEL, sttSupportsLanguage, TRANSCRIPTION_LANGUAGE_CODES } from '@/lib/constants/stt';
import { SettingRow, SettingSection } from './SettingRow';

function ChordPreview({ keys }: { keys: string[] }) {
  const { t } = useTranslation();
  if (keys.length === 0) {
    return <span className="text-xs text-muted-foreground italic">{t('captures.chord.notSet')}</span>;
  }
  return (
    <div className="flex items-center gap-1">
      {keys.map((k) => {
        const side = modifierSideHint(k);
        return (
          <span
            key={k}
            className="relative inline-flex items-center justify-center h-6 min-w-[1.5rem] px-1.5 rounded-md border border-border bg-muted/60 font-mono text-[11px] font-medium shadow-sm text-foreground"
          >
            {displayLabelForKey(k)}
            {side ? (
              <span className="absolute -top-1 -right-1 h-3 min-w-[0.75rem] px-0.5 rounded-sm bg-accent text-[7px] font-bold leading-none flex items-center justify-center text-accent-foreground">
                {side}
              </span>
            ) : null}
          </span>
        );
      })}
    </div>
  );
}

const isWindows =
  typeof navigator !== 'undefined' && navigator.userAgent.includes('Windows');

const PILL_SEQUENCE: PillState[] = ['recording', 'transcribing', 'refining', 'rest'];
const PILL_DURATIONS: Partial<Record<PillState, number>> = {
  recording: 2600,
  transcribing: 1500,
  refining: 1500,
  rest: 900,
};

function HotkeyPillPreview({ enabled }: { enabled: boolean }) {
  const [state, setState] = useState<PillState>('recording');
  const [tick, setTick] = useState(0);

  // Cycle recording → transcribing → refining → rest → …
  useEffect(() => {
    const t = window.setTimeout(() => {
      const next = PILL_SEQUENCE[(PILL_SEQUENCE.indexOf(state) + 1) % PILL_SEQUENCE.length];
      setState(next);
    }, PILL_DURATIONS[state] ?? 1000);
    return () => window.clearTimeout(t);
  }, [state]);

  // Timer only advances while recording; holds its final value through
  // transcribing and refining so users see the duration of the clip being
  // processed.
  useEffect(() => {
    if (state !== 'recording') return;
    setTick(0);
    const iv = window.setInterval(() => setTick((n) => n + 1), 90);
    return () => window.clearInterval(iv);
  }, [state]);

  const elapsedMs = tick * 90;

  return (
    <div
      className={cn(
        'relative rounded-xl border overflow-hidden transition-opacity',
        'bg-muted/30',
        'aspect-[6/1]',
        enabled ? 'border-border' : 'border-border/50 opacity-50',
      )}
      style={{
        backgroundImage: `
          linear-gradient(to right, hsl(var(--foreground) / 0.06) 1px, transparent 1px),
          linear-gradient(to bottom, hsl(var(--foreground) / 0.06) 1px, transparent 1px)
        `,
        backgroundSize: '22px 22px',
      }}
    >
      <div className="absolute inset-0 flex items-center justify-center">
        <CapturePill state={state} elapsedMs={elapsedMs} />
      </div>
    </div>
  );
}

/**
 * Every language a capture can be transcribed in (the voice-profile
 * languages plus Parakeet's), named in the UI language and sorted.
 */
function transcriptionLanguageOptions(locale: string): { code: string; label: string }[] {
  return TRANSCRIPTION_LANGUAGE_CODES.map((code) => {
    const name = dubLanguageName(code, locale);
    return { code, label: name.charAt(0).toLocaleUpperCase(locale) + name.slice(1) };
  }).sort((a, b) => a.label.localeCompare(b.label, locale));
}

function formatQwen3DownloadSize(sizeMb: number): string {
  if (sizeMb >= 1000) {
    return `${(sizeMb / 1000).toFixed(1).replace(/\.0$/, '')} GB`;
  }
  return `${Math.round(sizeMb)} MB`;
}

export function CapturesPage() {
  const { t, i18n } = useTranslation();
  const platform = usePlatform();
  const serverUrl = useServerStore((state) => state.serverUrl);
  const { settings, update } = useCaptureSettings();
  const { data: profiles } = useProfiles();
  const { toast } = useToast();
  const readiness = useDictationReadiness();
  const { data: modelStatus } = useQuery({
    queryKey: ['modelStatus'],
    queryFn: () => apiClient.getModelStatus(),
  });
  const qwen3SizeLabel = (size: Qwen3ModelSize, tail: string): string => {
    const modelName = `qwen3-${size.toLowerCase()}`;
    const sizeMb = modelStatus?.models.find((m) => m.model_name === modelName)?.size_mb;
    return sizeMb
      ? `Qwen3 · ${size} · ${formatQwen3DownloadSize(sizeMb)} · ${tail}`
      : `Qwen3 · ${size} · ${tail}`;
  };
  const sttModel = settings?.stt_model ?? 'turbo';
  const language = settings?.language ?? 'auto';
  const autoRefine = settings?.auto_refine ?? true;
  const llmModel = settings?.llm_model ?? '0.6B';
  const smartCleanup = settings?.smart_cleanup ?? true;
  const selfCorrection = settings?.self_correction ?? true;
  const preserveTechnical = settings?.preserve_technical ?? true;
  const allowAutoPaste = settings?.allow_auto_paste ?? true;
  const defaultVoiceId = settings?.default_playback_voice_id ?? null;
  const hotkeyEnabled = settings?.hotkey_enabled ?? false;
  const pushToTalkKeys = settings?.chord_push_to_talk_keys ?? defaultChordKeys('push');
  const toggleToTalkKeys = settings?.chord_toggle_to_talk_keys ?? defaultChordKeys('toggle');
  const customLlmEndpointSaved = settings?.custom_llm_endpoint ?? '';
  const customLlmModelSaved = settings?.custom_llm_model ?? '';
  // The server no longer returns the API key value; it reports whether one
  // is stored via ``custom_llm_api_key_configured``. Anything sitting in
  // React state below is a freshly-typed key that hasn't been sent yet.
  const customLlmApiKeyConfigured = Boolean(settings?.custom_llm_api_key_configured);
  const customLlmActive = Boolean(customLlmEndpointSaved && customLlmModelSaved);

  const [chordEditor, setChordEditor] = useState<'push' | 'toggle' | null>(null);
  const [opening, setOpening] = useState(false);
  const [capturesPath, setCapturesPath] = useState<string | null>(null);
  // Drafts persist to the server on blur so we don't fire a PUT + optimistic
  // re-render on every keystroke while the user types out a URL or token.
  const [customLlmEndpointDraft, setCustomLlmEndpointDraft] = useState(customLlmEndpointSaved);
  const [customLlmModelDraft, setCustomLlmModelDraft] = useState(customLlmModelSaved);
  // Write-only field: the input is blank on load even when a key is stored,
  // and clears itself after a successful save so the raw value never lingers
  // in React state where a browser cache or dev-tools inspection could grab it.
  const [customLlmApiKeyDraft, setCustomLlmApiKeyDraft] = useState('');

  useEffect(() => {
    setCustomLlmEndpointDraft(customLlmEndpointSaved);
  }, [customLlmEndpointSaved]);
  useEffect(() => {
    setCustomLlmModelDraft(customLlmModelSaved);
  }, [customLlmModelSaved]);

  const commitCustomLlmEndpoint = useCallback(() => {
    const next = customLlmEndpointDraft.trim();
    if (next !== customLlmEndpointSaved) {
      update({ custom_llm_endpoint: next || null });
    }
  }, [customLlmEndpointDraft, customLlmEndpointSaved, update]);
  const commitCustomLlmModel = useCallback(() => {
    const next = customLlmModelDraft.trim();
    if (next !== customLlmModelSaved) {
      update({ custom_llm_model: next || null });
    }
  }, [customLlmModelDraft, customLlmModelSaved, update]);
  const commitCustomLlmApiKey = useCallback(() => {
    const trimmed = customLlmApiKeyDraft.trim();
    if (!trimmed) return;
    // Send the trimmed value — surrounding whitespace in a bearer token
    // makes the remote reject it with 401, which surfaces as a confusing
    // "auth failed" toast when the raw pasted key is fine. Then wipe the
    // draft so nothing else in the tree can read it back; the server flag
    // flips to `configured=true` on the next settings query.
    update({ custom_llm_api_key: trimmed });
    setCustomLlmApiKeyDraft('');
  }, [customLlmApiKeyDraft, update]);
  const clearCustomLlmApiKey = useCallback(() => {
    setCustomLlmApiKeyDraft('');
    update({ custom_llm_api_key: null });
  }, [update]);

  useEffect(() => {
    fetch(`${serverUrl}/health/filesystem`)
      .then((res) => res.json())
      .then((data) => {
        const dir = data.directories?.find((d: { path: string }) =>
          d.path.includes('captures'),
        );
        if (dir?.path) setCapturesPath(dir.path);
      })
      .catch(() => {});
  }, [serverUrl]);

  const openCapturesFolder = useCallback(async () => {
    if (!capturesPath) return;
    setOpening(true);
    try {
      await platform.filesystem.openAppFolder('captures');
    } catch (e) {
      console.error('Failed to open captures folder:', e);
    } finally {
      setOpening(false);
    }
  }, [platform, capturesPath]);

  const voices: VoiceProfileResponse[] = profiles ?? [];
  const defaultVoice =
    voices.find((v) => v.id === defaultVoiceId) ?? null;

  return (
    <div className="flex gap-8 items-start max-w-5xl">
      <div className="flex-1 min-w-0 max-w-2xl space-y-10">
      <SettingSection
        title={t('settings.captures.dictation.title')}
        description={t('settings.captures.dictation.description')}
      >
        <div>
          <SettingRow
            title={t('settings.captures.dictation.globalShortcut.title')}
            description={t('settings.captures.dictation.globalShortcut.description')}
            htmlFor="hotkeyEnabled"
            action={
              <Toggle
                id="hotkeyEnabled"
                checked={hotkeyEnabled}
                onCheckedChange={(v) => {
                  update({ hotkey_enabled: v });
                  // Surface model-readiness blocks at the toggle. The
                  // InputMonitoringNotice below already covers TCC, but
                  // missing models would otherwise be invisible from this
                  // page — the user toggles on, presses the chord, and
                  // nothing happens because useChordSync gates on readiness.
                  if (!v) return;
                  const missingModels = readiness.missing.filter(
                    (g) => g === 'stt' || g === 'llm',
                  );
                  if (missingModels.length === 0) return;
                  const names = [
                    missingModels.includes('stt') ? readiness.stt?.display_name : null,
                    missingModels.includes('llm') ? readiness.llm?.display_name : null,
                  ]
                    .filter(Boolean)
                    .join(' and ');
                  toast({
                    title: t('captures.toast.shortcutNotArmed'),
                    description: t('captures.toast.shortcutNotArmedDescription', {
                      names,
                      count: missingModels.length,
                    }),
                  });
                }}
              />
            }
          />
          <InputMonitoringNotice enabled={hotkeyEnabled} />
        </div>

        <SettingRow
          title={t('settings.captures.dictation.pushToTalk.title')}
          description={t('settings.captures.dictation.pushToTalk.description')}
          action={
            <div className="flex items-center gap-2">
              <ChordPreview keys={pushToTalkKeys} />
              <Button
                variant="outline"
                size="sm"
                disabled={!hotkeyEnabled}
                onClick={() => setChordEditor('push')}
              >
                <Keyboard className="h-3.5 w-3.5 mr-1.5" />
                {t('settings.captures.dictation.pushToTalk.change')}
              </Button>
            </div>
          }
        />

        <SettingRow
          title={t('settings.captures.dictation.toggle.title')}
          description={t('settings.captures.dictation.toggle.description')}
          action={
            <div className="flex items-center gap-2">
              <ChordPreview keys={toggleToTalkKeys} />
              <Button
                variant="outline"
                size="sm"
                disabled={!hotkeyEnabled}
                onClick={() => setChordEditor('toggle')}
              >
                <Keyboard className="h-3.5 w-3.5 mr-1.5" />
                {t('settings.captures.dictation.toggle.change')}
              </Button>
            </div>
          }
        />

        <ChordPicker
          open={chordEditor === 'push'}
          title={t('settings.captures.dictation.chordPicker.pttTitle')}
          description={t('settings.captures.dictation.chordPicker.pttDescription')}
          initialKeys={pushToTalkKeys}
          onCancel={() => setChordEditor(null)}
          onSave={(keys) => {
            update({ chord_push_to_talk_keys: keys });
            setChordEditor(null);
          }}
        />

        <ChordPicker
          open={chordEditor === 'toggle'}
          title={t('settings.captures.dictation.chordPicker.toggleTitle')}
          description={t('settings.captures.dictation.chordPicker.toggleDescription')}
          initialKeys={toggleToTalkKeys}
          onCancel={() => setChordEditor(null)}
          onSave={(keys) => {
            update({ chord_toggle_to_talk_keys: keys });
            setChordEditor(null);
          }}
        />

        <SettingRow
          title={t('settings.captures.dictation.preview.title')}
          description={t('settings.captures.dictation.preview.description')}
        >
          <HotkeyPillPreview enabled={hotkeyEnabled} />
        </SettingRow>

        <div>
          <SettingRow
            title={t('settings.captures.dictation.autoPaste.title')}
            description={t('settings.captures.dictation.autoPaste.description')}
            htmlFor="autoPaste"
            action={
              <Toggle
                id="autoPaste"
                checked={allowAutoPaste}
                onCheckedChange={(v) => update({ allow_auto_paste: v })}
                disabled={!hotkeyEnabled}
              />
            }
          />
          <AccessibilityNotice />
        </div>

        <MicrophoneInputSetting />
      </SettingSection>

      <SettingSection
        title={t('settings.captures.transcription.title')}
        description={t('settings.captures.transcription.description')}
      >
        <SettingRow
          title={t('settings.captures.transcription.model.title')}
          description={t('settings.captures.transcription.model.description')}
          action={
            <Select
              value={sttModel}
              onValueChange={(v) => update({ stt_model: v as SttModel })}
            >
              <SelectTrigger className="w-[300px]">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="base">
                  {t('settings.captures.transcription.model.base', { tail: t('settings.captures.transcription.model.tail.fast') })}
                </SelectItem>
                <SelectItem value="small">
                  {t('settings.captures.transcription.model.small', { tail: t('settings.captures.transcription.model.tail.balanced') })}
                </SelectItem>
                <SelectItem value="medium">
                  {t('settings.captures.transcription.model.medium', { tail: t('settings.captures.transcription.model.tail.higher') })}
                </SelectItem>
                <SelectItem value="large">
                  {t('settings.captures.transcription.model.large', { tail: t('settings.captures.transcription.model.tail.best') })}
                </SelectItem>
                <SelectItem value="turbo">
                  {t('settings.captures.transcription.model.turbo', { tail: t('settings.captures.transcription.model.tail.nearBest') })}
                </SelectItem>
                <SelectItem
                  value={PARAKEET_MODEL}
                  disabled={!sttSupportsLanguage(PARAKEET_MODEL, language)}
                >
                  {t('settings.captures.transcription.model.parakeet', {
                    tail: sttSupportsLanguage(PARAKEET_MODEL, language)
                      ? t('settings.captures.transcription.model.tail.european')
                      : t('settings.captures.transcription.model.tail.notThisLanguage'),
                  })}
                </SelectItem>
              </SelectContent>
            </Select>
          }
        />

        <SettingRow
          title={t('settings.captures.transcription.language.title')}
          description={t('settings.captures.transcription.language.description')}
          action={
            <Select value={language} onValueChange={(v) => update({ language: v })}>
              <SelectTrigger className="w-[180px]">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="auto">{t('settings.captures.transcription.language.auto')}</SelectItem>
                {transcriptionLanguageOptions(i18n.language).map(({ code, label }) => {
                  const supported = sttSupportsLanguage(sttModel, code);
                  return (
                    <SelectItem key={code} value={code} disabled={!supported}>
                      {supported
                        ? label
                        : t('settings.captures.transcription.language.whisperOnly', { language: label })}
                    </SelectItem>
                  );
                })}
              </SelectContent>
            </Select>
          }
        />

      </SettingSection>

      <SettingSection
        title={t('settings.captures.refinement.title')}
        description={t('settings.captures.refinement.description')}
      >
        <SettingRow
          title={t('settings.captures.refinement.auto.title')}
          description={t('settings.captures.refinement.auto.description')}
          htmlFor="autoRefine"
          action={
            <Toggle
              id="autoRefine"
              checked={autoRefine}
              onCheckedChange={(v) => update({ auto_refine: v })}
            />
          }
        />

        <SettingRow
          title={t('settings.captures.refinement.model.title')}
          description={t('settings.captures.refinement.model.description')}
          action={
            <Select
              value={llmModel}
              onValueChange={(v) => update({ llm_model: v as Qwen3ModelSize })}
              disabled={!autoRefine}
            >
              <SelectTrigger className="w-[260px]">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="0.6B">
                  {qwen3SizeLabel('0.6B', t('settings.captures.refinement.model.tail.veryFast'))}
                </SelectItem>
                <SelectItem value="1.7B">
                  {qwen3SizeLabel('1.7B', t('settings.captures.refinement.model.tail.fast'))}
                </SelectItem>
                <SelectItem value="4B">
                  {qwen3SizeLabel('4B', t('settings.captures.refinement.model.tail.fullQuality'))}
                </SelectItem>
              </SelectContent>
            </Select>
          }
        />

        <SettingRow
          title={t('settings.captures.refinement.smartCleanup.title')}
          description={t('settings.captures.refinement.smartCleanup.description')}
          htmlFor="smartCleanup"
          action={
            <Toggle
              id="smartCleanup"
              checked={smartCleanup}
              onCheckedChange={(v) => update({ smart_cleanup: v })}
              disabled={!autoRefine}
            />
          }
        />

        <SettingRow
          title={t('settings.captures.refinement.selfCorrection.title')}
          description={t('settings.captures.refinement.selfCorrection.description')}
          htmlFor="selfCorrection"
          action={
            <Toggle
              id="selfCorrection"
              checked={selfCorrection}
              onCheckedChange={(v) => update({ self_correction: v })}
              disabled={!autoRefine}
            />
          }
        />

        <SettingRow
          title={t('settings.captures.refinement.preserveTechnical.title')}
          description={t('settings.captures.refinement.preserveTechnical.description')}
          htmlFor="preserveTechnical"
          action={
            <Toggle
              id="preserveTechnical"
              checked={preserveTechnical}
              onCheckedChange={(v) => update({ preserve_technical: v })}
              disabled={!autoRefine}
            />
          }
        />

        <SettingRow
          title={t('settings.captures.refinement.customEndpoint.title')}
          description={t('settings.captures.refinement.customEndpoint.description')}
        >
          <div className="space-y-2 max-w-lg">
            <label htmlFor="customLlmEndpoint" className="block text-xs font-medium text-muted-foreground">
              {t('settings.captures.refinement.customEndpoint.endpointLabel')}
            </label>
            <Input
              id="customLlmEndpoint"
              type="url"
              placeholder={t('settings.captures.refinement.customEndpoint.endpointPlaceholder')}
              value={customLlmEndpointDraft}
              onChange={(e) => setCustomLlmEndpointDraft(e.target.value)}
              onBlur={commitCustomLlmEndpoint}
              autoComplete="off"
              spellCheck={false}
              aria-label={t('settings.captures.refinement.customEndpoint.endpointLabel')}
            />
            <label htmlFor="customLlmModel" className="block text-xs font-medium text-muted-foreground pt-1">
              {t('settings.captures.refinement.customEndpoint.modelLabel')}
            </label>
            <Input
              id="customLlmModel"
              type="text"
              placeholder={t('settings.captures.refinement.customEndpoint.modelPlaceholder')}
              value={customLlmModelDraft}
              onChange={(e) => setCustomLlmModelDraft(e.target.value)}
              onBlur={commitCustomLlmModel}
              disabled={!customLlmEndpointDraft}
              autoComplete="off"
              spellCheck={false}
              aria-label={t('settings.captures.refinement.customEndpoint.modelLabel')}
            />
            <label htmlFor="customLlmApiKey" className="block text-xs font-medium text-muted-foreground pt-1">
              {t('settings.captures.refinement.customEndpoint.apiKeyLabel')}
              {customLlmApiKeyConfigured ? (
                <span className="ml-2 text-[10px] uppercase tracking-wide text-emerald-600">
                  {t('settings.captures.refinement.customEndpoint.apiKeyConfigured')}
                </span>
              ) : null}
            </label>
            <div className="flex gap-2">
              <Input
                id="customLlmApiKey"
                type="password"
                placeholder={
                  customLlmApiKeyConfigured
                    ? t('settings.captures.refinement.customEndpoint.apiKeyPlaceholderReplace')
                    : t('settings.captures.refinement.customEndpoint.apiKeyPlaceholder')
                }
                value={customLlmApiKeyDraft}
                onChange={(e) => setCustomLlmApiKeyDraft(e.target.value)}
                onBlur={commitCustomLlmApiKey}
                disabled={!customLlmEndpointDraft}
                autoComplete="new-password"
                spellCheck={false}
                aria-label={t('settings.captures.refinement.customEndpoint.apiKeyLabel')}
                className="flex-1"
              />
              {customLlmApiKeyConfigured && (
                <button
                  type="button"
                  onClick={clearCustomLlmApiKey}
                  className="text-xs text-muted-foreground hover:text-destructive px-2 py-1 border border-border rounded-md"
                  aria-label={t('settings.captures.refinement.customEndpoint.apiKeyClear')}
                >
                  {t('settings.captures.refinement.customEndpoint.apiKeyClear')}
                </button>
              )}
            </div>
            <p className="text-xs text-muted-foreground">
              {customLlmActive
                ? t('settings.captures.refinement.customEndpoint.statusRemote', {
                    endpoint: customLlmEndpointSaved,
                  })
                : t('settings.captures.refinement.customEndpoint.statusBuiltin')}
            </p>
          </div>
        </SettingRow>
      </SettingSection>

      <SettingSection
        title={t('settings.captures.playback.title')}
        description={t('settings.captures.playback.description')}
      >
        <SettingRow
          title={t('settings.captures.playback.defaultVoice.title')}
          description={t('settings.captures.playback.defaultVoice.description')}
          action={
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button
                  variant="outline"
                  size="sm"
                  className="gap-2 min-w-[220px] justify-between"
                  disabled={voices.length === 0}
                >
                  <div className="flex items-center gap-2 min-w-0">
                    {defaultVoice ? (
                      <span className="truncate">{defaultVoice.name}</span>
                    ) : (
                      <span className="truncate text-muted-foreground">
                        {voices.length === 0
                          ? t('settings.captures.playback.defaultVoice.noClonedVoices')
                          : t('settings.captures.playback.defaultVoice.noneSelected')}
                      </span>
                    )}
                  </div>
                  <ChevronDown className="h-3.5 w-3.5 opacity-60 shrink-0" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="w-64">
                <DropdownMenuLabel className="text-[11px] font-medium text-muted-foreground uppercase tracking-wide">
                  {t('settings.captures.playback.defaultVoice.clonedVoices')}
                </DropdownMenuLabel>
                <DropdownMenuSeparator />
                {voices.map((v) => (
                  <DropdownMenuItem
                    key={v.id}
                    onClick={() => update({ default_playback_voice_id: v.id })}
                    className="gap-2.5 py-2"
                  >
                    <div className="flex-1 min-w-0">
                      <div className="text-sm font-medium truncate">{v.name}</div>
                      {v.description ? (
                        <div className="text-[11px] text-muted-foreground truncate">
                          {v.description}
                        </div>
                      ) : null}
                    </div>
                    {v.id === defaultVoiceId && <Check className="h-3.5 w-3.5 text-accent shrink-0" />}
                  </DropdownMenuItem>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
          }
        />
      </SettingSection>

      <SettingSection
        title={t('settings.captures.storage.title')}
        description={t('settings.captures.storage.description')}
      >
        <SettingRow
          title={t('settings.captures.storage.folder.title')}
          description={capturesPath ?? t('settings.captures.storage.folder.description')}
          action={
            <Button
              variant="outline"
              size="sm"
              onClick={openCapturesFolder}
              disabled={opening || !capturesPath}
            >
              <FolderOpen className="h-3.5 w-3.5 mr-1.5" />
              {t('settings.captures.storage.folder.open')}
            </Button>
          }
        />
      </SettingSection>
      </div>

      <aside className="hidden lg:block w-[280px] shrink-0 space-y-6 sticky top-0">
        <div className="space-y-2">
          <h3 className="text-sm font-semibold">{t('settings.captures.sidebar.aboutTitle')}</h3>
          <p className="text-sm text-muted-foreground leading-relaxed">
            {t('settings.captures.sidebar.aboutBody')}
          </p>
        </div>

        <div className="space-y-3">
          <h3 className="text-sm font-semibold">{t('settings.captures.sidebar.differencesTitle')}</h3>
          <ul className="space-y-3 text-sm text-muted-foreground">
            <li className="flex gap-2.5">
              <Lock className="h-4 w-4 shrink-0 mt-0.5 text-accent" />
              <span className="leading-relaxed">
                <span className="text-foreground font-medium">
                  {customLlmActive
                    ? t('settings.captures.sidebar.remote.title')
                    : t('settings.captures.sidebar.local.title')}
                </span>{' '}
                {customLlmActive
                  ? t('settings.captures.sidebar.remote.body', { endpoint: customLlmEndpointSaved })
                  : t('settings.captures.sidebar.local.body')}
              </span>
            </li>
            <li className="flex gap-2.5">
              <Volume2 className="h-4 w-4 shrink-0 mt-0.5 text-accent" />
              <span className="leading-relaxed">
                <span className="text-foreground font-medium">
                  {t('settings.captures.sidebar.playAs.title')}
                </span>{' '}
                {t('settings.captures.sidebar.playAs.body')}
              </span>
            </li>
            <li className="flex gap-2.5">
              <Laptop className="h-4 w-4 shrink-0 mt-0.5 text-accent" />
              <span className="leading-relaxed">
                <span className="text-foreground font-medium">
                  {t('settings.captures.sidebar.crossPlatform.title')}
                </span>{' '}
                {t('settings.captures.sidebar.crossPlatform.body')}
              </span>
            </li>
          </ul>
          {isWindows && (
            <div className="rounded-lg border border-accent/20 bg-accent/5 px-3 py-2.5">
              <div className="flex items-start gap-2.5">
                <Info className="h-4 w-4 shrink-0 mt-0.5 text-accent" />
                <div className="flex-1 min-w-0 space-y-0.5">
                  <p className="text-sm font-medium text-foreground">
                    {t('settings.captures.sidebar.windowsCaveat.title')}
                  </p>
                  <p className="text-sm text-muted-foreground leading-relaxed">
                    {t('settings.captures.sidebar.windowsCaveat.body')}
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Same six-gate checklist the CapturesTab empty state uses.
            Surfaces missing models / permissions persistently while
            users configure this page, so a red gate can't hide behind
            a green toggle. Hidden once every gate is green — no value
            in real estate full of checkmarks. */}
        {!readiness.allReady && (
          <div className="space-y-2">
            <h3 className="text-sm font-semibold">{t('captures.readiness.title')}</h3>
            <DictationReadinessChecklist readiness={readiness} compact />
          </div>
        )}
      </aside>
    </div>
  );
}

function MicrophoneInputSetting() {
  const { t } = useTranslation();
  const platform = usePlatform();
  const isTauriRuntime =
    platform.metadata.isTauri &&
    typeof window !== 'undefined' &&
    Boolean((window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__);
  const selectedMicDeviceId = useUIStore((s) => s.selectedMicDeviceId);
  const setSelectedMicDeviceId = useUIStore((s) => s.setSelectedMicDeviceId);
  const [devices, setDevices] = useState<Array<{ deviceId: string; label: string }>>([]);
  const [isTesting, setIsTesting] = useState(false);
  const [level, setLevel] = useState(0);
  const [testError, setTestError] = useState<string | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);
  const pollRef = useRef<number | null>(null);
  const nativeSessionRef = useRef<number | null>(null);
  const unmountedRef = useRef(false);
  const startingRef = useRef(false);

  const loadDevices = useCallback(async () => {
    if (isTauriRuntime) {
      try {
        const { invoke } = await import('@tauri-apps/api/core');
        const list =
          await invoke<Array<{ id: string; name: string; is_default: boolean }>>(
            'list_mic_devices',
          );
        setDevices(list.map((d) => ({ deviceId: d.id, label: d.name })));
      } catch {
        // Ignore enumeration errors
      }
      return;
    }
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      setDevices(
        all
          .filter((d) => d.kind === 'audioinput' && d.deviceId)
          .map((d) => ({ deviceId: d.deviceId, label: d.label })),
      );
    } catch {
      // Ignore enumeration errors before permission is granted
    }
  }, [isTauriRuntime]);

  const stopTest = useCallback(() => {
    if (pollRef.current !== null) {
      clearInterval(pollRef.current);
      pollRef.current = null;
      if (isTauriRuntime) {
        import('@tauri-apps/api/core')
          .then(({ invoke }) => {
            const sessionId = nativeSessionRef.current;
            nativeSessionRef.current = null;
            if (sessionId !== null) return invoke('stop_mic_capture', { sessionId }).catch(() => {});
          })
          .catch(() => {});
      }
    }
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (ctxRef.current) {
      ctxRef.current.close().catch(() => {});
      ctxRef.current = null;
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) track.stop();
      streamRef.current = null;
    }
    setIsTesting(false);
    setLevel(0);
  }, [isTauriRuntime]);

  useEffect(() => {
    unmountedRef.current = false;
    loadDevices();
    navigator.mediaDevices?.addEventListener?.('devicechange', loadDevices);
    return () => {
      unmountedRef.current = true;
      navigator.mediaDevices?.removeEventListener?.('devicechange', loadDevices);
      stopTest();
    };
  }, [loadDevices, stopTest]);

  const startTest = async () => {
    if (startingRef.current || nativeSessionRef.current !== null || streamRef.current) return;
    startingRef.current = true;
    try {
      await runStartTest();
    } finally {
      startingRef.current = false;
    }
  };

  const runStartTest = async () => {
    setTestError(null);
    if (isTauriRuntime) {
      try {
        const { invoke } = await import('@tauri-apps/api/core');
        const sessionId = await invoke<number>('start_mic_capture', {
          deviceName: selectedMicDeviceId,
        });
        if (unmountedRef.current) {
          await invoke('stop_mic_capture', { sessionId }).catch(() => {});
          return;
        }
        nativeSessionRef.current = sessionId;
        setIsTesting(true);
        pollRef.current = window.setInterval(() => {
          invoke<number>('get_mic_level')
            .then((lvl) => setLevel(Math.min(100, Math.round(lvl))))
            .catch(() => {});
        }, 80);
      } catch (err) {
        stopTest();
        setTestError(err instanceof Error ? err.message : String(err));
      }
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setTestError(t('settings.captures.dictation.microphone.unavailable'));
      return;
    }
    try {
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: selectedMicDeviceId ? { deviceId: { exact: selectedMicDeviceId } } : true,
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      }
      streamRef.current = stream;
      await loadDevices();

      const ctx = new AudioContext();
      ctxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);

      setIsTesting(true);
      const tick = () => {
        analyser.getByteTimeDomainData(data);
        let sum = 0;
        for (let i = 0; i < data.length; i++) {
          const v = (data[i] - 128) / 128;
          sum += v * v;
        }
        const rms = Math.sqrt(sum / data.length);
        setLevel(Math.min(100, Math.round(rms * 260)));
        rafRef.current = requestAnimationFrame(tick);
      };
      tick();
    } catch (err) {
      stopTest();
      setTestError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <SettingRow
      title={t('settings.captures.dictation.microphone.title')}
      description={t('settings.captures.dictation.microphone.description')}
    >
      <div className="space-y-2.5 pt-1">
        <div className="flex flex-wrap items-center gap-2">
          <Select
            value={selectedMicDeviceId || '_default'}
            onValueChange={(v) => {
              if (isTesting) stopTest();
              setSelectedMicDeviceId(v === '_default' ? null : v);
            }}
          >
            <SelectTrigger className="w-[260px]">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="_default">
                {t('settings.captures.dictation.microphone.systemDefault')}
              </SelectItem>
              {devices
                .filter((d) => d.deviceId)
                .map((d, idx) => (
                  <SelectItem key={d.deviceId} value={d.deviceId}>
                    {d.label ||
                      `${t('settings.captures.dictation.microphone.unnamedDevice')} ${idx + 1}`}
                  </SelectItem>
                ))}
            </SelectContent>
          </Select>

          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={loadDevices}
            title={t('settings.captures.dictation.microphone.refresh')}
          >
            <RefreshCw className="h-3.5 w-3.5 mr-1.5" />
            {t('settings.captures.dictation.microphone.refresh')}
          </Button>

          <Button
            type="button"
            variant={isTesting ? 'destructive' : 'secondary'}
            size="sm"
            onClick={isTesting ? stopTest : startTest}
          >
            {isTesting ? (
              <>
                <Square className="h-3.5 w-3.5 mr-1.5" />
                {t('settings.captures.dictation.microphone.stopTest')}
              </>
            ) : (
              <>
                <Mic className="h-3.5 w-3.5 mr-1.5" />
                {t('settings.captures.dictation.microphone.test')}
              </>
            )}
          </Button>
        </div>

        {isTesting && (
          <div className="space-y-1">
            <div className="h-2 w-full max-w-[360px] rounded-full bg-muted overflow-hidden">
              <div
                className="h-full bg-emerald-500 transition-all duration-75"
                style={{ width: `${level}%` }}
              />
            </div>
            <p className="text-xs text-muted-foreground">
              {t('settings.captures.dictation.microphone.listening')}
            </p>
          </div>
        )}

        {testError && <p className="text-xs text-destructive">{testError}</p>}
      </div>
    </SettingRow>
  );
}
