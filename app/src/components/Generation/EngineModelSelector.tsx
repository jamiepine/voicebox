import { useQuery } from '@tanstack/react-query';
import { useEffect, useMemo } from 'react';
import type { UseFormReturn } from 'react-hook-form';
import { useTranslation } from 'react-i18next';
import { ModelLicenceBadge } from '@/components/ModelLicenceBadge';
import { FormControl } from '@/components/ui/form';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { apiClient } from '@/lib/api/client';
import type { ModelStatus, VoiceProfileResponse } from '@/lib/api/types';
import { ttsModelName } from '@/lib/constants/engines';
import { getLanguageOptionsForEngine } from '@/lib/constants/languages';
import type { GenerationFormValues } from '@/lib/hooks/useGenerationForm';
import { useSmallGpuVramMb } from '@/lib/hooks/useGpuVram';
import { useUnavailableEngines } from '@/lib/hooks/useUnavailableEngines';
import { cn } from '@/lib/utils/cn';
import { useUIStore } from '@/stores/uiStore';

/**
 * Engine/model options and their display metadata.
 * Adding a new engine means adding one entry here.
 */
const ENGINE_OPTIONS = [
  {
    value: 'qwen:1.7B',
    label: 'Qwen3-TTS 1.7B',
    shortLabel: 'Qwen 1.7B',
    engine: 'qwen',
    modelName: 'qwen-tts-1.7B',
  },
  {
    value: 'qwen:0.6B',
    label: 'Qwen3-TTS 0.6B',
    shortLabel: 'Qwen 0.6B',
    engine: 'qwen',
    modelName: 'qwen-tts-0.6B',
  },
  {
    value: 'qwen_custom_voice:1.7B',
    label: 'Qwen CustomVoice 1.7B',
    shortLabel: 'CustomVoice 1.7B',
    engine: 'qwen_custom_voice',
    modelName: 'qwen-custom-voice-1.7B',
  },
  {
    value: 'qwen_custom_voice:0.6B',
    label: 'Qwen CustomVoice 0.6B',
    shortLabel: 'CustomVoice 0.6B',
    engine: 'qwen_custom_voice',
    modelName: 'qwen-custom-voice-0.6B',
  },
  {
    value: 'qwen_voice_design',
    label: 'Qwen VoiceDesign 1.7B',
    shortLabel: 'VoiceDesign 1.7B',
    engine: 'qwen_voice_design',
    modelName: 'qwen-voice-design-1.7B',
  },
  { value: 'luxtts', label: 'LuxTTS', shortLabel: 'LuxTTS', engine: 'luxtts', modelName: 'luxtts' },
  {
    value: 'chatterbox',
    label: 'Chatterbox',
    shortLabel: 'Chatterbox',
    engine: 'chatterbox',
    modelName: 'chatterbox-tts',
  },
  {
    value: 'chatterbox_turbo',
    label: 'Chatterbox Turbo',
    shortLabel: 'Chatterbox Turbo',
    engine: 'chatterbox_turbo',
    modelName: 'chatterbox-turbo',
  },
  {
    value: 'tada:1B',
    label: 'TADA 1B',
    shortLabel: 'TADA 1B',
    engine: 'tada',
    modelName: 'tada-1b',
  },
  {
    value: 'tada:3B',
    label: 'TADA 3B Multilingual',
    shortLabel: 'TADA 3B',
    engine: 'tada',
    modelName: 'tada-3b-ml',
  },
  {
    value: 'kokoro',
    label: 'Kokoro 82M',
    shortLabel: 'Kokoro 82M',
    engine: 'kokoro',
    modelName: 'kokoro',
  },
  {
    value: 'omnivoice',
    label: 'OmniVoice (non-commercial)',
    shortLabel: 'OmniVoice',
    engine: 'omnivoice',
    modelName: 'omnivoice',
  },
  {
    value: 'zonos3',
    label: 'ZONOS3-Mini',
    shortLabel: 'ZONOS3-Mini',
    engine: 'zonos3',
    modelName: 'zonos3-mini',
  },
] as const;

/**
 * Engines under evaluation. The server lists their models only while
 * VOICEBOX_EXPERIMENTAL_ENGINES switches them on, so they stay hidden otherwise.
 */
const EXPERIMENTAL_ENGINES = new Set<string>(['zonos3']);

const ENGINE_DESCRIPTIONS: Record<string, string> = {
  qwen: 'Multi-language, two sizes',
  qwen_custom_voice: '9 preset voices, instruct control',
  qwen_voice_design: 'Voices described in plain language',
  luxtts: 'Fast, English-focused',
  chatterbox: '23 languages, incl. Hebrew',
  chatterbox_turbo: 'English, [laugh] [cough] tags',
  tada: 'HumeAI, 700s+ coherent audio',
  kokoro: '82M params, CPU realtime, 8 langs',
  omnivoice: '24 languages, voice design. CC-BY-NC weights: non-commercial use only',
  zonos3: 'Experimental. 22 languages, 44.1 kHz, Apache-2.0 weights',
};

/** Options that tend to run out of memory on GPUs under SMALL_GPU_VRAM_MB. */
const LARGE_MODEL_VALUES = new Set<string>([
  'qwen:1.7B',
  'qwen_custom_voice:1.7B',
  'qwen_voice_design',
]);

/** Engines that only support English and should force language to 'en' on select. */
const ENGLISH_ONLY_ENGINES = new Set(['luxtts', 'chatterbox_turbo']);

/** Engines that support cloned (reference audio) profiles. */
const CLONING_ENGINES = new Set([
  'qwen',
  'luxtts',
  'chatterbox',
  'chatterbox_turbo',
  'tada',
  'omnivoice',
  'zonos3',
]);

/** Engines that synthesise a voice from a written description. */
export const DESIGN_ENGINES = new Set(['qwen_voice_design']);

function getAvailableOptions(selectedProfile?: VoiceProfileResponse | null) {
  if (!selectedProfile) return ENGINE_OPTIONS;
  return ENGINE_OPTIONS.filter((opt) => isProfileCompatibleWithEngine(selectedProfile, opt.engine));
}

function getSelectValue(engine: string, modelSize?: string): string {
  if (engine === 'qwen') return `qwen:${modelSize || '1.7B'}`;
  if (engine === 'qwen_custom_voice') return `qwen_custom_voice:${modelSize || '1.7B'}`;
  if (engine === 'tada') return `tada:${modelSize || '1B'}`;
  return engine;
}

export function applyEngineSelection(form: UseFormReturn<GenerationFormValues>, value: string) {
  if (value.startsWith('qwen_custom_voice:')) {
    const [, modelSize] = value.split(':');
    form.setValue('engine', 'qwen_custom_voice');
    form.setValue('modelSize', modelSize as '1.7B' | '0.6B');
    const currentLang = form.getValues('language');
    const available = getLanguageOptionsForEngine('qwen_custom_voice');
    if (!available.some((l) => l.value === currentLang)) {
      form.setValue('language', available[0]?.value ?? 'en');
    }
  } else if (value.startsWith('qwen:')) {
    const [, modelSize] = value.split(':');
    form.setValue('engine', 'qwen');
    form.setValue('modelSize', modelSize as '1.7B' | '0.6B');
    // Validate language is supported by Qwen
    const currentLang = form.getValues('language');
    const available = getLanguageOptionsForEngine('qwen');
    if (!available.some((l) => l.value === currentLang)) {
      form.setValue('language', available[0]?.value ?? 'en');
    }
  } else if (value.startsWith('tada:')) {
    const [, modelSize] = value.split(':');
    form.setValue('engine', 'tada');
    form.setValue('modelSize', modelSize as '1B' | '3B');
    // TADA 1B is English-only; 3B is multilingual
    if (modelSize === '1B') {
      form.setValue('language', 'en');
    } else {
      const currentLang = form.getValues('language');
      const available = getLanguageOptionsForEngine('tada');
      if (!available.some((l) => l.value === currentLang)) {
        form.setValue('language', available[0]?.value ?? 'en');
      }
    }
  } else {
    form.setValue('engine', value as GenerationFormValues['engine']);
    form.setValue('modelSize', undefined as unknown as '1.7B' | '0.6B');
    if (ENGLISH_ONLY_ENGINES.has(value)) {
      form.setValue('language', 'en');
    } else {
      // If current language isn't supported by the new engine, reset to first available
      const currentLang = form.getValues('language');
      const available = getLanguageOptionsForEngine(value);
      if (!available.some((l) => l.value === currentLang)) {
        form.setValue('language', available[0]?.value ?? 'en');
      }
    }
  }
}

interface EngineModelSelectorProps {
  form: UseFormReturn<GenerationFormValues>;
  compact?: boolean;
  selectedProfile?: VoiceProfileResponse | null;
  onManualSelect?: () => void;
  suspendAutoSize?: boolean;
}

export function EngineModelSelector({
  form,
  compact,
  selectedProfile,
  onManualSelect,
  suspendAutoSize,
}: EngineModelSelectorProps) {
  const { t } = useTranslation();
  const engine = form.watch('engine') || 'qwen';
  const modelSize = form.watch('modelSize');
  const selectValue = getSelectValue(engine, modelSize);
  const unavailableEngines = useUnavailableEngines();
  const { data: modelStatus } = useQuery({
    queryKey: ['modelStatus'],
    queryFn: () => apiClient.getModelStatus(),
  });
  const modelsByName = useMemo(
    () => new Map<string, ModelStatus>((modelStatus?.models ?? []).map((m) => [m.model_name, m])),
    [modelStatus],
  );
  // Experimental engines the server doesn't list are switched off there: hide them.
  const availableOptions = getAvailableOptions(selectedProfile).filter(
    (opt) => !EXPERIMENTAL_ENGINES.has(opt.engine) || modelsByName.has(opt.modelName),
  );
  const selectableOptions = availableOptions.filter((opt) => !unavailableEngines.has(opt.engine));
  const smallGpuVramMb = useSmallGpuVramMb();
  const chosenModelSize = useUIStore((state) => state.selectedModelSize);
  const setChosenModelSize = useUIStore((state) => state.setSelectedModelSize);

  // A size pinned on the profile for this engine is an explicit choice: it
  // outranks both the small-GPU steer and the downloaded-variant preference.
  const profilePinsSize =
    !!selectedProfile?.default_model_size && selectedProfile.default_engine === engine;
  const isQwenFamily = engine === 'qwen' || engine === 'qwen_custom_voice';
  const onDefaultQwenSize = isQwenFamily && (!modelSize || modelSize === '1.7B');

  // On a small GPU, keep Qwen on 0.6B unless the user picked 1.7B this session.
  useEffect(() => {
    if (suspendAutoSize || smallGpuVramMb === null || chosenModelSize === '1.7B' || profilePinsSize)
      return;
    if (onDefaultQwenSize) {
      form.setValue('modelSize', '0.6B');
    }
  }, [suspendAutoSize, smallGpuVramMb, chosenModelSize, profilePinsSize, onDefaultQwenSize, form]);

  // With no size pinned or picked, don't start a 1.7B download when the 0.6B
  // variant of the same engine is already on disk.
  useEffect(() => {
    if (suspendAutoSize || !onDefaultQwenSize || chosenModelSize === '1.7B' || profilePinsSize)
      return;
    const large = modelsByName.get(ttsModelName(engine, '1.7B'));
    const small = modelsByName.get(ttsModelName(engine, '0.6B'));
    if (large && small && !large.downloaded && small.downloaded) {
      form.setValue('modelSize', '0.6B');
    }
  }, [
    suspendAutoSize,
    onDefaultQwenSize,
    chosenModelSize,
    profilePinsSize,
    engine,
    modelsByName,
    form,
  ]);

  function handleSelect(value: string) {
    onManualSelect?.();
    applyEngineSelection(form, value);
    const [, size] = value.split(':');
    if (size === '1.7B' || size === '0.6B') setChosenModelSize(size);
  }

  const currentEngineAvailable = selectableOptions.some((opt) => opt.value === selectValue);
  const selectedOption = ENGINE_OPTIONS.find((opt) => opt.value === selectValue);
  const selectedModel = selectedOption ? modelsByName.get(selectedOption.modelName) : undefined;
  // OmniVoice's full label carries its non-commercial warning; shorten it only
  // when the licence badge can take over.
  const showShortLabel =
    selectedOption?.engine !== 'omnivoice' || typeof selectedModel?.commercial_use === 'boolean';

  useEffect(() => {
    if (!currentEngineAvailable && selectableOptions.length > 0) {
      applyEngineSelection(form, selectableOptions[0].value);
    }
  }, [selectableOptions, currentEngineAvailable, form]);

  const itemClass = compact ? 'text-xs text-muted-foreground' : undefined;
  const triggerClass = compact
    ? 'h-8 text-xs bg-card border-border rounded-full hover:bg-background/50 transition-all'
    : undefined;

  return (
    <Select value={selectValue} onValueChange={handleSelect}>
      <FormControl>
        <SelectTrigger className={cn(triggerClass, '[&_[data-vram-hint]]:hidden')}>
          {compact && selectedOption && showShortLabel ? (
            <SelectValue>
              <span className="inline-flex min-w-0 items-center gap-1.5">
                <span className="truncate">{selectedOption.shortLabel}</span>
                {selectedModel?.commercial_use === false && (
                  <ModelLicenceBadge
                    licence={selectedModel.licence}
                    commercialUse={selectedModel.commercial_use}
                  />
                )}
              </span>
            </SelectValue>
          ) : (
            <SelectValue />
          )}
        </SelectTrigger>
      </FormControl>
      <SelectContent side={compact ? 'top' : undefined}>
        {availableOptions.map((opt) => {
          const unavailableReason = unavailableEngines.get(opt.engine);
          const vramHint =
            smallGpuVramMb !== null && !unavailableReason && LARGE_MODEL_VALUES.has(opt.value)
              ? t('generation.modelPicker.vramHint', { gb: (smallGpuVramMb / 1024).toFixed(1) })
              : null;
          return (
            <SelectItem
              key={opt.value}
              value={opt.value}
              className={itemClass}
              disabled={unavailableReason !== undefined}
            >
              <span className="inline-flex items-center gap-1.5">
                {EXPERIMENTAL_ENGINES.has(opt.engine)
                  ? t('generation.modelPicker.experimental', { name: opt.label })
                  : opt.label}
                <ModelLicenceBadge
                  licence={modelsByName.get(opt.modelName)?.licence}
                  commercialUse={modelsByName.get(opt.modelName)?.commercial_use}
                />
              </span>
              {unavailableReason && (
                <span className="block text-xs text-muted-foreground">{unavailableReason}</span>
              )}
              {vramHint && (
                <span data-vram-hint className="block text-xs text-amber-600 dark:text-amber-400">
                  {vramHint}
                </span>
              )}
            </SelectItem>
          );
        })}
      </SelectContent>
    </Select>
  );
}

/** Returns a human-readable description for the currently selected engine. */
export function getEngineDescription(engine: string): string {
  return ENGINE_DESCRIPTIONS[engine] ?? '';
}

/**
 * Check if a profile is compatible with the currently selected engine.
 * Useful for UI hints.
 */
export function isProfileCompatibleWithEngine(
  profile: VoiceProfileResponse,
  engine: string,
): boolean {
  const voiceType = profile.voice_type || 'cloned';
  if (voiceType === 'preset') return profile.preset_engine === engine;
  if (voiceType === 'cloned') return CLONING_ENGINES.has(engine);
  if (voiceType === 'designed') return DESIGN_ENGINES.has(engine);
  return true;
}
