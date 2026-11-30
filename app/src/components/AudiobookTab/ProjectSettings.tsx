import { ChevronDown, Info, Loader2, SlidersHorizontal } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Label } from '@/components/ui/label';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Slider } from '@/components/ui/slider';
import { useToast } from '@/components/ui/use-toast';
import type {
  AudiobookOutputFormat,
  AudiobookProjectDetail,
  AudiobookSettings,
  AudiobookStutterStyle,
} from '@/lib/api/types';
import { isProjectActive, useUpdateAudiobookProject } from '@/lib/hooks/useAudiobook';
import { cn } from '@/lib/utils/cn';
import { LexiconEditor } from './LexiconEditor';
import { Field, NumberField, SliderField, ToggleField } from './SettingsFields';
import { withSettingsDefaults } from './tuning';

const SAVE_DEBOUNCE_MS = 700;
const OPEN_KEY = 'voicebox-audiobook-settings-open';

const STUTTER_STYLES: AudiobookStutterStyle[] = ['drop', 'comma', 'ellipsis', 'keep'];
const OUTPUT_FORMATS: AudiobookOutputFormat[] = ['wav', 'mp3', 'both'];

/** Settings applied when a chapter is stitched: finished chapters need a restitch. */
const STITCH_KEYS: (keyof AudiobookSettings)[] = [
  'sentence_gap_ms',
  'paragraph_gap_ms',
  'heading_gap_ms',
  'stutter_pause_ms',
  'target_lufs',
  'apply_profile_effects',
  'output_format',
];

/** Default gaps shown as slider hints (spec v2). */
const GAP_DEFAULTS = { sentence: 550, paragraph: 850, heading: 1300 };

type ExpressivenessLevel = 'flat' | 'natural' | 'lively';

function expressivenessLevel(value: number): ExpressivenessLevel {
  if (value < 0.5) return 'flat';
  if (value > 1.5) return 'lively';
  return 'natural';
}

function readOpen(): boolean {
  try {
    return window.localStorage.getItem(OPEN_KEY) === '1';
  } catch {
    return false;
  }
}

function writeOpen(open: boolean) {
  try {
    window.localStorage.setItem(OPEN_KEY, open ? '1' : '0');
  } catch {
    // ignore — only a UI convenience
  }
}

interface ProjectSettingsProps {
  project: AudiobookProjectDetail;
}

/**
 * Collapsible project settings. Edits update a local draft immediately and
 * are PATCHed (merged) after a short debounce. Text/plan changes make the
 * server re-sanitize and replan chapters that have not started yet.
 */
export function ProjectSettings({ project }: ProjectSettingsProps) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const updateProject = useUpdateAudiobookProject();
  const [open, setOpen] = useState(readOpen);
  const [draft, setDraft] = useState<AudiobookSettings>(() =>
    withSettingsDefaults(project.settings),
  );
  const pendingRef = useRef<Partial<AudiobookSettings>>({});
  const timerRef = useRef<number | null>(null);
  const savingRef = useRef(0);
  const serverSettingsRef = useRef(project.settings);
  serverSettingsRef.current = project.settings;
  const [isSaving, setIsSaving] = useState(false);
  // A stitch-only setting changed since the panel opened.
  const [stitchChanged, setStitchChanged] = useState(false);

  const active = isProjectActive(project);
  const projectId = project.id;
  const hasFinishedChapters = project.chapters.some((c) => c.has_audio);

  // Adopt server settings whenever nothing local is waiting to be saved.
  useEffect(() => {
    if (timerRef.current === null && savingRef.current === 0) {
      setDraft(withSettingsDefaults(project.settings));
    }
  }, [project.settings]);

  // mutateAsync (not mutate callbacks): a second mutate() detaches the first
  // call's callbacks, which would leave the counter stuck when saves overlap.
  const { mutateAsync: saveSettings } = updateProject;
  const flush = useCallback(async () => {
    timerRef.current = null;
    const patch = pendingRef.current;
    pendingRef.current = {};
    if (Object.keys(patch).length === 0) return;
    savingRef.current += 1;
    setIsSaving(true);
    // Settings to show once every save has settled: the server's answer, or
    // the last known server settings when it rejected the patch.
    let adopt: AudiobookSettings;
    try {
      const saved = await saveSettings({ projectId, data: { settings: patch } });
      adopt = saved.settings;
    } catch (error) {
      adopt = serverSettingsRef.current;
      toast({
        title: t('audiobook.toast.settingsFailed'),
        description: error instanceof Error ? error.message : String(error),
        variant: 'destructive',
      });
    }
    savingRef.current = Math.max(0, savingRef.current - 1);
    if (savingRef.current === 0) {
      setIsSaving(false);
      if (timerRef.current === null) setDraft(withSettingsDefaults(adopt));
    }
  }, [projectId, saveSettings, toast, t]);

  // Save anything still pending when the panel unmounts (project switch).
  const flushRef = useRef(flush);
  flushRef.current = flush;
  useEffect(
    () => () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        flushRef.current();
      }
    },
    [],
  );

  const change = (patch: Partial<AudiobookSettings>) => {
    setDraft((current) => ({ ...current, ...patch }));
    if (STITCH_KEYS.some((key) => key in patch)) setStitchChanged(true);
    pendingRef.current = { ...pendingRef.current, ...patch };
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(flush, SAVE_DEBOUNCE_MS);
  };

  // Keep temperature_min <= temperature_max while dragging either.
  const changeTemperatureRange = (key: 'temperature_min' | 'temperature_max', value: number) => {
    const next = { temperature_min: draft.temperature_min, temperature_max: draft.temperature_max };
    next[key] = value;
    if (key === 'temperature_min') next.temperature_max = Math.max(next.temperature_max, value);
    else next.temperature_min = Math.min(next.temperature_min, value);
    change(next);
  };

  const showRestitchHint = stitchChanged && hasFinishedChapters;
  const temp = (value: number) => value.toFixed(2);
  const level = expressivenessLevel(draft.expressiveness);

  // Keep min <= target <= max while dragging any of the three.
  const changeChunking = (key: 'target_chars' | 'min_chars' | 'max_chars', value: number) => {
    const next: Pick<AudiobookSettings, 'target_chars' | 'min_chars' | 'max_chars'> = {
      target_chars: draft.target_chars,
      min_chars: draft.min_chars,
      max_chars: draft.max_chars,
    };
    next[key] = value;
    if (key === 'target_chars') {
      next.min_chars = Math.min(next.min_chars, value);
      next.max_chars = Math.max(next.max_chars, value);
    } else if (key === 'min_chars') {
      next.target_chars = Math.max(next.target_chars, value);
      next.max_chars = Math.max(next.max_chars, next.target_chars);
    } else {
      next.target_chars = Math.min(next.target_chars, value);
      next.min_chars = Math.min(next.min_chars, next.target_chars);
    }
    change(next);
  };

  const ms = (value: number) => `${value} ms`;
  const chars = (value: number) => t('audiobook.settings.chars', { count: value });

  return (
    <div className="rounded-lg border bg-card">
      <button
        type="button"
        className="flex w-full items-center gap-2 px-4 py-3 text-left"
        onClick={() => {
          setOpen(!open);
          writeOpen(!open);
        }}
        aria-expanded={open}
      >
        <SlidersHorizontal className="h-4 w-4 text-muted-foreground" />
        <span className="text-sm font-medium">{t('audiobook.settings.title')}</span>
        {isSaving && <Loader2 className="h-3.5 w-3.5 animate-spin text-muted-foreground" />}
        <span className="ml-2 truncate text-xs text-muted-foreground">
          {t('audiobook.settings.summary', {
            target: draft.target_chars,
            stutter: t(`audiobook.settings.stutter.${draft.stutter_style}`),
            format: draft.output_format.toUpperCase(),
            lufs: draft.target_lufs,
          })}
        </span>
        <ChevronDown
          className={cn(
            'ml-auto h-4 w-4 shrink-0 text-muted-foreground transition-transform',
            open && 'rotate-180',
          )}
        />
      </button>

      {open && (
        <div className="space-y-6 border-t px-4 py-4">
          {active && (
            <p className="text-xs text-amber-600 dark:text-amber-400">
              {t('audiobook.settings.activeNote')}
            </p>
          )}
          {showRestitchHint && (
            <p className="flex items-center gap-1.5 text-xs text-blue-600 dark:text-blue-400">
              <Info className="h-3.5 w-3.5 shrink-0" />
              {t('audiobook.settings.restitchHint')}
            </p>
          )}

          {/* Chunking & pauses */}
          <section className="space-y-4">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              {t('audiobook.settings.sections.chunking')}
            </h3>
            <div className="grid gap-x-8 gap-y-5 md:grid-cols-3">
              <SliderField
                id="ab-target-chars"
                label={t('audiobook.settings.targetChars')}
                hint={t('audiobook.settings.targetCharsHint')}
                value={draft.target_chars}
                min={150}
                max={1000}
                step={10}
                format={chars}
                onChange={(v) => changeChunking('target_chars', v)}
              />
              <SliderField
                id="ab-min-chars"
                label={t('audiobook.settings.minChars')}
                value={draft.min_chars}
                min={50}
                max={600}
                step={10}
                format={chars}
                onChange={(v) => changeChunking('min_chars', v)}
              />
              <SliderField
                id="ab-max-chars"
                label={t('audiobook.settings.maxChars')}
                value={draft.max_chars}
                min={200}
                max={1500}
                step={10}
                format={chars}
                onChange={(v) => changeChunking('max_chars', v)}
              />
              <SliderField
                id="ab-sentence-gap"
                label={t('audiobook.settings.sentenceGap')}
                hint={t('audiobook.settings.defaultValue', { value: ms(GAP_DEFAULTS.sentence) })}
                value={draft.sentence_gap_ms}
                min={0}
                max={2000}
                step={25}
                format={ms}
                onChange={(v) => change({ sentence_gap_ms: v })}
              />
              <SliderField
                id="ab-paragraph-gap"
                label={t('audiobook.settings.paragraphGap')}
                hint={t('audiobook.settings.defaultValue', { value: ms(GAP_DEFAULTS.paragraph) })}
                value={draft.paragraph_gap_ms}
                min={0}
                max={3000}
                step={25}
                format={ms}
                onChange={(v) => change({ paragraph_gap_ms: v })}
              />
              <SliderField
                id="ab-heading-gap"
                label={t('audiobook.settings.headingGap')}
                hint={t('audiobook.settings.defaultValue', { value: ms(GAP_DEFAULTS.heading) })}
                value={draft.heading_gap_ms}
                min={0}
                max={4000}
                step={50}
                format={ms}
                onChange={(v) => change({ heading_gap_ms: v })}
              />
              <SliderField
                id="ab-stutter-pause"
                label={t('audiobook.settings.stutterPause')}
                hint={t('audiobook.settings.stutterPauseHint')}
                value={draft.stutter_pause_ms}
                min={0}
                max={1000}
                step={25}
                format={(v) => (v === 0 ? t('audiobook.settings.off') : ms(v))}
                onChange={(v) => change({ stutter_pause_ms: v })}
              />
            </div>
            <p className="text-[11px] text-muted-foreground">
              {t('audiobook.settings.pausesHint')}
            </p>
          </section>

          {/* Text cleanup */}
          <section className="space-y-4">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              {t('audiobook.settings.sections.text')}
            </h3>
            <div className="grid gap-x-8 gap-y-5 md:grid-cols-2">
              <div className="space-y-4">
                <Field
                  id="ab-stutter"
                  label={t('audiobook.settings.stutterStyle')}
                  hint={t('audiobook.settings.stutterHint')}
                >
                  <Select
                    value={draft.stutter_style}
                    onValueChange={(v) => change({ stutter_style: v as AudiobookStutterStyle })}
                  >
                    <SelectTrigger id="ab-stutter" className="h-9">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {STUTTER_STYLES.map((style) => (
                        <SelectItem key={style} value={style}>
                          {t(`audiobook.settings.stutter.${style}`)}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </Field>
                <ToggleField
                  id="ab-expand-numbers"
                  label={t('audiobook.settings.expandNumbers')}
                  hint={t('audiobook.settings.expandNumbersHint')}
                  checked={draft.expand_numbers}
                  onChange={(v) => change({ expand_numbers: v })}
                />
                <ToggleField
                  id="ab-expand-abbreviations"
                  label={t('audiobook.settings.expandAbbreviations')}
                  hint={t('audiobook.settings.expandAbbreviationsHint')}
                  checked={draft.expand_abbreviations}
                  onChange={(v) => change({ expand_abbreviations: v })}
                />
                <ToggleField
                  id="ab-split-headings"
                  label={t('audiobook.settings.splitHeadings')}
                  hint={t('audiobook.settings.splitHeadingsHint')}
                  checked={draft.split_fused_headings}
                  onChange={(v) => change({ split_fused_headings: v })}
                />
              </div>
              <div className="space-y-2">
                <Label className="text-xs font-medium">{t('audiobook.settings.lexicon')}</Label>
                <p className="text-[11px] leading-snug text-muted-foreground">
                  {t('audiobook.settings.lexiconHint')}
                </p>
                <LexiconEditor value={draft.lexicon} onChange={(lexicon) => change({ lexicon })} />
              </div>
            </div>
          </section>

          {/* Voice & sampling */}
          <section className="space-y-4">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              {t('audiobook.settings.sections.sampling')}
            </h3>
            <p className="text-[11px] text-muted-foreground">
              {t('audiobook.settings.samplingHint')}
            </p>
            <div className="grid gap-x-8 gap-y-5 md:grid-cols-4">
              <NumberField
                id="ab-temperature"
                label={t('audiobook.settings.temperature')}
                hint={t('audiobook.settings.temperatureHint')}
                value={draft.temperature}
                min={0.05}
                max={2}
                step={0.05}
                nullable
                placeholder={t('audiobook.settings.modelDefault')}
                onChange={(v) => change({ temperature: v })}
              />
              <NumberField
                id="ab-top-p"
                label={t('audiobook.settings.topP')}
                value={draft.top_p}
                min={0.05}
                max={1}
                step={0.05}
                nullable
                placeholder={t('audiobook.settings.modelDefault')}
                onChange={(v) => change({ top_p: v })}
              />
              <NumberField
                id="ab-top-k"
                label={t('audiobook.settings.topK')}
                value={draft.top_k}
                min={1}
                max={500}
                step={1}
                integer
                nullable
                placeholder={t('audiobook.settings.modelDefault')}
                onChange={(v) => change({ top_k: v })}
              />
              <NumberField
                id="ab-repetition-penalty"
                label={t('audiobook.settings.repetitionPenalty')}
                value={draft.repetition_penalty}
                min={1}
                max={2}
                step={0.01}
                nullable
                placeholder={t('audiobook.settings.modelDefault')}
                onChange={(v) => change({ repetition_penalty: v })}
              />
              <SeedField project={project} disabled={active} />
              <Field id="ab-batch-size" label={t('audiobook.settings.batchSize')}>
                <Select
                  value={String(draft.batch_size)}
                  onValueChange={(v) => change({ batch_size: Number(v) })}
                >
                  <SelectTrigger id="ab-batch-size" className="h-9">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {[1, 2, 3, 4].map((n) => (
                      <SelectItem key={n} value={String(n)}>
                        {n}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </Field>
              <NumberField
                id="ab-max-retries"
                label={t('audiobook.settings.maxRetries')}
                value={draft.max_retries}
                min={0}
                max={5}
                step={1}
                integer
                onChange={(v) => change({ max_retries: v ?? 0 })}
              />
              <div className="pt-6">
                <ToggleField
                  id="ab-validate-duration"
                  label={t('audiobook.settings.validateDuration')}
                  checked={draft.validate_duration}
                  onChange={(v) => change({ validate_duration: v })}
                />
              </div>
            </div>
            <p className="text-[11px] text-muted-foreground">
              {t('audiobook.settings.batchSizeHint')}
            </p>
          </section>

          {/* Expressiveness & accuracy */}
          <section className="space-y-4">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              {t('audiobook.settings.sections.expressiveness')}
            </h3>
            <p className="text-[11px] text-muted-foreground">
              {t('audiobook.settings.expressivenessIntro')}
            </p>
            <div className="grid gap-x-8 gap-y-5 md:grid-cols-3">
              <ToggleField
                id="ab-auto-temperature"
                label={t('audiobook.settings.autoTemperature')}
                hint={t('audiobook.settings.autoTemperatureHint')}
                checked={draft.auto_temperature}
                onChange={(v) => change({ auto_temperature: v })}
              />
              <Field
                id="ab-expressiveness"
                label={t('audiobook.settings.expressiveness')}
                value={`${draft.expressiveness.toFixed(2)} · ${t(`audiobook.settings.expressivenessLevels.${level}`)}`}
                className="md:col-span-2"
              >
                <Slider
                  id="ab-expressiveness"
                  value={[draft.expressiveness]}
                  min={0}
                  max={2}
                  step={0.05}
                  disabled={!draft.auto_temperature}
                  onValueChange={([next]) => {
                    if (next !== undefined) change({ expressiveness: next });
                  }}
                />
                <div className="flex justify-between text-[10px] text-muted-foreground">
                  {(['flat', 'natural', 'lively'] as const).map((name) => (
                    <span
                      key={name}
                      className={cn(level === name && 'font-medium text-foreground')}
                    >
                      {t(`audiobook.settings.expressivenessLevels.${name}`)}
                    </span>
                  ))}
                </div>
              </Field>
              <SliderField
                id="ab-temperature-base"
                label={t('audiobook.settings.temperatureBase')}
                hint={t('audiobook.settings.temperatureBaseHint')}
                value={draft.temperature_base}
                min={0.3}
                max={1.5}
                step={0.01}
                format={temp}
                disabled={!draft.auto_temperature}
                onChange={(v) => change({ temperature_base: v })}
              />
              <SliderField
                id="ab-temperature-min"
                label={t('audiobook.settings.temperatureMin')}
                value={draft.temperature_min}
                min={0.3}
                max={1.5}
                step={0.01}
                format={temp}
                disabled={!draft.auto_temperature}
                onChange={(v) => changeTemperatureRange('temperature_min', v)}
              />
              <SliderField
                id="ab-temperature-max"
                label={t('audiobook.settings.temperatureMax')}
                value={draft.temperature_max}
                min={0.3}
                max={1.5}
                step={0.01}
                format={temp}
                disabled={!draft.auto_temperature}
                onChange={(v) => changeTemperatureRange('temperature_max', v)}
              />
              <ToggleField
                id="ab-verify-whisper"
                label={t('audiobook.settings.verifyWhisper')}
                hint={t('audiobook.settings.verifyWhisperHint')}
                checked={draft.verify_with_whisper}
                onChange={(v) => change({ verify_with_whisper: v })}
              />
              <SliderField
                id="ab-max-wer"
                label={t('audiobook.settings.maxWer')}
                hint={t('audiobook.settings.maxWerHint')}
                value={draft.max_wer}
                min={0}
                max={0.5}
                step={0.01}
                format={(v) => `${Math.round(v * 100)}%`}
                disabled={!draft.verify_with_whisper}
                onChange={(v) => change({ max_wer: v })}
              />
            </div>
            <p className="text-[11px] text-muted-foreground">
              {t('audiobook.settings.temperatureRepresetHint')}
            </p>
          </section>

          {/* Output */}
          <section className="space-y-4">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              {t('audiobook.settings.sections.output')}
            </h3>
            <div className="grid gap-x-8 gap-y-5 md:grid-cols-3">
              <SliderField
                id="ab-target-lufs"
                label={t('audiobook.settings.targetLufs')}
                hint={t('audiobook.settings.targetLufsHint')}
                value={draft.target_lufs}
                min={-30}
                max={-10}
                step={0.5}
                format={(v) => `${v.toFixed(1)} LUFS`}
                onChange={(v) => change({ target_lufs: v })}
              />
              <Field id="ab-output-format" label={t('audiobook.settings.outputFormat')}>
                <Select
                  value={draft.output_format}
                  onValueChange={(v) => change({ output_format: v as AudiobookOutputFormat })}
                >
                  <SelectTrigger id="ab-output-format" className="h-9">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {OUTPUT_FORMATS.map((format) => (
                      <SelectItem key={format} value={format}>
                        {t(`audiobook.settings.formats.${format}`)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </Field>
              <div className="pt-6">
                <ToggleField
                  id="ab-apply-effects"
                  label={t('audiobook.settings.applyEffects')}
                  hint={t('audiobook.settings.applyEffectsHint')}
                  checked={draft.apply_profile_effects}
                  onChange={(v) => change({ apply_profile_effects: v })}
                />
              </div>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}

/** Project seed lives outside `settings`, so it is saved on its own. */
function SeedField({ project, disabled }: { project: AudiobookProjectDetail; disabled?: boolean }) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const updateProject = useUpdateAudiobookProject();

  return (
    <NumberField
      id="ab-seed"
      label={t('audiobook.settings.seed')}
      hint={t('audiobook.settings.seedHint')}
      value={project.seed}
      min={0}
      max={2147483647}
      step={1}
      integer
      disabled={disabled}
      onChange={(seed) => {
        if (seed === null) return;
        updateProject.mutate(
          { projectId: project.id, data: { seed } },
          {
            onError: (error) =>
              toast({
                title: t('audiobook.toast.settingsFailed'),
                description: error.message,
                variant: 'destructive',
              }),
          },
        );
      }}
    />
  );
}
