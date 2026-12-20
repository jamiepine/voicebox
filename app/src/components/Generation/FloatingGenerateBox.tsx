import { useMutation, useQuery } from '@tanstack/react-query';
import { useMatchRoute } from '@tanstack/react-router';
import { AnimatePresence, motion } from 'framer-motion';
import { Dices, ListPlus, Loader2, SlidersHorizontal, Sparkles, Wand2 } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Form, FormControl, FormField, FormItem, FormMessage } from '@/components/ui/form';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Textarea } from '@/components/ui/textarea';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import { ttsModelName } from '@/lib/constants/engines';
import {
  ALL_LANGUAGES,
  getLanguageOptionsForEngine,
  type LanguageCode,
} from '@/lib/constants/languages';
import { useEngineCapabilities } from '@/lib/hooks/useEngineCapabilities';
import { type GenerationFormValues, useGenerationForm } from '@/lib/hooks/useGenerationForm';
import { useProfile, useProfiles } from '@/lib/hooks/useProfiles';
import { describeCapability, isCapabilityUsable, useReadiness } from '@/lib/hooks/useReadiness';
import { useStory } from '@/lib/hooks/useStories';
import { cn } from '@/lib/utils/cn';
import {
  isPresetOnly,
  languagesFor,
  performedTags,
  supportsInstruct,
  tagsReadAloud,
} from '@/lib/utils/engineCapabilities';
import { formatEngineName } from '@/lib/utils/format';
import { isMacPlatform, matchesShortcut, SHORTCUTS, shortcutHint } from '@/lib/utils/shortcuts';
import { useGenerationStore } from '@/stores/generationStore';
import { useStoryStore } from '@/stores/storyStore';
import { useUIStore } from '@/stores/uiStore';
import { ComposerNotice, PresetVoicePicker, TagMenu, UnsupportedControl } from './ComposerControls';
import {
  applyEngineSelection,
  EngineModelSelector,
  isProfileCompatibleWithEngine,
} from './EngineModelSelector';
import { GenerationQueue, useGenerationQueue } from './GenerationQueue';
import { PARALINGUISTIC_TAGS, ParalinguisticInput } from './ParalinguisticInput';

const TAG_VOCABULARY = PARALINGUISTIC_TAGS.map((entry) => entry.tag.slice(1, -1));

interface FloatingGenerateBoxProps {
  isPlayerOpen?: boolean;
  showVoiceSelector?: boolean;
}

const SIZED_ENGINES = new Set<string>(['qwen', 'qwen_custom_voice', 'tada']);
const QWEN_ENGINES = new Set<string>(['qwen', 'qwen_custom_voice']);

export function FloatingGenerateBox({
  isPlayerOpen = false,
  showVoiceSelector = false,
}: FloatingGenerateBoxProps) {
  const { t, i18n } = useTranslation();
  const selectedProfileId = useUIStore((state) => state.selectedProfileId);
  const setSelectedProfileId = useUIStore((state) => state.setSelectedProfileId);
  const setSelectedEngine = useUIStore((state) => state.setSelectedEngine);
  const { data: profileDetail, isError: profileFailed } = useProfile(selectedProfileId || '');
  const { data: profiles } = useProfiles();
  const selectedProfile =
    profileDetail ??
    (profileFailed ? profiles?.find((profile) => profile.id === selectedProfileId) : undefined);
  const profileLoading = !!selectedProfileId && !selectedProfile && !profileFailed;
  const [isExpanded, setIsExpanded] = useState(false);
  const [isInstructExpanded, setIsInstructExpanded] = useState(false);
  const [selectedPresetId, setSelectedPresetId] = useState<string | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const matchRoute = useMatchRoute();
  const isStoriesRoute = matchRoute({ to: '/stories' });
  const selectedStoryId = useStoryStore((state) => state.selectedStoryId);
  const trackEditorHeight = useStoryStore((state) => state.trackEditorHeight);
  const { data: currentStory } = useStory(selectedStoryId);
  const addPendingStoryAdd = useGenerationStore((s) => s.addPendingStoryAdd);
  const { toast } = useToast();

  const composeMutation = useMutation({
    mutationFn: async () => {
      if (!selectedProfileId) throw new Error('No profile selected');
      return apiClient.composeWithPersonality(selectedProfileId);
    },
    onError: (err: Error) => {
      toast({
        title: t('generation.compose.failedTitle'),
        description: err.message || t('generation.compose.failedDescription'),
        variant: 'destructive',
      });
    },
  });

  // Fetch effect presets for the dropdown
  const { data: effectPresets } = useQuery({
    queryKey: ['effectPresets'],
    queryFn: () => apiClient.listEffectPresets(),
  });

  // Calculate if track editor is visible (on stories route with items)
  const hasTrackEditor = isStoriesRoute && currentStory && currentStory.items.length > 0;

  const { form, handleSubmit, isPending } = useGenerationForm({
    defaultValues: {
      language: (selectedProfile?.language as LanguageCode) || 'en',
      engine: (selectedProfile?.default_engine ??
        selectedProfile?.preset_engine ??
        'qwen') as GenerationFormValues['engine'],
      modelSize:
        (selectedProfile?.default_model_size as GenerationFormValues['modelSize']) || '1.7B',
    },
    onSuccess: async (generationId) => {
      setIsExpanded(false);
      // Defer the story add until TTS completes -- useGenerationProgress handles it
      if (isStoriesRoute && selectedStoryId && generationId) {
        addPendingStoryAdd(generationId, selectedStoryId);
      }
    },
    getEffectsChain: () => {
      if (!selectedPresetId) return undefined;
      // Profile's own effects chain (no matching preset)
      if (selectedPresetId === '_profile') {
        return selectedProfile?.effects_chain ?? undefined;
      }
      if (!effectPresets) return undefined;
      const preset = effectPresets.find((p) => p.id === selectedPresetId);
      return preset?.effects_chain;
    },
  });

  // Click away handler to collapse the box
  useEffect(() => {
    function handleClickOutside(event: MouseEvent) {
      const target = event.target as HTMLElement;

      // Don't collapse if clicking inside the container
      if (containerRef.current?.contains(target)) {
        return;
      }

      // Don't collapse if clicking on a Select dropdown (which renders in a portal)
      if (
        target.closest('[role="listbox"]') ||
        target.closest('[data-radix-popper-content-wrapper]')
      ) {
        return;
      }

      setIsExpanded(false);
    }

    if (isExpanded) {
      document.addEventListener('mousedown', handleClickOutside);
    }

    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
    };
  }, [isExpanded]);

  // Set first voice as default if none selected
  useEffect(() => {
    if (!selectedProfileId && profiles && profiles.length > 0) {
      setSelectedProfileId(profiles[0].id);
    }
  }, [selectedProfileId, profiles, setSelectedProfileId]);

  // Sync engine selection to global store so ProfileList can filter
  const watchedEngine = form.watch('engine');
  useEffect(() => {
    if (watchedEngine) {
      setSelectedEngine(watchedEngine);
    }
  }, [watchedEngine, setSelectedEngine]);

  // Speech readiness follows the model this box would generate with.
  const watchedModelSize = form.watch('modelSize');
  const setSelectedSpeechModel = useUIStore((state) => state.setSelectedSpeechModel);
  useEffect(() => {
    setSelectedSpeechModel(ttsModelName(watchedEngine, watchedModelSize));
  }, [watchedEngine, watchedModelSize, setSelectedSpeechModel]);
  const speech = useReadiness().get('speech');
  const speechBlocked = !isCapabilityUsable(speech);

  // Every engine-dependent control below reads from these, so switching the
  // model updates all of them in the same render.
  const engineCaps = useEngineCapabilities();
  const engine = watchedEngine || 'qwen';
  const caps = engineCaps.get(engine);
  const engineName = formatEngineName(engine, watchedModelSize);
  const instructSupported = supportsInstruct(caps, engine);
  const performed = performedTags(caps, engine, TAG_VOCABULARY);
  const presetOnly = isPresetOnly(caps);
  const watchedText = form.watch('text') || '';
  const readAloud = tagsReadAloud(watchedText, TAG_VOCABULARY, performed);
  const { activeCount, items: queueItems } = useGenerationQueue();

  function insertTag(tag: string) {
    const current = form.getValues('text') || '';
    const spacer = current && !/\s$/.test(current) ? ' ' : '';
    form.setValue('text', `${current}${spacer}${tag} `, { shouldDirty: true });
    setIsExpanded(true);
  }

  // Sync generation form language, engine, and effects with selected profile
  type EngineValue =
    | 'qwen'
    | 'luxtts'
    | 'chatterbox'
    | 'chatterbox_turbo'
    | 'tada'
    | 'kokoro'
    | 'qwen_custom_voice'
    | 'qwen_voice_design'
    | 'omnivoice'
    | 'zonos3';
  const appliedDefaultsKeyRef = useRef('');
  const appliedPinRef = useRef<{ engine: string; size: string } | null>(null);
  useEffect(() => {
    const defaultsKey = selectedProfile
      ? [
          selectedProfile.id,
          selectedProfile.language,
          selectedProfile.default_engine,
          selectedProfile.preset_engine,
          selectedProfile.default_model_size,
          selectedProfile.voice_type,
        ].join('|')
      : selectedProfileId
        ? appliedDefaultsKeyRef.current
        : '';
    if (defaultsKey !== appliedDefaultsKeyRef.current) {
      appliedDefaultsKeyRef.current = defaultsKey;
      if (selectedProfile?.language) {
        form.setValue('language', selectedProfile.language as LanguageCode);
      }
      const outgoingPin = selectedProfile ? appliedPinRef.current : null;
      // Auto-switch engine to match the profile
      const engine = selectedProfile?.default_engine ?? selectedProfile?.preset_engine;
      const pinnedSize = selectedProfile?.default_model_size;
      let pinApplied = false;
      if (engine) {
        form.setValue('engine', engine as EngineValue);
        if (pinnedSize && SIZED_ENGINES.has(engine)) {
          applyEngineSelection(form, `${engine}:${pinnedSize}`);
          pinApplied = true;
        }
      } else if (
        selectedProfile &&
        selectedProfile.voice_type !== 'preset' &&
        selectedProfile.voice_type !== 'designed'
      ) {
        // Cloned profile with no default — ensure a compatible (non-preset) engine.
        // Designed profiles are excluded: they always carry a design engine and
        // would be broken by a fallback to qwen.
        const currentEngine = form.getValues('engine');
        const presetEngines = new Set(['kokoro', 'qwen_custom_voice', 'qwen_voice_design']);
        if (currentEngine && presetEngines.has(currentEngine)) {
          form.setValue('engine', 'qwen');
        }
      }
      if (pinApplied && engine && pinnedSize) {
        appliedPinRef.current = { engine, size: pinnedSize };
      } else if (outgoingPin) {
        appliedPinRef.current = null;
        const activeEngine = form.getValues('engine');
        if (activeEngine && QWEN_ENGINES.has(activeEngine)) {
          const sessionSize = useUIStore.getState().selectedModelSize;
          const currentSize = form.getValues('modelSize');
          const nextSize =
            currentSize === '0.6B' && outgoingPin.size !== '0.6B'
              ? '0.6B'
              : sessionSize === '0.6B'
                ? '0.6B'
                : '1.7B';
          applyEngineSelection(form, `${activeEngine}:${nextSize}`);
        } else if (activeEngine === 'tada') {
          applyEngineSelection(
            form,
            (selectedProfile?.language ?? form.getValues('language')) === 'en'
              ? 'tada:1B'
              : 'tada:3B',
          );
        } else {
          form.setValue('modelSize', undefined as unknown as GenerationFormValues['modelSize']);
        }
      }
      if (
        form.getValues('engine') === 'tada' &&
        form.getValues('modelSize') === '1B' &&
        form.getValues('language') !== 'en'
      ) {
        applyEngineSelection(form, 'tada:3B');
      }
    }
    // Pre-fill effects from profile defaults
    if (
      selectedProfile?.effects_chain &&
      selectedProfile.effects_chain.length > 0 &&
      effectPresets
    ) {
      // Try to match against a known preset
      const profileChainJson = JSON.stringify(selectedProfile.effects_chain);
      const matchingPreset = effectPresets.find(
        (p) => JSON.stringify(p.effects_chain) === profileChainJson,
      );
      if (matchingPreset) {
        setSelectedPresetId(matchingPreset.id);
      } else {
        // No matching preset — use special value to pass profile chain directly
        setSelectedPresetId('_profile');
      }
    } else if (
      selectedProfile &&
      (!selectedProfile.effects_chain || selectedProfile.effects_chain.length === 0)
    ) {
      setSelectedPresetId(null);
    }
    // Persona toggle only applies when the profile has a personality prompt.
    if (selectedProfile && !selectedProfile.personality?.trim()) {
      form.setValue('personality', false);
    }
  }, [selectedProfile, selectedProfileId, effectPresets, form]);

  // Auto-resize textarea based on content (only when expanded)
  useEffect(() => {
    if (!isExpanded) {
      // Reset textarea height after collapse animation completes
      const timeoutId = setTimeout(() => {
        const textarea = textareaRef.current;
        if (textarea) {
          textarea.style.height = '32px';
          textarea.style.overflowY = 'hidden';
        }
      }, 200); // Wait for animation to complete
      return () => clearTimeout(timeoutId);
    }

    const textarea = textareaRef.current;
    if (!textarea) return;

    const adjustHeight = () => {
      textarea.style.height = 'auto';
      const scrollHeight = textarea.scrollHeight;
      const minHeight = 100; // Expanded minimum
      const maxHeight = 300; // Max height in pixels
      const targetHeight = Math.max(minHeight, Math.min(scrollHeight, maxHeight));
      textarea.style.height = `${targetHeight}px`;

      // Show scrollbar if content exceeds max height
      if (scrollHeight > maxHeight) {
        textarea.style.overflowY = 'auto';
      } else {
        textarea.style.overflowY = 'hidden';
      }
    };

    // Small delay to let framer animation complete
    const timeoutId = setTimeout(() => {
      adjustHeight();
    }, 200);

    // Adjust on mount and when value changes
    adjustHeight();

    // Watch for input changes
    textarea.addEventListener('input', adjustHeight);

    return () => {
      clearTimeout(timeoutId);
      textarea.removeEventListener('input', adjustHeight);
    };
  }, [isExpanded]);

  // The profile list greys out voices the selected model can't use, but the
  // selection itself survives a model switch -- e.g. a Kokoro preset voice with
  // TADA picked -- and generating then failed on the server.
  const profileUnsupported =
    !!selectedProfile &&
    !!watchedEngine &&
    !isProfileCompatibleWithEngine(selectedProfile, watchedEngine);

  const profileVoiceType = selectedProfile?.voice_type || 'cloned';
  const unsupportedProfileNotice = profileUnsupported
    ? profileVoiceType === 'preset'
      ? {
          text: t('generation.capabilities.presetOtherEngine', {
            name: selectedProfile?.name,
            engine: formatEngineName(selectedProfile?.preset_engine ?? undefined),
          }),
          capability: undefined,
        }
      : profileVoiceType === 'designed'
        ? {
            text: t('generation.capabilities.designUnsupported', { engine: engineName }),
            capability: 'design' as const,
          }
        : {
            text: t('generation.capabilities.cloningUnsupported', { engine: engineName }),
            capability: 'cloning' as const,
          }
    : null;

  const submitLabel = isPending
    ? t('generation.button.generating')
    : !selectedProfileId
      ? t('generation.button.selectFirst')
      : profileUnsupported
        ? t('generation.button.unsupportedProfile')
        : speechBlocked
          ? (speech && describeCapability(t, i18n.language, speech)) ||
            t('readiness.status.needsAttention')
          : activeCount > 0
            ? t('generation.button.addToQueue', { count: activeCount })
            : t('generation.button.generate');

  async function onSubmit(data: Parameters<typeof handleSubmit>[0]) {
    if (profileUnsupported || speechBlocked || profileLoading) return;
    await handleSubmit(data, selectedProfileId);
  }

  const submitEnabled =
    !isPending && !!selectedProfileId && !profileUnsupported && !speechBlocked && !profileLoading;
  const showGenerateHint = submitEnabled && isExpanded;
  const generateHint = shortcutHint(SHORTCUTS.generate);
  const generateKeyShortcut = isMacPlatform() ? 'Meta+Enter' : 'Control+Enter';

  // Mod+Enter generates from any field in the box: script, instruct, or the
  // tag editor. Fields that already consumed the key (an open tag menu) win.
  function handleFormKeyDown(event: React.KeyboardEvent<HTMLFormElement>) {
    if (event.defaultPrevented || event.nativeEvent.isComposing) return;
    if (!matchesShortcut(event.nativeEvent, SHORTCUTS.generate)) return;
    event.preventDefault();
    if (event.repeat || isPending) return;
    void form.handleSubmit(onSubmit)();
  }

  // The command palette asks for the script box to be focused once this screen is up.
  const composerFocusRequested = useUIStore((state) => state.composerFocusRequested);
  const setComposerFocusRequested = useUIStore((state) => state.setComposerFocusRequested);
  useEffect(() => {
    if (!composerFocusRequested || profiles === undefined) return;
    // The request is cleared inside the frame, not before it, so the re-render
    // the store update causes does not cancel the frame. It also waits a frame
    // for the field, which is disabled until a voice is picked.
    const frame = requestAnimationFrame(() => {
      setComposerFocusRequested(false);
      if (!selectedProfileId) return;
      containerRef.current
        ?.querySelector<HTMLElement>('textarea, [contenteditable="true"]')
        ?.focus();
    });
    return () => cancelAnimationFrame(frame);
  }, [composerFocusRequested, profiles, selectedProfileId, setComposerFocusRequested]);

  return (
    <motion.div
      ref={containerRef}
      className={cn(
        'fixed',
        isStoriesRoute
          ? // Aligned with StoryContent: sidebar + list width + gap (tab bleeds with -mx-8)
            'left-[calc(var(--sidebar-width,5rem)+360px+1.5rem)] right-8'
          : 'left-[calc(var(--sidebar-width,5rem)+2rem)] right-8 lg:right-auto lg:w-[calc((100%-var(--sidebar-width,5rem)-4rem)/2-1rem)]',
      )}
      style={{
        // On stories route: offset by track editor height when visible
        // On other routes: offset by audio player height when visible
        bottom: hasTrackEditor
          ? `${trackEditorHeight + 24}px`
          : isPlayerOpen
            ? 'calc(7rem + 1.5rem)'
            : '1.5rem',
      }}
    >
      {queueItems.length > 0 && (
        <div className="flex justify-end mb-2 pr-4">
          <GenerationQueue />
        </div>
      )}
      <motion.div
        className="bg-background/30 backdrop-blur-2xl border border-accent/20 rounded-[2rem] shadow-2xl hover:bg-background/40 hover:border-accent/20 transition-all duration-300 p-3"
        transition={{ duration: 0.6, ease: 'easeInOut' }}
      >
        <Form {...form}>
          <form onSubmit={form.handleSubmit(onSubmit)} onKeyDown={handleFormKeyDown}>
            <div className="flex gap-2">
              <motion.div className="flex-1" transition={{ duration: 0.3, ease: 'easeOut' }}>
                <FormField
                  control={form.control}
                  name="text"
                  render={({ field }) => (
                    <FormItem>
                      <FormControl>
                        <motion.div
                          animate={{
                            height: isExpanded ? 'auto' : '32px',
                          }}
                          transition={{ duration: 0.15, ease: 'easeOut' }}
                          style={{ overflow: 'hidden' }}
                        >
                          {performed.size > 0 ? (
                            <ParalinguisticInput
                              value={field.value}
                              onChange={field.onChange}
                              placeholder={
                                isStoriesRoute && currentStory
                                  ? t('generation.placeholder.storyWithEffects', {
                                      name: currentStory.name,
                                    })
                                  : selectedProfile
                                    ? t('generation.placeholder.effectsHint')
                                    : t('generation.placeholder.selectVoice')
                              }
                              className="px-3 py-2 resize-none bg-transparent border-none focus-visible:ring-0 focus-visible:ring-offset-0 focus:outline-none focus:ring-0 outline-none ring-0 rounded-2xl text-sm w-full"
                              style={{
                                minHeight: isExpanded ? '100px' : '32px',
                                maxHeight: '300px',
                                overflowY: 'auto',
                              }}
                              disabled={!selectedProfileId}
                              onClick={() => setIsExpanded(true)}
                              onFocus={() => setIsExpanded(true)}
                            />
                          ) : (
                            <Textarea
                              {...field}
                              ref={(node: HTMLTextAreaElement | null) => {
                                textareaRef.current = node;
                                if (typeof field.ref === 'function') {
                                  field.ref(node);
                                }
                              }}
                              placeholder={
                                isStoriesRoute && currentStory
                                  ? t('generation.placeholder.story', { name: currentStory.name })
                                  : selectedProfile
                                    ? t('generation.placeholder.profile', {
                                        name: selectedProfile.name,
                                      })
                                    : t('generation.placeholder.selectVoice')
                              }
                              className="resize-none bg-transparent border-none focus-visible:ring-0 focus-visible:ring-offset-0 focus:outline-none focus:ring-0 outline-none ring-0 rounded-2xl text-sm placeholder:text-muted-foreground/60 w-full"
                              style={{
                                minHeight: isExpanded ? '100px' : '32px',
                                maxHeight: '300px',
                              }}
                              disabled={!selectedProfileId}
                              onClick={() => setIsExpanded(true)}
                              onFocus={() => setIsExpanded(true)}
                            />
                          )}
                        </motion.div>
                      </FormControl>
                      <FormMessage className="text-xs" />
                    </FormItem>
                  )}
                />
              </motion.div>

              <div className="flex items-start gap-2 shrink-0">
                {/* Compose — fills the textarea with a fresh in-character line. */}
                <AnimatePresence>
                  {selectedProfile?.personality?.trim() && (
                    <motion.div
                      initial={{ opacity: 0, scale: 0.8 }}
                      animate={{ opacity: 1, scale: 1 }}
                      exit={{ opacity: 0, scale: 0.8 }}
                      transition={{ duration: 0.2 }}
                    >
                      <div className="group relative">
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon"
                          disabled={composeMutation.isPending || !selectedProfileId}
                          onClick={async () => {
                            const result = await composeMutation.mutateAsync();
                            form.setValue('text', result.text, { shouldDirty: true });
                            setIsExpanded(true);
                          }}
                          className="h-10 w-10 rounded-full bg-card border border-border hover:bg-background/50 transition-all duration-200"
                          aria-label={t('generation.compose.ariaLabel')}
                        >
                          {composeMutation.isPending ? (
                            <Loader2 className="h-4 w-4 animate-spin" />
                          ) : (
                            <Dices className="h-4 w-4" />
                          )}
                        </Button>
                        <span className="pointer-events-none absolute bottom-full left-1/2 -translate-x-1/2 mb-2 whitespace-nowrap rounded-md bg-popover px-3 py-1.5 text-xs text-popover-foreground border border-border opacity-0 transition-opacity group-hover:opacity-100 z-[9999]">
                          {t('generation.compose.tooltip')}
                        </span>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>

                {/* Persona — rewrite input through the profile's personality LLM before TTS. */}
                <AnimatePresence>
                  {selectedProfile?.personality?.trim() && (
                    <motion.div
                      initial={{ opacity: 0, scale: 0.8 }}
                      animate={{ opacity: 1, scale: 1 }}
                      exit={{ opacity: 0, scale: 0.8 }}
                      transition={{ duration: 0.2 }}
                    >
                      <FormField
                        control={form.control}
                        name="personality"
                        render={({ field }) => {
                          const active = !!field.value;
                          return (
                            <FormItem className="space-y-0">
                              <FormControl>
                                <div className="group relative">
                                  <Button
                                    type="button"
                                    variant="ghost"
                                    size="icon"
                                    onClick={() => field.onChange(!active)}
                                    className={cn(
                                      'h-10 w-10 rounded-full transition-all duration-200',
                                      active
                                        ? 'bg-accent text-accent-foreground border border-accent hover:bg-accent/90'
                                        : 'bg-card border border-border hover:bg-background/50',
                                    )}
                                    aria-label={active ? t('generation.persona.ariaLabelActive') : t('generation.persona.ariaLabelInactive')}
                                    aria-pressed={active}
                                  >
                                    <Wand2 className="h-4 w-4" />
                                  </Button>
                                  <span className="pointer-events-none absolute bottom-full left-1/2 -translate-x-1/2 mb-2 whitespace-nowrap rounded-md bg-popover px-3 py-1.5 text-xs text-popover-foreground border border-border opacity-0 transition-opacity group-hover:opacity-100 z-[9999]">
                                    {active ? t('generation.persona.tooltipActive') : t('generation.persona.tooltipInactive')}
                                  </span>
                                </div>
                              </FormControl>
                            </FormItem>
                          );
                        }}
                      />
                    </motion.div>
                  )}
                </AnimatePresence>

                {/* Paralinguistic tags — greyed per tag when this engine would read them aloud */}
                <AnimatePresence>
                  {isExpanded && (
                    <motion.div
                      initial={{ opacity: 0, scale: 0.8 }}
                      animate={{ opacity: 1, scale: 1 }}
                      exit={{ opacity: 0, scale: 0.8 }}
                      transition={{ duration: 0.2 }}
                    >
                      <TagMenu
                        engineName={engineName}
                        vocabulary={PARALINGUISTIC_TAGS}
                        performed={performed}
                        onInsert={insertTag}
                      />
                    </motion.div>
                  )}
                </AnimatePresence>

                {/* Instruct — disabled with the reason on engines that would drop it */}
                <AnimatePresence>
                  {isExpanded && !instructSupported && (
                    <motion.div
                      initial={{ opacity: 0, scale: 0.8 }}
                      animate={{ opacity: 1, scale: 1 }}
                      exit={{ opacity: 0, scale: 0.8 }}
                      transition={{ duration: 0.2 }}
                    >
                      <UnsupportedControl
                        icon={SlidersHorizontal}
                        label={t('generation.instruct.tooltip')}
                        reason={t(
                          engine === 'qwen'
                            ? 'generation.capabilities.instructUnsupportedQwenBase'
                            : 'generation.capabilities.instructUnsupported',
                          { engine: engineName },
                        )}
                        capability="instruct"
                      />
                    </motion.div>
                  )}
                  {isExpanded && instructSupported && (
                    <motion.div
                      initial={{ opacity: 0, scale: 0.8 }}
                      animate={{ opacity: 1, scale: 1 }}
                      exit={{ opacity: 0, scale: 0.8 }}
                      transition={{ duration: 0.2 }}
                    >
                      <div className="group relative">
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon"
                          onClick={() => setIsInstructExpanded((prev) => !prev)}
                          className={cn(
                            'h-10 w-10 rounded-full transition-all duration-200',
                            isInstructExpanded
                              ? 'bg-accent text-accent-foreground border border-accent hover:bg-accent/90'
                              : 'bg-card border border-border hover:bg-background/50',
                          )}
                          aria-label={
                            isInstructExpanded
                              ? t('generation.instruct.hide')
                              : t('generation.instruct.show')
                          }
                          aria-pressed={isInstructExpanded}
                        >
                          <SlidersHorizontal className="h-4 w-4" />
                        </Button>
                        <span className="pointer-events-none absolute bottom-full left-1/2 -translate-x-1/2 mb-2 whitespace-nowrap rounded-md bg-popover px-3 py-1.5 text-xs text-popover-foreground border border-border opacity-0 transition-opacity group-hover:opacity-100 z-[9999]">
                          {t('generation.instruct.tooltip')}
                        </span>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>

                <div className="group relative">
                  <Button
                    type="submit"
                    disabled={
                      isPending ||
                      !selectedProfileId ||
                      profileUnsupported ||
                      speechBlocked ||
                      profileLoading
                    }
                    className={cn(
                      'h-10 rounded-full bg-accent hover:bg-accent/90 hover:scale-105 text-accent-foreground shadow-lg hover:shadow-accent/50 transition-all duration-200',
                      showGenerateHint ? 'gap-2 px-3.5' : 'w-10',
                    )}
                    size={showGenerateHint ? 'default' : 'icon'}
                    aria-label={submitLabel}
                    aria-keyshortcuts={generateKeyShortcut}
                  >
                    {isPending ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : activeCount > 0 ? (
                      <ListPlus className="h-4 w-4" />
                    ) : (
                      <Sparkles className="h-4 w-4" />
                    )}
                    {showGenerateHint && (
                      <span className="text-[11px] font-medium opacity-80" aria-hidden>
                        {generateHint}
                      </span>
                    )}
                  </Button>
                  <span className="pointer-events-none absolute bottom-full left-1/2 -translate-x-1/2 mb-2 w-max max-w-xs text-center rounded-md bg-popover px-3 py-1.5 text-xs text-popover-foreground border border-border opacity-0 transition-opacity group-hover:opacity-100 z-[9999]">
                    {submitLabel}
                    {submitEnabled && (
                      <span className="ml-2 text-muted-foreground">{generateHint}</span>
                    )}
                  </span>
                </div>
              </div>
            </div>

            {/* Additive instruct textarea — shown below main text when toggle is on and engine supports it */}
            <AnimatePresence>
              {isInstructExpanded && instructSupported && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={{ duration: 0.2, ease: 'easeOut' }}
                  className="overflow-hidden"
                >
                  <FormField
                    control={form.control}
                    name="instruct"
                    render={({ field }) => (
                      <FormItem className="mt-2">
                        <FormControl>
                          <Textarea
                            {...field}
                            placeholder={
                              form.watch('engine') === 'omnivoice'
                                ? t('generation.instruct.placeholderOmnivoice')
                                : t('generation.instruct.placeholder')
                            }
                            className="resize-none bg-transparent border border-accent/20 focus-visible:ring-1 focus-visible:ring-accent/40 rounded-2xl text-sm placeholder:text-muted-foreground/60 w-full px-3 py-2"
                            style={{ minHeight: '60px', maxHeight: '160px' }}
                            maxLength={500}
                          />
                        </FormControl>
                        <FormMessage className="text-xs" />
                      </FormItem>
                    )}
                  />
                </motion.div>
              )}
            </AnimatePresence>

            {unsupportedProfileNotice && (
              <ComposerNotice capability={unsupportedProfileNotice.capability}>
                {unsupportedProfileNotice.text}
              </ComposerNotice>
            )}
            {readAloud.length > 0 && (
              <ComposerNotice capability="tags">
                {t('generation.capabilities.tagsReadAloud', {
                  count: readAloud.length,
                  tags: readAloud.map((tag) => `[${tag}]`).join(' '),
                  engine: engineName,
                })}
              </ComposerNotice>
            )}

            <AnimatePresence>
              <motion.div
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.3, ease: 'easeOut' }}
                className=" mt-3"
              >
                {presetOnly && (
                  <div className="mb-2">
                    <PresetVoicePicker engine={engine} engineName={engineName} />
                  </div>
                )}
                <div className="flex items-center gap-2">
                  {showVoiceSelector && !presetOnly && (
                    <div className="flex-1">
                      <Select
                        value={selectedProfileId || ''}
                        onValueChange={(value) => setSelectedProfileId(value || null)}
                      >
                        <SelectTrigger className="h-8 text-xs bg-card border-border rounded-full hover:bg-background/50 transition-all w-full">
                          <SelectValue placeholder={t('generation.voiceSelector.placeholder')} />
                        </SelectTrigger>
                        <SelectContent side="top">
                          {profiles?.map((profile) => (
                            <SelectItem key={profile.id} value={profile.id} className="text-xs">
                              {profile.name}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </div>
                  )}

                  <FormField
                    control={form.control}
                    name="language"
                    render={({ field }) => {
                      const serverLangs = languagesFor(caps, watchedModelSize);
                      const engineLangs = serverLangs
                        ? serverLangs
                            .filter((code): code is LanguageCode => code in ALL_LANGUAGES)
                            .map((code) => ({ value: code, label: ALL_LANGUAGES[code] }))
                        : getLanguageOptionsForEngine(engine);
                      return (
                        <FormItem className="flex-1 space-y-0">
                          <Select onValueChange={field.onChange} value={field.value}>
                            <FormControl>
                              <SelectTrigger className="h-8 text-xs bg-card border-border rounded-full hover:bg-background/50 transition-all">
                                <SelectValue />
                              </SelectTrigger>
                            </FormControl>
                            <SelectContent side="top">
                              {engineLangs.map((lang) => (
                                <SelectItem key={lang.value} value={lang.value} className="text-xs">
                                  {lang.label}
                                </SelectItem>
                              ))}
                            </SelectContent>
                          </Select>
                          <FormMessage className="text-xs" />
                        </FormItem>
                      );
                    }}
                  />

                  <FormItem className="flex-1 space-y-0">
                    <EngineModelSelector
                      form={form}
                      compact
                      selectedProfile={selectedProfile}
                      suspendAutoSize={profileLoading}
                      onManualSelect={() => {
                        appliedPinRef.current = null;
                      }}
                    />
                  </FormItem>

                  <FormItem className="flex-1 space-y-0">
                    <Select
                      value={selectedPresetId || 'none'}
                      onValueChange={(value) =>
                        setSelectedPresetId(value === 'none' ? null : value)
                      }
                    >
                      <SelectTrigger className="h-8 text-xs bg-card border-border rounded-full hover:bg-background/50 transition-all">
                        <SelectValue placeholder={t('generation.effects.none')} />
                      </SelectTrigger>
                      <SelectContent side="top">
                        <SelectItem value="none" className="text-xs">
                          {t('generation.effects.none')}
                        </SelectItem>
                        {selectedProfile?.effects_chain &&
                          selectedProfile.effects_chain.length > 0 && (
                            <SelectItem value="_profile" className="text-xs">
                              {t('generation.effects.profileDefault')}
                            </SelectItem>
                          )}
                        {effectPresets?.map((preset) => (
                          <SelectItem key={preset.id} value={preset.id} className="text-xs">
                            {preset.name}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </FormItem>
                </div>
              </motion.div>
            </AnimatePresence>
          </form>
        </Form>
      </motion.div>
    </motion.div>
  );
}
