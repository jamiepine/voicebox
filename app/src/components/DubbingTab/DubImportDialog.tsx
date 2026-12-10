import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useNavigate } from '@tanstack/react-router';
import { ChevronDown, Clapperboard, FileAudio, FileText, Loader2, Upload, X } from 'lucide-react';
import { type ReactNode, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { MultiSelect } from '@/components/ui/multi-select';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Toggle } from '@/components/ui/toggle';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import type { DubBackgroundMode, DubOptions, DubProjectCreate } from '@/lib/api/types';
import {
  PARAKEET_MODEL,
  sttModelLabel,
  sttSupportsLanguage,
  WHISPER_SIZES,
} from '@/lib/constants/stt';
import {
  DUB_LANGUAGE_CODES,
  dubLanguageName,
  formatBytes,
  useDubCapabilities,
} from '@/lib/hooks/useDub';
import { useEngineCapabilities } from '@/lib/hooks/useEngineCapabilities';
import { useProfiles } from '@/lib/hooks/useProfiles';
import { cn } from '@/lib/utils/cn';
import { languagesVoiceCannotSpeak } from '@/lib/utils/engineCapabilities';
import { formatDuration } from '@/lib/utils/format';
import { usePlatform } from '@/platform/PlatformContext';
import { type DubSource, isDubMedia, isVideoName } from './dubSource';

const AUTO = 'auto';

interface DubImportDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  source: DubSource | null;
  onSourceChange: (source: DubSource | null) => void;
  onBrowse: () => void;
}

export function DubImportDialog({
  open,
  onOpenChange,
  source,
  onSourceChange,
  onBrowse,
}: DubImportDialogProps) {
  const { t, i18n } = useTranslation();
  const { toast } = useToast();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const platform = usePlatform();
  const isTauri = platform.metadata.isTauri;
  const { data: caps } = useDubCapabilities();
  const { data: profiles } = useProfiles();
  const engines = useEngineCapabilities();

  const [spoken, setSpoken] = useState<string>(AUTO);
  const [targets, setTargets] = useState<string[]>([]);
  const [keepBackground, setKeepBackground] = useState(true);
  const [voiceOver, setVoiceOver] = useState(false);
  const [subtitles, setSubtitles] = useState<{ name: string; text: string } | null>(null);
  const [subtitleRole, setSubtitleRole] = useState<'source' | 'target'>('source');
  const [subtitleLanguage, setSubtitleLanguage] = useState<string>('');
  const [voiceMode, setVoiceMode] = useState<'clone' | 'library'>('clone');
  const [profileId, setProfileId] = useState<string>('');
  const [consent, setConsent] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const [whisperModel, setWhisperModel] = useState<string>(AUTO);
  const [translationModel, setTranslationModel] = useState<DubOptions['translation_model']>('4B');
  const [fitAuto, setFitAuto] = useState(true);
  const [dragging, setDragging] = useState(false);
  const subtitleInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) {
      setConsent(false);
      setSubtitles(null);
    }
  }, [open]);

  const languageOptions = useMemo(
    () =>
      DUB_LANGUAGE_CODES.map((code) => ({
        value: code,
        label: dubLanguageName(code, i18n.language),
      })).sort((a, b) => a.label.localeCompare(b.label)),
    [i18n.language],
  );

  const separation = caps?.separation;
  const separationReady = !!separation?.installed;
  const background: DubBackgroundMode = !keepBackground
    ? 'voice_only'
    : voiceOver && !separationReady
      ? 'voice_over'
      : 'separate';

  const installSeparation = useMutation({
    mutationFn: () => apiClient.installDubModel(separation?.name ?? ''),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['dub', 'capabilities'] }),
  });

  const subtitleLanguageValid = targets.includes(subtitleLanguage)
    ? subtitleLanguage
    : targets.length === 1
      ? targets[0]
      : '';

  useEffect(() => {
    if (subtitleLanguage && !targets.includes(subtitleLanguage)) setSubtitleLanguage('');
  }, [targets, subtitleLanguage]);

  const voiceGaps = useMemo(
    () =>
      new Map(
        (profiles ?? []).map((profile) => [
          profile.id,
          languagesVoiceCannotSpeak(profile, engines, targets),
        ]),
      ),
    [profiles, engines, targets],
  );
  const profileGaps = voiceMode === 'library' && profileId ? (voiceGaps.get(profileId) ?? []) : [];

  const create = useMutation({
    mutationFn: () => {
      if (!source) throw new Error(t('dubbing.import.unsupported'));
      const body: DubProjectCreate = {
        source_language: spoken === AUTO ? null : spoken,
        target_languages: targets,
        options: {
          background,
          voice: voiceMode,
          voice_profile_id: voiceMode === 'library' ? profileId : null,
          whisper_model: whisperModel === AUTO ? null : whisperModel,
          fit_auto: fitAuto,
          translation_model: translationModel,
        },
        subtitles: subtitles
          ? {
              text: subtitles.text,
              role: subtitleRole,
              language: subtitleRole === 'target' ? subtitleLanguageValid : null,
            }
          : null,
        consent,
      };
      if (source.kind === 'path') {
        return apiClient.createDubProject({ ...body, path: source.path });
      }
      return apiClient.createDubProject(body, source.file);
    },
    onSuccess: ({ project }) => {
      queryClient.invalidateQueries({ queryKey: ['dub', 'projects'] });
      onOpenChange(false);
      navigate({ to: '/dubbing/$projectId', params: { projectId: project.id } });
    },
    onError: (err: Error) =>
      toast({
        title: t('dubbing.import.failed'),
        description: err.message,
        variant: 'destructive',
      }),
  });

  const blocker = !source
    ? null
    : targets.length === 0
      ? t('dubbing.import.needsTarget')
      : voiceMode === 'library' && !profileId
        ? t('dubbing.import.needsVoice')
        : profileGaps.length > 0
          ? t('dubbing.import.voiceCantSpeak', {
              languages: profileGaps.map((code) => dubLanguageName(code, i18n.language)).join(', '),
            })
          : subtitles && subtitleRole === 'target' && !subtitleLanguageValid
            ? t('dubbing.import.needsSubtitleLanguage')
            : null;

  const canStart = !!source && !blocker && consent && !create.isPending;

  const readSubtitles = async (file: File) => {
    setSubtitles({ name: file.name, text: await file.text() });
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[90vh] max-w-2xl overflow-y-auto">
        <DialogHeader>
          <DialogTitle>{t('dubbing.import.title')}</DialogTitle>
          <DialogDescription>{t('dubbing.import.description')}</DialogDescription>
        </DialogHeader>

        {source ? (
          <SourceSummary source={source} onReplace={onBrowse} />
        ) : (
          <button
            type="button"
            onClick={onBrowse}
            onDragOver={(event) => {
              event.preventDefault();
              if (!isTauri) setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              event.stopPropagation();
              setDragging(false);
              const file = Array.from(event.dataTransfer.files).find((f) => isDubMedia(f.name));
              if (file) onSourceChange({ kind: 'file', file, name: file.name });
              else if (event.dataTransfer.files.length > 0)
                toast({ title: t('dubbing.import.unsupported'), variant: 'destructive' });
            }}
            className={cn(
              'flex w-full flex-col items-center gap-2 rounded-xl border-2 border-dashed px-6 py-8 transition-colors',
              dragging
                ? 'border-accent bg-accent/5'
                : 'border-border hover:border-muted-foreground/40',
            )}
          >
            <Upload className="h-6 w-6 text-muted-foreground" />
            <span className="text-sm">
              {t('dubbing.import.dropHint')}{' '}
              <span className="text-accent">{t('dubbing.import.chooseFile').toLowerCase()}</span>
            </span>
            <span className="text-xs text-muted-foreground">{t('dubbing.empty.formats')}</span>
          </button>
        )}

        <div className="grid grid-cols-2 gap-4">
          <Field label={t('dubbing.import.spokenLanguage')}>
            <Select
              value={spoken}
              onValueChange={(value) => {
                setSpoken(value);
                // Parakeet only knows 25 European languages; fall back to the best Whisper.
                if (!sttSupportsLanguage(whisperModel, value)) setWhisperModel(AUTO);
              }}
            >
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={AUTO}>{t('dubbing.import.autoDetect')}</SelectItem>
                {languageOptions.map((option) => (
                  <SelectItem key={option.value} value={option.value}>
                    {option.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <Field label={t('dubbing.import.targetLanguages')}>
            <MultiSelect
              options={languageOptions.filter((option) => option.value !== spoken)}
              value={targets}
              onChange={setTargets}
              placeholder={t('dubbing.import.targetPlaceholder')}
              className="h-10 w-full"
            />
          </Field>
        </div>

        <div className="space-y-2 rounded-lg border p-3">
          <div className="flex items-center justify-between gap-4">
            <div>
              <div className="text-sm font-medium">{t('dubbing.import.keepBackground')}</div>
              <div className="text-xs text-muted-foreground">
                {keepBackground
                  ? t('dubbing.import.keepBackgroundHint')
                  : t('dubbing.import.voiceOnlyHint')}
              </div>
            </div>
            <Toggle checked={keepBackground} onCheckedChange={setKeepBackground} />
          </div>
          {keepBackground && separation && !separationReady && (
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
              {voiceOver ? (
                <>
                  <span>{t('dubbing.import.voiceOverOn')}</span>
                  <button
                    type="button"
                    className="text-accent hover:underline"
                    onClick={() => setVoiceOver(false)}
                  >
                    {t('dubbing.import.useSeparation')}
                  </button>
                </>
              ) : (
                <>
                  <span>{t('dubbing.import.separationMissing', { size: separation.size_mb })}</span>
                  {separation.installing || installSeparation.isPending ? (
                    <span className="inline-flex items-center gap-1">
                      <Loader2 className="h-3 w-3 animate-spin" />
                      {t('dubbing.readiness.installing')}
                    </span>
                  ) : (
                    <button
                      type="button"
                      className="text-accent hover:underline"
                      onClick={() => installSeparation.mutate()}
                    >
                      {t('dubbing.import.installSeparation')}
                    </button>
                  )}
                  <button
                    type="button"
                    className="text-accent hover:underline"
                    onClick={() => setVoiceOver(true)}
                  >
                    {t('dubbing.import.useVoiceOver')}
                  </button>
                </>
              )}
            </div>
          )}
        </div>

        <div className="space-y-2 rounded-lg border p-3">
          <div className="flex items-center justify-between gap-4">
            <div>
              <div className="text-sm font-medium">{t('dubbing.import.subtitles')}</div>
              <div className="text-xs text-muted-foreground">
                {t('dubbing.import.subtitlesHint')}
              </div>
            </div>
            {subtitles ? (
              <div className="flex min-w-0 items-center gap-2 text-xs">
                <FileText className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                <span className="truncate">{subtitles.name}</span>
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-7 w-7"
                  onClick={() => setSubtitles(null)}
                  aria-label={t('dubbing.import.removeSubtitles')}
                >
                  <X />
                </Button>
              </div>
            ) : (
              <Button variant="outline" size="sm" onClick={() => subtitleInputRef.current?.click()}>
                {t('dubbing.import.addSubtitles')}
              </Button>
            )}
            <input
              ref={subtitleInputRef}
              type="file"
              accept=".srt,.vtt"
              className="hidden"
              onChange={(event) => {
                const file = event.target.files?.[0];
                event.target.value = '';
                if (file) readSubtitles(file);
              }}
            />
          </div>
          {subtitles && (
            <div className="grid grid-cols-2 gap-3">
              <Field label={t('dubbing.import.subtitlesRole')}>
                <Select
                  value={subtitleRole}
                  onValueChange={(v) => setSubtitleRole(v as 'source' | 'target')}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="source">{t('dubbing.import.subtitlesSource')}</SelectItem>
                    <SelectItem value="target">{t('dubbing.import.subtitlesTarget')}</SelectItem>
                  </SelectContent>
                </Select>
              </Field>
              {subtitleRole === 'target' && (
                <Field label={t('dubbing.import.subtitlesLanguage')}>
                  <Select
                    value={subtitleLanguageValid}
                    onValueChange={setSubtitleLanguage}
                    disabled={targets.length === 0}
                  >
                    <SelectTrigger>
                      <SelectValue placeholder={t('dubbing.import.needsTarget')} />
                    </SelectTrigger>
                    <SelectContent>
                      {targets.map((code) => (
                        <SelectItem key={code} value={code}>
                          {dubLanguageName(code, i18n.language)}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </Field>
              )}
            </div>
          )}
        </div>

        <div className="space-y-2">
          <div className="text-sm font-medium">{t('dubbing.import.voices')}</div>
          <div className="grid grid-cols-2 gap-2">
            {(['clone', 'library'] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => setVoiceMode(mode)}
                className={cn(
                  'rounded-lg border px-3 py-2.5 text-left text-sm transition-colors',
                  voiceMode === mode
                    ? 'border-accent bg-accent/10'
                    : 'hover:border-muted-foreground/40',
                )}
              >
                {mode === 'clone'
                  ? t('dubbing.import.voiceClone')
                  : t('dubbing.import.voiceLibrary')}
              </button>
            ))}
          </div>
          {voiceMode === 'library' && (
            <Select value={profileId} onValueChange={setProfileId}>
              <SelectTrigger>
                <SelectValue placeholder={t('dubbing.import.pickVoice')} />
              </SelectTrigger>
              <SelectContent>
                {(profiles ?? []).map((profile) => {
                  const gaps = voiceGaps.get(profile.id) ?? [];
                  return (
                    <SelectItem
                      key={profile.id}
                      value={profile.id}
                      disabled={gaps.length > 0 && profile.id !== profileId}
                    >
                      {profile.name}
                      {gaps.length > 0 && (
                        <span className="ml-2 text-xs text-muted-foreground">
                          {t('dubbing.import.voiceLanguages', {
                            languages: gaps
                              .map((code) => dubLanguageName(code, i18n.language))
                              .join(', '),
                          })}
                        </span>
                      )}
                    </SelectItem>
                  );
                })}
              </SelectContent>
            </Select>
          )}
        </div>

        <div>
          <button
            type="button"
            className="flex items-center gap-1 text-sm text-muted-foreground hover:text-foreground"
            onClick={() => setMoreOpen((v) => !v)}
          >
            <ChevronDown
              className={cn('h-4 w-4 transition-transform', !moreOpen && '-rotate-90')}
            />
            {t('dubbing.import.more')}
          </button>
          {moreOpen && (
            <div className="mt-3 grid grid-cols-2 gap-4">
              <Field label={t('dubbing.import.whisperModel')}>
                <Select value={whisperModel} onValueChange={setWhisperModel}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value={AUTO}>{t('dubbing.import.whisperAuto')}</SelectItem>
                    {WHISPER_SIZES.map((size) => (
                      <SelectItem key={size} value={size}>
                        {sttModelLabel(size)}
                        {caps?.speech_recognition.downloaded.includes(size) ? ' ✓' : ''}
                      </SelectItem>
                    ))}
                    <SelectItem
                      value={PARAKEET_MODEL}
                      disabled={!sttSupportsLanguage(PARAKEET_MODEL, spoken)}
                    >
                      {t('dubbing.import.parakeetModel')}
                      {caps?.speech_recognition.downloaded.includes(PARAKEET_MODEL) ? ' ✓' : ''}
                    </SelectItem>
                  </SelectContent>
                </Select>
              </Field>
              {caps?.llm.kind === 'builtin' && (
                <Field label={t('dubbing.import.translationModel')}>
                  <Select
                    value={translationModel}
                    onValueChange={(v) => setTranslationModel(v as DubOptions['translation_model'])}
                  >
                    <SelectTrigger>
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {(caps.llm.sizes ?? []).map((m) => (
                        <SelectItem key={m.size} value={m.size}>
                          {t('dubbing.import.translationModelOption', {
                            size: m.size,
                            gb: m.size_mb ? (m.size_mb / 1000).toFixed(1) : '?',
                          })}
                          {m.downloaded ? ' ✓' : ''}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  <p className="mt-1 text-xs text-muted-foreground">
                    {t('dubbing.import.translationModelHint')}
                  </p>
                  {translationModel === '0.6B' && (
                    <p className="mt-1 text-xs text-amber-500">
                      {t('dubbing.import.translationModelBasic')}
                    </p>
                  )}
                </Field>
              )}
              <div className="flex items-start justify-between gap-3 pt-6">
                <div>
                  <div className="text-sm">{t('dubbing.import.fitAuto')}</div>
                  <div className="text-xs text-muted-foreground">
                    {t('dubbing.import.fitAutoHint')}
                  </div>
                </div>
                <Toggle checked={fitAuto} onCheckedChange={setFitAuto} />
              </div>
            </div>
          )}
        </div>

        <label
          htmlFor="dub-consent"
          className="flex cursor-pointer items-start gap-2.5 rounded-lg bg-muted/50 p-3 text-sm"
        >
          <Checkbox
            id="dub-consent"
            checked={consent}
            onCheckedChange={setConsent}
            className="mt-0.5"
          />
          <span>{t('dubbing.import.consent')}</span>
        </label>

        <DialogFooter className="items-center gap-2">
          {blocker && <span className="mr-auto text-xs text-muted-foreground">{blocker}</span>}
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            {t('common.cancel')}
          </Button>
          <Button onClick={() => create.mutate()} disabled={!canStart}>
            {create.isPending && <Loader2 className="animate-spin" />}
            {create.isPending ? t('dubbing.import.starting') : t('dubbing.import.start')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <div className="text-sm font-medium">{label}</div>
      {children}
    </div>
  );
}

function SourceSummary({ source, onReplace }: { source: DubSource; onReplace: () => void }) {
  const { t } = useTranslation();
  const [duration, setDuration] = useState<number | null>(null);
  const video = isVideoName(source.name);
  const [objectUrl, setObjectUrl] = useState<string | null>(null);

  useEffect(() => {
    setDuration(null);
    if (source.kind !== 'file') {
      setObjectUrl(null);
      return;
    }
    const url = URL.createObjectURL(source.file);
    setObjectUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [source]);

  const onMeta = (event: { currentTarget: HTMLMediaElement }) => {
    const value = event.currentTarget.duration;
    if (Number.isFinite(value)) setDuration(value);
    if (video) event.currentTarget.currentTime = Math.min(1, value / 2 || 0);
  };

  return (
    <div className="flex items-center gap-4 rounded-xl border p-3">
      <div className="flex aspect-video w-32 shrink-0 items-center justify-center overflow-hidden rounded-md bg-muted text-muted-foreground">
        {objectUrl && video ? (
          <video
            src={objectUrl}
            muted
            preload="metadata"
            className="h-full w-full object-cover"
            onLoadedMetadata={onMeta}
          />
        ) : (
          <>
            {objectUrl && (
              // biome-ignore lint/a11y/useMediaCaption: hidden element that only reads the file's length
              <audio src={objectUrl} preload="metadata" onLoadedMetadata={onMeta} />
            )}
            {video ? <Clapperboard className="h-6 w-6" /> : <FileAudio className="h-6 w-6" />}
          </>
        )}
      </div>
      <div className="min-w-0 flex-1">
        <div className="truncate text-sm font-medium">{source.name}</div>
        <div className="text-xs text-muted-foreground">
          {[
            duration ? formatDuration(duration) : null,
            source.kind === 'file' ? formatBytes(source.file.size) : source.path,
          ]
            .filter(Boolean)
            .join(' · ')}
        </div>
      </div>
      <Button variant="ghost" size="sm" onClick={onReplace}>
        {t('dubbing.import.replaceFile')}
      </Button>
    </div>
  );
}
