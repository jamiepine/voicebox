import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Link, useParams } from '@tanstack/react-router';
import {
  AlertTriangle,
  ArrowLeft,
  ChevronDown,
  ChevronUp,
  ClipboardPaste,
  Download,
  Info,
  Languages,
  Loader2,
  Wand2,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog';
import { Button } from '@/components/ui/button';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { Input } from '@/components/ui/input';
import { Slider } from '@/components/ui/slider';
import { Toggle } from '@/components/ui/toggle';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import type { DubJob, DubLine, DubProjectDetail } from '@/lib/api/types';
import {
  dubLanguageName,
  formatTimecode,
  useDubActiveJob,
  useDubCapabilities,
  useDubEvents,
  useDubLines,
  useDubPlan,
  useDubProject,
} from '@/lib/hooks/useDub';
import { useEngineCapabilities } from '@/lib/hooks/useEngineCapabilities';
import { useProfiles } from '@/lib/hooks/useProfiles';
import { cn } from '@/lib/utils/cn';
import { languagesVoiceCannotSpeak } from '@/lib/utils/engineCapabilities';
import { useDubStore } from '@/stores/dubStore';
import { DubExportDialog } from './DubExportDialog';
import { DubJobStrip } from './DubJobStrip';
import { DubLineRow, TakeBadge } from './DubLineRow';
import { DubPasteDialog } from './DubPasteDialog';
import { DubPreview, type DubPreviewHandle, type DubPreviewMode } from './DubPreview';

function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
}

const INTERACTIVE =
  'button, a[href], summary, [role="button"], [role="checkbox"], [role="switch"], [role="slider"], [role="tab"], [role="radio"], [role="menuitem"], [role="option"], [role="combobox"], video, audio';

/** Focused controls keep Space, Enter and the arrow keys for themselves. */
function isInteractive(target: EventTarget | null): boolean {
  return target instanceof Element && !!target.closest(INTERACTIVE);
}

/** Mirrors backend lines_to_translate: unlocked lines with source text and no ready translation. */
function needsTranslation(line: DubLine): boolean {
  if (line.locked || !line.source_text.trim()) return false;
  const translation = line.translation;
  return !translation || translation.status !== 'ready' || !translation.text;
}

function canRetranslate(line: DubLine): boolean {
  return !line.locked && !!line.source_text.trim();
}

function needsAttention(line: DubLine) {
  return line.issues.some((issue) => issue !== 'tight');
}

export function DubEditor() {
  const { projectId } = useParams({ from: '/dubbing/$projectId' });
  const { t } = useTranslation();
  const { data: project, isLoading, error } = useDubProject(projectId);

  useDubEvents();

  if (isLoading) {
    return (
      <div className="flex flex-1 items-center justify-center">
        <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
      </div>
    );
  }
  if (!project || error) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 text-sm text-muted-foreground">
        {t('dubbing.editor.notFound')}
        <Button variant="outline" size="sm" asChild>
          <Link to="/dubbing">{t('dubbing.editor.back')}</Link>
        </Button>
      </div>
    );
  }
  return <DubEditorBody project={project} />;
}

function DubEditorBody({ project }: { project: DubProjectDetail }) {
  const { t, i18n } = useTranslation();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const seedJob = useDubStore((s) => s.seedJob);
  const [language, setLanguage] = useState<string | null>(project.target_languages[0] ?? null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [search, setSearch] = useState('');
  const [onlyIssues, setOnlyIssues] = useState(false);
  const [mode, setMode] = useState<DubPreviewMode>('original');
  const [currentTime, setCurrentTime] = useState(0);
  const [pasteOpen, setPasteOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [retranslateOpen, setRetranslateOpen] = useState(false);
  const previewRef = useRef<DubPreviewHandle>(null);

  const { data: lines = [] } = useDubLines(project.id, language);
  const { data: plan } = useDubPlan(project.id, language);
  const { data: caps } = useDubCapabilities();
  const activeJob = useDubActiveJob(project);
  const engines = useEngineCapabilities();
  const { data: profiles } = useProfiles();

  useEffect(() => {
    if (language && !project.target_languages.includes(language)) {
      setLanguage(project.target_languages[0] ?? null);
    }
  }, [project.target_languages, language]);

  const jobKey = `${project.last_job?.id}:${project.last_job?.status}:${project.line_count}`;
  useEffect(() => {
    if (!jobKey) return;
    queryClient.invalidateQueries({ queryKey: ['dub', 'lines', project.id] });
    queryClient.invalidateQueries({ queryKey: ['dub', 'plan', project.id] });
  }, [jobKey, queryClient, project.id]);

  const invalidate = useCallback(() => {
    queryClient.invalidateQueries({ queryKey: ['dub', 'project', project.id] });
    queryClient.invalidateQueries({ queryKey: ['dub', 'lines', project.id] });
    queryClient.invalidateQueries({ queryKey: ['dub', 'plan', project.id] });
  }, [queryClient, project.id]);

  const onError = useCallback(
    (err: Error) =>
      toast({
        title: t('dubbing.editor.actionFailed'),
        description: err.message,
        variant: 'destructive',
      }),
    [toast, t],
  );

  const onJob = useCallback(
    (job: DubJob) => {
      seedJob(job);
      invalidate();
    },
    [seedJob, invalidate],
  );

  const translate = useMutation({
    mutationFn: (overwrite: boolean) =>
      apiClient.translateDub(project.id, language as string, { overwrite }),
    onSuccess: onJob,
    onError,
  });

  const generate = useMutation({
    mutationFn: (lineIds?: string[]) =>
      apiClient.generateDub(project.id, language as string, lineIds),
    onSuccess: onJob,
    onError,
  });

  const shorten = useMutation({
    mutationFn: (lineId: string) =>
      apiClient.shortenDubLines(project.id, language as string, [lineId]),
    onSuccess: onJob,
    onError,
  });

  const patch = useMutation({
    mutationFn: (edits: Parameters<typeof apiClient.patchDubLines>[2]) =>
      apiClient.patchDubLines(project.id, language, edits),
    onSuccess: (result) => {
      queryClient.setQueryData<{ language: string | null; lines: DubLine[] }>(
        ['dub', 'lines', project.id, language],
        (old) => {
          if (!old) return old;
          const byId = new Map(result.lines.map((line) => [line.id, line]));
          return { ...old, lines: old.lines.map((line) => byId.get(line.id) ?? line) };
        },
      );
      queryClient.invalidateQueries({ queryKey: ['dub', 'project', project.id] });
      queryClient.invalidateQueries({ queryKey: ['dub', 'plan', project.id] });
    },
    onError: (err: Error) =>
      toast({
        title: t('dubbing.editor.saveFailed'),
        description: err.message,
        variant: 'destructive',
      }),
  });

  const updateOptions = useMutation({
    mutationFn: (options: { background_level?: number; duck_background?: boolean }) =>
      apiClient.updateDubProject(project.id, { options }),
    onSuccess: (next) => queryClient.setQueryData(['dub', 'project', project.id], next),
    onError,
  });

  const jobBusy = !!activeJob;

  const visible = useMemo(() => {
    const query = search.trim().toLowerCase();
    return lines.filter((line) => {
      if (onlyIssues && !needsAttention(line)) return false;
      if (!query) return true;
      return (
        line.source_text.toLowerCase().includes(query) ||
        (line.translation?.text ?? '').toLowerCase().includes(query)
      );
    });
  }, [lines, search, onlyIssues]);

  const issueLines = useMemo(() => lines.filter(needsAttention), [lines]);
  const selected = lines.find((line) => line.id === selectedId) ?? null;
  const playingId = useMemo(
    () => lines.find((line) => currentTime >= line.start && currentTime < line.end)?.id ?? null,
    [lines, currentTime],
  );

  const selectLine = useCallback((line: DubLine) => {
    setSelectedId(line.id);
    previewRef.current?.seek(line.start);
  }, []);

  const stepIssue = useCallback(
    (direction: 1 | -1) => {
      if (issueLines.length === 0) return;
      const current = selected
        ? selected.position
        : direction === 1
          ? -1
          : Number.POSITIVE_INFINITY;
      const ordered = direction === 1 ? issueLines : [...issueLines].reverse();
      const next =
        ordered.find((line) =>
          direction === 1 ? line.position > current : line.position < current,
        ) ?? ordered[0];
      selectLine(next);
    },
    [issueLines, selected, selectLine],
  );

  const stepRow = useCallback(
    (direction: 1 | -1) => {
      if (visible.length === 0) return;
      const index = selected ? visible.findIndex((line) => line.id === selected.id) : -1;
      const next = visible[Math.min(visible.length - 1, Math.max(0, index + direction))];
      if (next) selectLine(next);
    },
    [visible, selected, selectLine],
  );

  const onSave = useCallback(
    (line: DubLine, translation: string) =>
      patch.mutateAsync([{ id: line.id, translation }]).then(
        () => true,
        () => false,
      ),
    [patch.mutateAsync],
  );

  const onGenerateLine = useCallback(
    async (line: DubLine, translation?: string): Promise<boolean> => {
      if (!language) return false;
      try {
        if (translation !== undefined) {
          await patch.mutateAsync([{ id: line.id, translation }]);
        }
      } catch {
        return false;
      }
      generate.mutate([line.id]);
      return true;
    },
    [language, patch.mutateAsync, generate.mutate],
  );

  const onToggleLock = useCallback(
    (line: DubLine) => patch.mutate([{ id: line.id, locked: !line.locked }]),
    [patch.mutate],
  );
  const onAcceptSuggestion = useCallback(
    (line: DubLine) => patch.mutate([{ id: line.id, accept_suggestion: true }]),
    [patch.mutate],
  );
  const onShorten = useCallback((line: DubLine) => shorten.mutate(line.id), [shorten.mutate]);

  const hasMix = !!(language && project.languages[language]?.mixed);

  /** Lines whose voice can't speak this language, keyed by line id, valued by the voice name. */
  const voiceProblems = useMemo(() => {
    const problems = new Map<string, string>();
    if (!language || !profiles) return problems;
    const profileById = new Map(profiles.map((profile) => [profile.id, profile]));
    const speakerById = new Map(project.speakers.map((speaker) => [speaker.id, speaker]));
    const { options } = project;
    const blocked = new Map<string, boolean>();
    for (const line of lines) {
      const speaker = line.speaker_id ? speakerById.get(line.speaker_id) : undefined;
      const profileId =
        line.voice_profile_id ||
        (speaker?.voice_mode === 'library' && speaker.profile_id ? speaker.profile_id : null) ||
        (options.voice === 'library' ? options.voice_profile_id : null) ||
        speaker?.clone_profile_id ||
        options.voice_profile_id;
      const profile = profileId ? profileById.get(profileId) : undefined;
      if (!profile) continue;
      let cannot = blocked.get(profile.id);
      if (cannot === undefined) {
        cannot = languagesVoiceCannotSpeak(profile, engines, [language]).length > 0;
        blocked.set(profile.id, cannot);
      }
      if (cannot) problems.set(line.id, profile.name);
    }
    return problems;
  }, [language, profiles, engines, project, lines]);
  const blockedVoice = voiceProblems.values().next().value as string | undefined;

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || isTyping(event.target)) return;
      if (document.querySelector('[role="dialog"], [role="alertdialog"]')) return;
      const onControl = isInteractive(event.target);
      if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
        if (onControl) return;
        if (selected && !jobBusy && !voiceProblems.has(selected.id)) {
          event.preventDefault();
          onGenerateLine(selected);
        }
        return;
      }
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (onControl && (event.key === ' ' || event.key.startsWith('Arrow'))) return;
      switch (event.key) {
        case ' ':
          event.preventDefault();
          previewRef.current?.togglePlay();
          break;
        case 'ArrowDown':
          event.preventDefault();
          stepRow(1);
          break;
        case 'ArrowUp':
          event.preventDefault();
          stepRow(-1);
          break;
        case '`':
          if (hasMix) {
            event.preventDefault();
            setMode((m) => (m === 'original' ? 'dub' : 'original'));
          }
          break;
        case 'n':
        case 'N':
          stepIssue(1);
          break;
        case 'p':
        case 'P':
          stepIssue(-1);
          break;
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [selected, jobBusy, voiceProblems, onGenerateLine, stepRow, stepIssue, hasMix]);

  const summary = language ? project.languages[language] : undefined;
  const staleCount = plan?.generate ?? 0;
  const translated = summary?.translated ?? 0;
  const missingTranslations = lines.filter(needsTranslation).length;
  const retranslatable = lines.some(canRetranslate);
  const languageName = language ? dubLanguageName(language, i18n.language) : '';
  const showLlmNotice = !!caps?.llm.notice && caps.llm.kind === 'builtin';
  const preparing = !!activeJob && activeJob.kind === 'analyze';

  return (
    <div className="flex h-full min-h-0 flex-col overflow-hidden pb-6">
      <div className="space-y-3 pt-6 pb-3">
        <div className="flex items-center gap-3">
          <Button variant="ghost" size="icon" className="h-8 w-8 shrink-0" asChild>
            <Link to="/dubbing" aria-label={t('dubbing.editor.back')}>
              <ArrowLeft />
            </Link>
          </Button>
          <h1 className="min-w-0 truncate text-xl font-bold">{project.name}</h1>
          <div className="ml-auto flex shrink-0 items-center gap-2">
            <div className="flex">
              <Button
                variant="outline"
                size="sm"
                className={cn(translated > 0 && 'rounded-r-none')}
                disabled={!language || jobBusy || missingTranslations === 0}
                onClick={() => translate.mutate(false)}
              >
                <Languages />
                {translated > 0
                  ? t('dubbing.editor.translateMissing', { count: missingTranslations })
                  : t('dubbing.editor.translate')}
              </Button>
              {translated > 0 && (
                <DropdownMenu>
                  <DropdownMenuTrigger asChild>
                    <Button
                      variant="outline"
                      size="sm"
                      className="rounded-l-none border-l-0 px-2"
                      disabled={!language || jobBusy || !retranslatable}
                      aria-label={t('dubbing.editor.moreTranslate')}
                    >
                      <ChevronDown />
                    </Button>
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="end">
                    <DropdownMenuItem onSelect={() => setRetranslateOpen(true)}>
                      {t('dubbing.editor.retranslateAll')}
                    </DropdownMenuItem>
                  </DropdownMenuContent>
                </DropdownMenu>
              )}
            </div>
            <Button
              size="sm"
              title={
                blockedVoice
                  ? t('dubbing.editor.voiceCantSpeak', {
                      voice: blockedVoice,
                      language: languageName,
                    })
                  : undefined
              }
              disabled={!language || jobBusy || staleCount === 0 || !!blockedVoice}
              onClick={() => generate.mutate(undefined)}
            >
              <Wand2 />
              {staleCount > 0
                ? t('dubbing.editor.generateStale', { count: staleCount })
                : t('dubbing.editor.generate')}
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => setExportOpen(true)}
              disabled={lines.length === 0}
            >
              <Download />
              {t('dubbing.editor.export')}
            </Button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {project.target_languages.map((code) => (
            <LanguageTab
              key={code}
              code={code}
              project={project}
              active={code === language}
              translating={
                !!activeJob && activeJob.language === code && activeJob.kind === 'translate'
              }
              onClick={() => setLanguage(code)}
            />
          ))}
          {showLlmNotice && (
            <span className="ml-auto flex max-w-xl items-start gap-1.5 text-xs text-muted-foreground">
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>
                {caps?.llm.notice}{' '}
                <Link to="/settings/captures" className="text-accent hover:underline">
                  {t('dubbing.editor.llmSetUp')}
                </Link>
              </span>
            </span>
          )}
        </div>

        {(project.source_missing || project.warnings.length > 0 || blockedVoice) && (
          <div className="space-y-1">
            {blockedVoice && (
              <p className="flex items-center gap-1.5 text-xs text-amber-600 dark:text-amber-400">
                <AlertTriangle className="h-3.5 w-3.5" />
                {t('dubbing.editor.voiceCantSpeak', {
                  voice: blockedVoice,
                  language: languageName,
                })}
              </p>
            )}
            {project.source_missing && (
              <p className="flex items-center gap-1.5 text-xs text-amber-600 dark:text-amber-400">
                <AlertTriangle className="h-3.5 w-3.5" />
                {t('dubbing.editor.sourceMissing')}
              </p>
            )}
            {project.warnings.map((warning) => (
              <p
                key={warning.code}
                className="flex items-center gap-1.5 text-xs text-amber-600 dark:text-amber-400"
              >
                <AlertTriangle className="h-3.5 w-3.5" />
                {warning.message}
              </p>
            ))}
          </div>
        )}
      </div>

      <div className="flex min-h-0 flex-1 gap-6">
        <div className="flex min-w-0 flex-1 flex-col overflow-hidden rounded-xl border">
          <div className="flex items-center gap-2 border-b px-3 py-2">
            <Input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder={t('dubbing.editor.search')}
              className="h-8 max-w-xs rounded-full text-sm"
            />
            <div className="flex items-center gap-1 text-xs">
              <Button
                variant="ghost"
                size="icon"
                className="h-7 w-7"
                disabled={issueLines.length === 0}
                onClick={() => stepIssue(-1)}
                title={t('dubbing.editor.previousIssue')}
                aria-label={t('dubbing.editor.previousIssue')}
              >
                <ChevronUp />
              </Button>
              <span
                className={cn(
                  'min-w-[64px] text-center tabular-nums',
                  issueLines.length > 0
                    ? 'text-amber-600 dark:text-amber-400'
                    : 'text-muted-foreground',
                )}
              >
                {issueLines.length > 0
                  ? t('dubbing.editor.issuesCount', { count: issueLines.length })
                  : t('dubbing.editor.noIssues')}
              </span>
              <Button
                variant="ghost"
                size="icon"
                className="h-7 w-7"
                disabled={issueLines.length === 0}
                onClick={() => stepIssue(1)}
                title={t('dubbing.editor.nextIssue')}
                aria-label={t('dubbing.editor.nextIssue')}
              >
                <ChevronDown />
              </Button>
            </div>
            <label
              htmlFor="dub-only-issues"
              className="flex items-center gap-2 text-xs text-muted-foreground"
            >
              <Toggle id="dub-only-issues" checked={onlyIssues} onCheckedChange={setOnlyIssues} />
              {t('dubbing.editor.onlyIssues')}
            </label>
            <Button
              variant="ghost"
              size="sm"
              className="ml-auto"
              disabled={!language || lines.length === 0}
              onClick={() => setPasteOpen(true)}
            >
              <ClipboardPaste />
              {t('dubbing.editor.paste')}
            </Button>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto">
            {visible.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center gap-2 p-8 text-sm text-muted-foreground">
                {preparing && <Loader2 className="h-5 w-5 animate-spin" />}
                {preparing ? t('dubbing.editor.preparing') : t('dubbing.editor.noLines')}
              </div>
            ) : (
              visible.map((line) => (
                <DubLineRow
                  key={`${language ?? ''}:${line.id}`}
                  line={line}
                  language={language}
                  selected={line.id === selectedId}
                  playing={line.id === playingId}
                  busy={jobBusy}
                  canGenerate={!voiceProblems.has(line.id)}
                  onSelect={selectLine}
                  onSave={onSave}
                  onGenerate={onGenerateLine}
                  onToggleLock={onToggleLock}
                  onAcceptSuggestion={onAcceptSuggestion}
                  onShorten={onShorten}
                />
              ))
            )}
          </div>
          <div className="border-t px-3 py-1.5 text-[11px] text-muted-foreground">
            {t('dubbing.editor.keyboardHint')}
          </div>
        </div>

        <div className="flex w-[400px] shrink-0 flex-col gap-4 overflow-y-auto pb-4 xl:w-[460px]">
          <DubPreview
            ref={previewRef}
            project={project}
            language={language}
            mode={hasMix ? mode : 'original'}
            onModeChange={setMode}
            onTime={setCurrentTime}
          />
          <LineDetails line={selected} />
          {project.options.background !== 'voice_only' && (
            <div className="space-y-3 rounded-xl border p-4">
              <div className="text-sm font-medium">{t('dubbing.details.mix')}</div>
              <div className="space-y-2">
                <div className="flex justify-between text-xs text-muted-foreground">
                  <span>{t('dubbing.details.backgroundLevel')}</span>
                  <span className="tabular-nums">
                    {Math.round(project.options.background_level * 100)}%
                  </span>
                </div>
                <Slider
                  min={0}
                  max={2}
                  step={0.05}
                  defaultValue={[project.options.background_level]}
                  onValueCommit={([value]) => updateOptions.mutate({ background_level: value })}
                />
              </div>
              <label htmlFor="dub-duck" className="flex items-center justify-between gap-3 text-xs">
                <span>{t('dubbing.details.duck')}</span>
                <Toggle
                  id="dub-duck"
                  checked={project.options.duck_background}
                  onCheckedChange={(value) => updateOptions.mutate({ duck_background: value })}
                />
              </label>
              <p className="text-[11px] text-muted-foreground">{t('dubbing.details.mixHint')}</p>
            </div>
          )}
        </div>
      </div>

      <div className="mt-3 overflow-hidden rounded-xl border empty:hidden">
        <DubJobStrip active={activeJob} last={project.last_job} />
      </div>

      {language && (
        <DubPasteDialog
          open={pasteOpen}
          onOpenChange={setPasteOpen}
          projectId={project.id}
          language={language}
          languageName={languageName}
        />
      )}
      <AlertDialog open={retranslateOpen} onOpenChange={setRetranslateOpen}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('dubbing.editor.retranslateTitle')}</AlertDialogTitle>
            <AlertDialogDescription>
              {t('dubbing.editor.retranslateDescription', { language: languageName })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t('common.cancel')}</AlertDialogCancel>
            <AlertDialogAction onClick={() => translate.mutate(true)}>
              {t('dubbing.editor.retranslateConfirm')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      <DubExportDialog
        open={exportOpen}
        onOpenChange={setExportOpen}
        project={project}
        language={language}
      />
    </div>
  );
}

function LanguageTab({
  code,
  project,
  active,
  translating,
  onClick,
}: {
  code: string;
  project: DubProjectDetail;
  active: boolean;
  translating: boolean;
  onClick: () => void;
}) {
  const { t, i18n } = useTranslation();
  const summary = project.languages[code];
  let state: string;
  let tone: string;
  if (translating) {
    state = t('dubbing.editor.languageState.translating');
    tone = 'bg-accent/15 text-accent';
  } else if (!summary || summary.translated === 0) {
    state = t('dubbing.editor.languageState.untranslated');
    tone = 'bg-muted text-muted-foreground';
  } else if (summary.issue_count > 0) {
    state = t('dubbing.editor.languageState.issues', { count: summary.issue_count });
    tone = 'bg-amber-500/15 text-amber-600 dark:text-amber-400';
  } else {
    state = t('dubbing.editor.languageState.ready');
    tone = 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400';
  }
  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        'flex items-center gap-2 rounded-full border px-3 py-1.5 text-sm transition-colors',
        active
          ? 'border-accent bg-accent/10 text-foreground'
          : 'text-muted-foreground hover:text-foreground',
      )}
    >
      <span className="font-medium">{dubLanguageName(code, i18n.language)}</span>
      <span className={cn('rounded-full px-1.5 py-0.5 text-[10px] font-medium', tone)}>
        {state}
      </span>
    </button>
  );
}

function LineDetails({ line }: { line: DubLine | null }) {
  const { t } = useTranslation();
  const translation = line?.translation;
  const rows: [string, string][] = line
    ? [
        [
          t('dubbing.details.slot'),
          `${formatTimecode(line.start)}–${formatTimecode(line.end)} (${(line.end - line.start).toFixed(2)} s)`,
        ],
        [
          t('dubbing.details.take'),
          translation?.take_duration != null ? `${translation.take_duration.toFixed(2)} s` : '—',
        ],
        [
          t('dubbing.details.factor'),
          translation?.fit_factor != null ? `${translation.fit_factor.toFixed(2)}×` : '—',
        ],
        [
          t('dubbing.details.budget'),
          translation?.budget_chars != null
            ? `${translation.text.length} / ${translation.budget_chars}`
            : '—',
        ],
      ]
    : [];
  return (
    <div className="space-y-2 rounded-xl border p-4">
      <div className="flex items-center justify-between">
        <span className="text-sm font-medium">{t('dubbing.details.title')}</span>
        {line && <TakeBadge line={line} />}
      </div>
      {line ? (
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-xs">
          {rows.map(([label, value]) => (
            <div key={label} className="contents">
              <dt className="text-muted-foreground">{label}</dt>
              <dd className="text-right tabular-nums">{value}</dd>
            </div>
          ))}
          {translation?.take_error && (
            <>
              <dt className="text-muted-foreground">{t('dubbing.details.status')}</dt>
              <dd className="text-right text-destructive">{translation.take_error}</dd>
            </>
          )}
        </dl>
      ) : (
        <p className="text-xs text-muted-foreground">{t('dubbing.details.none')}</p>
      )}
    </div>
  );
}
