import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Check } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import voiceboxLogo from '@/assets/voicebox-logo.png';
import { TitleBarDragRegion } from '@/components/TitleBarDragRegion';
import { Button } from '@/components/ui/button';
import { apiClient } from '@/lib/api/client';
import type { SetupCheck, SetupTier, SetupTierId } from '@/lib/api/types';
import { ttsModelName } from '@/lib/constants/engines';
import { TOP_SAFE_AREA_PADDING } from '@/lib/constants/ui';
import { cn } from '@/lib/utils/cn';
import { router } from '@/router';
import { useSetupStore } from '@/stores/setupStore';
import { useUIStore } from '@/stores/uiStore';
import { CheckStep } from './CheckStep';
import { formatMegabytes } from './format';
import { PrivacyStep } from './PrivacyStep';
import { StarterStep } from './StarterStep';
import { TryStep, type WelcomeResult } from './TryStep';
import { useStarterDownload } from './useStarterDownload';

const STEPS = ['check', 'starter', 'privacy', 'try'] as const;
type Step = (typeof STEPS)[number];

const CHECK_QUERY_KEY = ['setup', 'check'];

/**
 * Full-window first-run setup: Check → Starter voice → Privacy → Try it.
 * Every step can be skipped; finishing or skipping records the outcome so the
 * wizard does not open on the next launch.
 */
export function SetupWizard() {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const closeSetup = useSetupStore((s) => s.closeSetup);
  const setSelectedProfileId = useUIStore((s) => s.setSelectedProfileId);
  const setSelectedEngine = useUIStore((s) => s.setSelectedEngine);
  const setSelectedModelSize = useUIStore((s) => s.setSelectedModelSize);
  const setSelectedSpeechModel = useUIStore((s) => s.setSelectedSpeechModel);
  const [stepIndex, setStepIndex] = useState(0);
  const [visited, setVisited] = useState(0);
  const [selectedTier, setSelectedTier] = useState<SetupTierId | null>(null);
  const [tierTouched, setTierTouched] = useState(false);
  const [profileId, setProfileId] = useState<string | null>(null);
  const [welcome, setWelcome] = useState<WelcomeResult | null>(null);
  const [leaving, setLeaving] = useState(false);
  const refreshNext = useRef(false);
  const { state: download, start, cancel } = useStarterDownload();

  // Once a download starts, the selection is the user's: a later re-check
  // (for example a GPU self-test finishing) must not swap the tier under it.
  const startDownload = useCallback(
    (target: SetupTier) => {
      setTierTouched(true);
      void start(target);
    },
    [start],
  );

  const checkQuery = useQuery<SetupCheck, Error>({
    queryKey: CHECK_QUERY_KEY,
    queryFn: () => {
      const refresh = refreshNext.current;
      refreshNext.current = false;
      return apiClient.getSetupCheck(refresh);
    },
    staleTime: Number.POSITIVE_INFINITY,
    refetchOnWindowFocus: false,
    retry: 1,
    refetchInterval: (query) =>
      query.state.data?.probes.some(
        (p) => p.id === 'accelerator' && p.detail.self_test_status === 'pending',
      )
        ? 3000
        : false,
  });
  const check = checkQuery.data;

  useEffect(() => {
    if (!check || tierTouched) return;
    setSelectedTier(check.recommended_tier);
  }, [check, tierTouched]);

  const step: Step = STEPS[stepIndex];
  const tier = check?.tiers.find((x) => x.id === selectedTier) ?? null;
  const tierReady =
    !!tier && (tier.ready || (download.phase === 'done' && download.tierId === tier.id));

  const goTo = useCallback((index: number) => {
    setStepIndex(index);
    setVisited((v) => Math.max(v, index));
  }, []);

  // Once the starter finishes downloading, refresh tier state and move on.
  const lastPhase = useRef(download.phase);
  useEffect(() => {
    if (lastPhase.current !== 'done' && download.phase === 'done') {
      void queryClient.invalidateQueries({ queryKey: CHECK_QUERY_KEY });
      if (STEPS[stepIndex] === 'starter') goTo(stepIndex + 1);
    }
    lastPhase.current = download.phase;
  }, [download.phase, stepIndex, goTo, queryClient]);

  // Reaching "Try it" without a finished download starts it, so the first
  // sound still arrives.
  useEffect(() => {
    const otherTierDone = download.phase === 'done' && download.tierId !== tier?.id;
    if (step === 'try' && tier && !tierReady && (download.phase === 'idle' || otherTierDone)) {
      startDownload(tier);
    }
  }, [step, tier, tierReady, download.phase, download.tierId, startDownload]);

  const leave = useCallback(
    async (skipped: boolean, to?: string) => {
      setLeaving(true);
      try {
        await apiClient.completeSetup({
          skipped,
          ...(selectedTier && !skipped ? { starter_tier: selectedTier } : {}),
          ...(profileId && !skipped ? { starter_profile_id: profileId } : {}),
        });
      } catch {
        // Leaving must always work; the wizard can be reopened from Settings.
      }
      if (profileId && tier) {
        setSelectedProfileId(profileId);
        setSelectedEngine(tier.voice.engine);
        setSelectedModelSize(tier.voice.model_size ?? null);
        setSelectedSpeechModel(ttsModelName(tier.voice.engine, tier.voice.model_size ?? undefined));
      }
      await queryClient.invalidateQueries();
      if (to) await router.navigate({ to });
      closeSetup();
    },
    [
      selectedTier,
      tier,
      profileId,
      setSelectedProfileId,
      setSelectedEngine,
      setSelectedModelSize,
      setSelectedSpeechModel,
      queryClient,
      closeSetup,
    ],
  );

  const recheck = () => {
    refreshNext.current = true;
    void checkQuery.refetch();
  };

  let primary: { label: string; onClick: () => void; disabled?: boolean };
  if (step === 'starter') {
    if (tier && !tierReady && download.phase !== 'downloading') {
      primary = {
        label: t('setup.actions.download', { size: formatMegabytes(tier.remaining_mb) }),
        onClick: () => startDownload(tier),
        disabled: tier.disabled_reason !== null,
      };
    } else {
      primary = {
        label: t('setup.actions.continue'),
        onClick: () => goTo(stepIndex + 1),
        disabled: !tier,
      };
    }
  } else if (step === 'try') {
    primary = { label: t('setup.actions.finish'), onClick: () => void leave(false, '/generate') };
  } else {
    primary = { label: t('setup.actions.continue'), onClick: () => goTo(stepIndex + 1) };
  }

  return (
    <div
      className={cn('h-screen bg-background flex flex-col overflow-hidden', TOP_SAFE_AREA_PADDING)}
    >
      <TitleBarDragRegion />
      <div className="flex flex-1 min-h-0">
        <aside className="w-64 shrink-0 border-r border-border bg-sidebar px-6 py-8 flex flex-col gap-8">
          <div className="flex items-center gap-3">
            <img src={voiceboxLogo} alt="" className="h-10 w-10 object-contain" />
            <span className="text-base font-semibold">{t('setup.title')}</span>
          </div>
          <ol className="space-y-1" aria-label={t('setup.title')}>
            {STEPS.map((id, index) => {
              const active = index === stepIndex;
              const done = index < stepIndex;
              const reachable = index <= visited;
              return (
                <li key={id}>
                  <button
                    type="button"
                    disabled={!reachable || leaving}
                    onClick={() => goTo(index)}
                    aria-current={active ? 'step' : undefined}
                    className={cn(
                      'flex w-full items-center gap-3 rounded-full px-3 py-2 text-sm transition-colors',
                      active
                        ? 'bg-white/[0.07] text-foreground border border-white/[0.08]'
                        : 'border border-transparent text-muted-foreground',
                      reachable && !active && 'hover:bg-muted/50',
                      !reachable && 'opacity-60',
                    )}
                  >
                    <span
                      className={cn(
                        'flex h-6 w-6 shrink-0 items-center justify-center rounded-full border text-xs tabular-nums',
                        active && 'border-accent text-accent',
                        done && 'border-accent bg-accent text-accent-foreground',
                        !active && !done && 'border-border',
                      )}
                    >
                      {done ? <Check className="h-3.5 w-3.5" /> : index + 1}
                    </span>
                    {t(`setup.steps.${id}`)}
                  </button>
                </li>
              );
            })}
          </ol>
          <p className="mt-auto text-xs leading-relaxed text-muted-foreground">
            {t('setup.subtitle')}
          </p>
        </aside>

        <main className="flex min-w-0 flex-1 flex-col">
          <div className="flex-1 overflow-y-auto">
            <div className="mx-auto max-w-2xl px-10 py-10 space-y-6">
              <header className="space-y-1">
                <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                  {t('setup.stepOf', { current: stepIndex + 1, total: STEPS.length })}
                </p>
                <h1 className="text-2xl font-semibold">{t(`setup.${step}.title`)}</h1>
                {step !== 'privacy' && (
                  <p className="text-sm text-muted-foreground">{t(`setup.${step}.description`)}</p>
                )}
              </header>

              {step === 'check' && (
                <CheckStep
                  check={check}
                  isFetching={checkQuery.isFetching && !check}
                  error={checkQuery.error}
                  onRecheck={recheck}
                />
              )}
              {step === 'starter' && (
                <StarterStep
                  check={check}
                  selected={selectedTier}
                  onSelect={(id) => {
                    setTierTouched(true);
                    setSelectedTier(id);
                  }}
                  download={download}
                  onCancel={() => void cancel()}
                  onRetry={() => tier && startDownload(tier)}
                  onChangeFolder={() => void leave(true, '/models')}
                  onOpenLogs={() => void leave(true, '/settings/logs')}
                />
              )}
              {step === 'privacy' && <PrivacyStep />}
              {step === 'try' && (
                <TryStep
                  tier={tier}
                  download={download}
                  onProfile={setProfileId}
                  result={welcome}
                  onResult={setWelcome}
                />
              )}
            </div>
          </div>

          <footer className="flex items-center gap-2 border-t border-border/60 px-10 py-4">
            <Button variant="ghost" onClick={() => void leave(true)} disabled={leaving}>
              {t('setup.actions.skip')}
            </Button>
            <div className="ml-auto flex items-center gap-2">
              {stepIndex > 0 && (
                <Button variant="outline" onClick={() => goTo(stepIndex - 1)} disabled={leaving}>
                  {t('setup.actions.back')}
                </Button>
              )}
              <Button onClick={primary.onClick} disabled={primary.disabled || leaving}>
                {primary.label}
              </Button>
            </div>
          </footer>
        </main>
      </div>
    </div>
  );
}
