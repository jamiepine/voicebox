import { AlertCircle, Loader2, Mic, Play } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { AudioBars } from '@/components/AudioBars';
import { Button } from '@/components/ui/button';
import { apiClient } from '@/lib/api/client';
import type { SetupTier, WhisperModelSize } from '@/lib/api/types';
import type { StarterDownloadState } from './useStarterDownload';

// The starter voices are English presets, so the line stays English whatever
// the interface language is.
const WELCOME_LINE =
  "Hi, I'm your new Voicebox voice. Everything you hear was made right here on your computer.";

type Phase = 'waiting' | 'preparing' | 'generating' | 'done' | 'error';

export interface WelcomeResult {
  tierId: SetupTier['id'];
  profileId: string;
  audioUrl: string;
  seconds: number;
}

interface TryStepProps {
  tier: SetupTier | null;
  download: StarterDownloadState;
  onProfile: (profileId: string) => void;
  /** The welcome line already rendered in this setup, so going Back and returning doesn't render it again. */
  result: WelcomeResult | null;
  onResult: (result: WelcomeResult) => void;
}

function waitForGeneration(generationId: string, sources: Set<EventSource>): Promise<void> {
  return new Promise((resolve, reject) => {
    const source = new EventSource(apiClient.getGenerationStatusUrl(generationId));
    sources.add(source);
    const finish = () => {
      source.close();
      sources.delete(source);
    };
    source.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data) as { status: string; error?: string | null };
        if (data.status === 'completed') {
          finish();
          resolve();
        } else if (data.status === 'failed' || data.status === 'not_found') {
          finish();
          reject(new Error(data.error || data.status));
        }
      } catch {
        // Ignore malformed events.
      }
    };
    source.onerror = () => {
      if (source.readyState === EventSource.CLOSED) {
        finish();
        reject(new Error('Lost connection to Voicebox'));
      }
    };
  });
}

export function TryStep({ tier, download, onProfile, result, onResult }: TryStepProps) {
  const { t } = useTranslation();
  const previous = result && tier && result.tierId === tier.id ? result : null;
  const [phase, setPhase] = useState<Phase>(previous ? 'done' : 'waiting');
  const [error, setError] = useState<string | null>(null);
  const [seconds, setSeconds] = useState<number | null>(previous?.seconds ?? null);
  const [audioUrl, setAudioUrl] = useState<string | null>(previous?.audioUrl ?? null);
  const [playing, setPlaying] = useState(false);
  const [sttModel, setSttModel] = useState<WhisperModelSize | null>(null);
  const [transcript, setTranscript] = useState<string | null>(null);
  const [transcribing, setTranscribing] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const startedRef = useRef(previous !== null);
  const aliveRef = useRef(true);
  const sourcesRef = useRef(new Set<EventSource>());

  const ready =
    !!tier && (tier.ready || (download.phase === 'done' && download.tierId === tier.id));

  const play = useCallback((url: string) => {
    if (!aliveRef.current) return;
    audioRef.current?.pause();
    const audio = new Audio(url);
    audioRef.current = audio;
    audio.onplay = () => setPlaying(true);
    audio.onended = () => setPlaying(false);
    audio.onpause = () => setPlaying(false);
    audio.play().catch(() => setPlaying(false));
  }, []);

  const run = useCallback(async () => {
    if (!tier) return;
    const alive = () => aliveRef.current;
    setError(null);
    setPhase('preparing');
    try {
      const profile = await apiClient.createStarterProfile(tier.id);
      if (!alive()) return;
      onProfile(profile.id);
      setPhase('generating');
      const started = performance.now();
      const generation = await apiClient.generateSpeech({
        profile_id: profile.id,
        text: WELCOME_LINE,
        language: tier.voice.language,
        engine: tier.voice.engine,
        ...(tier.voice.model_size ? { model_size: tier.voice.model_size } : {}),
      });
      if (!alive()) return;
      if (generation.status !== 'completed') {
        await waitForGeneration(generation.id, sourcesRef.current);
      }
      if (!alive()) return;
      const elapsed = (performance.now() - started) / 1000;
      const url = apiClient.getAudioUrl(generation.id);
      setSeconds(elapsed);
      setAudioUrl(url);
      setPhase('done');
      onResult({ tierId: tier.id, profileId: profile.id, audioUrl: url, seconds: elapsed });
      play(url);
    } catch (e) {
      if (!alive()) return;
      setError(e instanceof Error ? e.message : String(e));
      setPhase('error');
    }
  }, [tier, onProfile, onResult, play]);

  useEffect(() => {
    if (previous) onProfile(previous.profileId);
  }, [previous, onProfile]);

  useEffect(() => {
    if (ready && !startedRef.current) {
      startedRef.current = true;
      void run();
    }
  }, [ready, run]);

  useEffect(() => {
    aliveRef.current = true;
    const sources = sourcesRef.current;
    return () => {
      aliveRef.current = false;
      for (const source of sources) source.close();
      sources.clear();
      audioRef.current?.pause();
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    apiClient
      .getModelStatus()
      .then(({ models }) => {
        const whisper = models.find((m) => m.model_name.startsWith('whisper-') && m.downloaded);
        if (!cancelled && whisper) {
          setSttModel(whisper.model_name.replace('whisper-', '') as WhisperModelSize);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const transcribe = async () => {
    if (!audioUrl || !sttModel) return;
    setTranscribing(true);
    setTranscript(null);
    try {
      const blob = await (await fetch(audioUrl)).blob();
      const file = new File([blob], 'welcome.wav', { type: blob.type || 'audio/wav' });
      const result = await apiClient.transcribeAudio(file, 'en', sttModel);
      setTranscript(result.text.trim());
    } catch (e) {
      setTranscript(t('setup.try.failed', { error: e instanceof Error ? e.message : String(e) }));
    } finally {
      setTranscribing(false);
    }
  };

  if (!tier) {
    return <p className="text-sm text-muted-foreground">{t('setup.try.noVoice')}</p>;
  }

  const status =
    phase === 'waiting'
      ? download.phase === 'error'
        ? null
        : t('setup.try.waitingDownload')
      : phase === 'preparing'
        ? t('setup.try.preparing')
        : phase === 'generating'
          ? t('setup.try.generating')
          : null;

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-border/60 p-5 space-y-4">
        <p className="text-base leading-relaxed text-foreground/90">“{WELCOME_LINE}”</p>
        <div className="flex min-h-10 items-center gap-3">
          {status && (
            <span className="flex items-center gap-2 text-sm text-muted-foreground">
              <Loader2 className="h-4 w-4 animate-spin" />
              {status}
              {phase === 'waiting' && download.bytesTotal > 0 && (
                <span className="tabular-nums">
                  {Math.floor((download.bytesDone / download.bytesTotal) * 100)}%
                </span>
              )}
            </span>
          )}
          {phase === 'done' && audioUrl && (
            <>
              <Button size="sm" variant="outline" onClick={() => play(audioUrl)}>
                <Play />
                {t('setup.try.play')}
              </Button>
              <div className="h-6 w-16 text-accent">
                <AudioBars mode={playing ? 'playing' : 'idle'} />
              </div>
              {seconds !== null && (
                <span className="text-sm text-muted-foreground tabular-nums">
                  {t('setup.try.renderedIn', { seconds: seconds.toFixed(1) })}
                </span>
              )}
            </>
          )}
        </div>
        {(phase === 'error' || (phase === 'waiting' && download.phase === 'error')) && (
          <div className="flex items-start gap-2 text-sm">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-destructive" />
            <span className="min-w-0 break-words text-destructive">
              {t('setup.try.failed', { error: error ?? download.error })}
            </span>
            {phase === 'error' && (
              <Button size="sm" variant="outline" className="ml-auto" onClick={() => void run()}>
                {t('setup.actions.retry')}
              </Button>
            )}
          </div>
        )}
      </div>

      {sttModel && phase === 'done' && (
        <div className="rounded-xl border border-border/60 p-4 space-y-2">
          <div className="flex items-center gap-3">
            <Mic className="h-4 w-4 text-accent" />
            <span className="text-sm font-medium">{t('setup.try.sttTitle')}</span>
            <Button
              size="sm"
              variant="outline"
              className="ml-auto"
              onClick={transcribe}
              disabled={transcribing}
            >
              {transcribing && <Loader2 className="animate-spin" />}
              {t('setup.try.sttAction')}
            </Button>
          </div>
          {transcribing && (
            <p className="text-sm text-muted-foreground">{t('setup.try.sttRunning')}</p>
          )}
          {transcript && (
            <p className="text-sm text-muted-foreground">
              {t('setup.try.sttResult', { text: transcript })}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
