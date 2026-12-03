import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { apiClient } from '@/lib/api/client';
import type { DubProjectDetail } from '@/lib/api/types';
import { cn } from '@/lib/utils/cn';

export type DubPreviewMode = 'original' | 'dub';

export interface DubPreviewHandle {
  seek: (seconds: number) => void;
  togglePlay: () => void;
}

interface DubPreviewProps {
  project: DubProjectDetail;
  language: string | null;
  mode: DubPreviewMode;
  onModeChange: (mode: DubPreviewMode) => void;
  onTime: (seconds: number) => void;
}

const DRIFT_SECONDS = 0.25;

export const DubPreview = forwardRef<DubPreviewHandle, DubPreviewProps>(function DubPreview(
  { project, language, mode, onModeChange, onTime },
  ref,
) {
  const { t } = useTranslation();
  const mainRef = useRef<HTMLVideoElement & HTMLAudioElement>(null);
  const dubRef = useRef<HTMLAudioElement>(null);

  const media = project.media;
  const mainKind = media.available.includes('proxy')
    ? 'proxy'
    : media.available.includes('source')
      ? 'source'
      : null;
  const mainUrl =
    mainKind && !project.source_missing ? apiClient.getDubMediaUrl(project.id, mainKind) : null;
  const mixed = !!(language && project.languages[language]?.mixed);
  const mixVersion = project.last_job?.finished_at ?? '';
  const dubUrl =
    mixed && language
      ? `${apiClient.getDubMediaUrl(project.id, 'mix', language)}&v=${encodeURIComponent(mixVersion)}`
      : null;
  const dubActive = mode === 'dub' && !!dubUrl;

  // Whether the dub muted the source, and the user's own mute to restore when the dub stops.
  const dubMuted = useRef(false);
  const userMuted = useRef(false);

  const sync = useCallback(() => {
    const main = mainRef.current;
    const dub = dubRef.current;
    if (main) {
      if (dubActive) {
        // The source stays muted while the dub plays, even after a native unmute.
        if (!dubMuted.current) {
          userMuted.current = main.muted;
          dubMuted.current = true;
        }
        main.muted = true;
      } else if (!dubActive && dubMuted.current) {
        main.muted = userMuted.current;
        dubMuted.current = false;
      }
    }
    if (!dub) return;
    if (!dubActive || !main) {
      dub.pause();
      return;
    }
    if (Math.abs(dub.currentTime - main.currentTime) > DRIFT_SECONDS)
      dub.currentTime = main.currentTime;
    if (main.paused) dub.pause();
    else dub.play().catch(() => {});
  }, [dubActive]);

  // biome-ignore lint/correctness/useExhaustiveDependencies: a new dub URL reloads the dub element, which needs resyncing
  useEffect(() => {
    sync();
  }, [sync, dubUrl]);

  useImperativeHandle(
    ref,
    () => ({
      seek: (seconds) => {
        const main = mainRef.current;
        if (!main) return;
        main.currentTime = seconds;
        sync();
      },
      togglePlay: () => {
        const main = mainRef.current;
        if (!main) return;
        if (main.paused) main.play().catch(() => {});
        else main.pause();
      },
    }),
    [sync],
  );

  const handlers = {
    onPlay: sync,
    onPause: sync,
    onSeeked: sync,
    onTimeUpdate: (event: { currentTarget: HTMLMediaElement }) => {
      onTime(event.currentTarget.currentTime);
      if (dubActive && dubRef.current && !event.currentTarget.paused) {
        if (
          Math.abs(dubRef.current.currentTime - event.currentTarget.currentTime) > DRIFT_SECONDS
        ) {
          dubRef.current.currentTime = event.currentTarget.currentTime;
        }
      }
    },
  };

  return (
    <div className="space-y-2">
      <div className="overflow-hidden rounded-xl border bg-black">
        {mainUrl ? (
          media.has_video ? (
            <video
              ref={mainRef}
              src={mainUrl}
              controls
              playsInline
              preload="metadata"
              poster={
                media.available.includes('thumbnail')
                  ? apiClient.getDubMediaUrl(project.id, 'thumbnail')
                  : undefined
              }
              className="aspect-video w-full bg-black"
              {...handlers}
            />
          ) : (
            <div className="flex flex-col gap-3 bg-muted p-4">
              <span className="text-xs text-muted-foreground">{t('dubbing.player.audioOnly')}</span>
              <audio
                ref={mainRef}
                src={mainUrl}
                controls
                preload="metadata"
                className="w-full"
                {...handlers}
              />
            </div>
          )
        ) : (
          <div className="flex aspect-video items-center justify-center bg-muted text-sm text-muted-foreground">
            {t('dubbing.player.noMedia')}
          </div>
        )}
        {dubUrl && (
          // biome-ignore lint/a11y/useMediaCaption: the dub track plays under the video, which carries the controls
          <audio
            ref={dubRef}
            src={dubUrl}
            preload="auto"
            className="hidden"
            onLoadedMetadata={sync}
          />
        )}
      </div>
      <div className="flex items-center gap-3">
        <div className="inline-flex rounded-full bg-muted p-0.5 text-xs">
          {(['original', 'dub'] as const).map((value) => (
            <button
              key={value}
              type="button"
              onClick={() => onModeChange(value)}
              disabled={value === 'dub' && !dubUrl}
              className={cn(
                'rounded-full px-3 py-1 font-medium transition-colors disabled:opacity-40',
                mode === value
                  ? 'bg-background text-foreground shadow-sm'
                  : 'text-muted-foreground',
              )}
            >
              {t(`dubbing.player.${value}`)}
            </button>
          ))}
        </div>
        <span className="text-xs text-muted-foreground">
          {dubUrl ? t('dubbing.player.abHint') : t('dubbing.player.noMix')}
        </span>
      </div>
    </div>
  );
});
