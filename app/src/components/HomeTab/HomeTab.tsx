import { Link, useNavigate } from '@tanstack/react-router';
import {
  ArrowUpRight,
  AudioLines,
  Bot,
  Captions,
  Loader2,
  type LucideIcon,
  Mic,
  Pause,
  Play,
  Plus,
  Volume2,
  Wand2,
} from 'lucide-react';
import { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { apiClient } from '@/lib/api/client';
import type { HistoryResponse, VoiceProfileResponse } from '@/lib/api/types';
import { BOTTOM_SAFE_AREA_PADDING } from '@/lib/constants/ui';
import { useHistory } from '@/lib/hooks/useHistory';
import { useNewVoice } from '@/lib/hooks/useNewVoice';
import { useProfiles } from '@/lib/hooks/useProfiles';
import { cn } from '@/lib/utils/cn';
import { formatDate, formatDuration } from '@/lib/utils/format';
import { usePlayerStore } from '@/stores/playerStore';
import { useServerStore } from '@/stores/serverStore';
import { useUIStore } from '@/stores/uiStore';
import { rankRecentVoices } from './recentVoices';

const RECENT_TAKES = 5;
const RECENT_VOICES = 6;
// Enough history to find the last few voices used, not just the last five takes.
const HISTORY_WINDOW = 50;

type CardTarget =
  | { to: '/generate' | '/captures' | '/stories' | '/effects' | '/settings/mcp' }
  | { onClick: () => void };

function greetingKey(hour: number) {
  if (hour < 5) return 'home.greeting.evening';
  if (hour < 12) return 'home.greeting.morning';
  if (hour < 18) return 'home.greeting.afternoon';
  return 'home.greeting.evening';
}

function TaskCard({
  icon: Icon,
  title,
  description,
  target,
  size,
  id,
}: {
  icon: LucideIcon;
  title: string;
  description: string;
  target: CardTarget;
  size: 'large' | 'small';
  id: string;
}) {
  const large = size === 'large';
  const body = (
    <>
      <span
        className={cn(
          'flex shrink-0 items-center justify-center rounded-full bg-accent/10 text-accent transition-colors group-hover:bg-accent/15',
          large ? 'h-11 w-11' : 'h-9 w-9',
        )}
      >
        <Icon className={large ? 'h-5 w-5' : 'h-4 w-4'} />
      </span>
      <span className="min-w-0 flex-1">
        <span className={cn('block font-semibold', large ? 'text-base' : 'text-sm')}>{title}</span>
        <span
          className={cn(
            'block text-muted-foreground',
            large ? 'mt-1 text-sm' : 'mt-0.5 text-xs line-clamp-2',
          )}
        >
          {description}
        </span>
      </span>
    </>
  );
  const className = cn(
    'group flex rounded-xl border border-border bg-card text-left text-card-foreground outline-none transition-colors hover:border-accent/40 hover:bg-muted/30 focus-visible:ring-2 focus-visible:ring-ring',
    large ? 'flex-col gap-4 p-5' : 'items-center gap-3 px-4 py-3',
  );

  if ('to' in target) {
    return (
      <Link to={target.to} className={className} data-home-card={id}>
        {body}
      </Link>
    );
  }
  return (
    <button type="button" onClick={target.onClick} className={className} data-home-card={id}>
      {body}
    </button>
  );
}

function SectionHeader({
  id,
  title,
  action,
}: {
  id: string;
  title: string;
  action?: { label: string; to: '/generate' | '/voices' };
}) {
  return (
    <div className="mb-3 flex items-center justify-between gap-4">
      <h2 id={id} className="text-sm font-semibold text-muted-foreground">
        {title}
      </h2>
      {action && (
        <Link
          to={action.to}
          className="text-xs text-muted-foreground outline-none hover:text-foreground focus-visible:underline"
        >
          {action.label}
        </Link>
      )}
    </div>
  );
}

function TakeRow({ take }: { take: HistoryResponse }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const currentAudioId = usePlayerStore((s) => s.audioId);
  const isPlaying = usePlayerStore((s) => s.isPlaying);
  const setIsPlaying = usePlayerStore((s) => s.setIsPlaying);
  const setAudioWithAutoPlay = usePlayerStore((s) => s.setAudioWithAutoPlay);

  const isCurrent = currentAudioId === take.id;
  const isThisPlaying = isCurrent && isPlaying;
  const isReady = take.status === 'completed';

  const togglePlay = () => {
    if (isCurrent) {
      setIsPlaying(!isPlaying);
      return;
    }
    setAudioWithAutoPlay(
      apiClient.getAudioUrl(take.id),
      take.id,
      take.profile_id,
      take.text.substring(0, 50),
    );
  };

  return (
    <li className="flex items-center gap-3 px-3 py-2.5" data-home-take={take.id}>
      <button
        type="button"
        onClick={togglePlay}
        disabled={!isReady}
        className={cn(
          'flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-border outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-60',
          isThisPlaying ? 'bg-accent text-accent-foreground' : 'hover:bg-muted/60',
        )}
        aria-label={
          isThisPlaying
            ? t('home.takes.pause', { name: take.profile_name })
            : t('home.takes.play', { name: take.profile_name })
        }
      >
        {!isReady ? (
          <Loader2 className="h-4 w-4 animate-spin" />
        ) : isThisPlaying ? (
          <Pause className="h-4 w-4" />
        ) : (
          <Play className="ml-0.5 h-4 w-4" />
        )}
      </button>
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm">{take.text}</p>
        <p className="truncate text-xs text-muted-foreground">
          {take.profile_name}
          {isReady && take.duration ? ` · ${formatDuration(take.duration)}` : ''}
          {' · '}
          {isReady ? formatDate(take.created_at) : t('home.takes.generating')}
        </p>
      </div>
      <Button
        variant="ghost"
        size="sm"
        className="shrink-0 text-muted-foreground"
        onClick={() => void navigate({ to: '/generate' })}
      >
        {t('home.takes.open')}
        <ArrowUpRight className="ml-1 h-3.5 w-3.5" />
      </Button>
    </li>
  );
}

function VoiceTile({ profile }: { profile: VoiceProfileResponse }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const serverUrl = useServerStore((s) => s.serverUrl);
  const setSelectedProfileId = useUIStore((s) => s.setSelectedProfileId);
  const [avatarError, setAvatarError] = useState(false);
  const avatarUrl = profile.avatar_path ? `${serverUrl}/profiles/${profile.id}/avatar` : null;

  const use = () => {
    setSelectedProfileId(profile.id);
    void navigate({ to: '/generate' });
  };

  return (
    <li
      className="flex items-center gap-3 rounded-xl border border-border bg-card px-3 py-2.5"
      data-home-voice={profile.id}
    >
      {avatarUrl && !avatarError ? (
        <img
          src={avatarUrl}
          alt=""
          className="h-9 w-9 shrink-0 rounded-full object-cover"
          onError={() => setAvatarError(true)}
        />
      ) : (
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-muted text-sm font-semibold text-muted-foreground">
          {profile.name.charAt(0).toUpperCase()}
        </span>
      )}
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm font-medium">{profile.name}</p>
        <p className="truncate text-xs text-muted-foreground">
          {t('home.voices.takes', { count: profile.generation_count })}
        </p>
      </div>
      <Button
        variant="outline"
        size="sm"
        className="shrink-0"
        onClick={use}
        aria-label={t('home.voices.useNamed', { name: profile.name })}
      >
        {t('home.voices.use')}
      </Button>
    </li>
  );
}

function EmptyPanel({
  icon: Icon,
  title,
  description,
  children,
}: {
  icon: LucideIcon;
  title: string;
  description: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-border px-6 py-8 text-center">
      <span className="flex h-10 w-10 items-center justify-center rounded-full bg-muted text-muted-foreground">
        <Icon className="h-5 w-5" />
      </span>
      <div>
        <p className="text-sm font-medium">{title}</p>
        <p className="mt-1 text-xs text-muted-foreground">{description}</p>
      </div>
      {children && <div className="flex flex-wrap justify-center gap-2">{children}</div>}
    </div>
  );
}

export function HomeTab() {
  const { t } = useTranslation();
  const newVoice = useNewVoice();
  const isPlayerVisible = !!usePlayerStore((s) => s.audioUrl);
  const { data: profiles, isLoading: profilesLoading } = useProfiles();
  const { data: history, isLoading: historyLoading } = useHistory({ limit: HISTORY_WINDOW });

  const takes = useMemo(
    () => (history?.items ?? []).filter((item) => item.status !== 'failed').slice(0, RECENT_TAKES),
    [history],
  );
  const voices = useMemo(
    () => rankRecentVoices(profiles ?? [], history?.items ?? [], RECENT_VOICES),
    [profiles, history],
  );

  return (
    <div
      className={cn(
        'h-full overflow-y-auto pt-8 pb-10',
        isPlayerVisible && BOTTOM_SAFE_AREA_PADDING,
      )}
      data-page="home"
    >
      <div className="mx-auto flex max-w-6xl flex-col gap-8">
        <h1 className="text-2xl font-semibold tracking-tight">
          {t(greetingKey(new Date().getHours()))}
        </h1>

        <section aria-label={t('home.start')} className="flex flex-col gap-3">
          <div className="grid grid-cols-3 gap-4">
            <TaskCard
              id="generate"
              size="large"
              icon={Volume2}
              title={t('home.cards.generate.title')}
              description={t('home.cards.generate.description')}
              target={{ to: '/generate' }}
            />
            <TaskCard
              id="new-voice"
              size="large"
              icon={Mic}
              title={t('home.cards.newVoice.title')}
              description={t('home.cards.newVoice.description')}
              target={{ onClick: () => void newVoice('clone') }}
            />
            <TaskCard
              id="dictate"
              size="large"
              icon={Captions}
              title={t('home.cards.dictate.title')}
              description={t('home.cards.dictate.description')}
              target={{ to: '/captures' }}
            />
          </div>
          <div className="grid grid-cols-3 gap-4">
            <TaskCard
              id="stories"
              size="small"
              icon={AudioLines}
              title={t('home.cards.stories.title')}
              description={t('home.cards.stories.description')}
              target={{ to: '/stories' }}
            />
            <TaskCard
              id="effects"
              size="small"
              icon={Wand2}
              title={t('home.cards.effects.title')}
              description={t('home.cards.effects.description')}
              target={{ to: '/effects' }}
            />
            <TaskCard
              id="mcp"
              size="small"
              icon={Bot}
              title={t('home.cards.mcp.title')}
              description={t('home.cards.mcp.description')}
              target={{ to: '/settings/mcp' }}
            />
          </div>
        </section>

        <div className="grid gap-8 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
          <section aria-labelledby="home-recent-takes">
            <SectionHeader
              id="home-recent-takes"
              title={t('home.takes.title')}
              action={
                takes.length ? { label: t('home.takes.viewAll'), to: '/generate' } : undefined
              }
            />
            {historyLoading ? (
              <div className="h-40 animate-pulse rounded-xl bg-muted/40" />
            ) : takes.length ? (
              <ul className="divide-y divide-border/60 rounded-xl border border-border bg-card">
                {takes.map((take) => (
                  <TakeRow key={take.id} take={take} />
                ))}
              </ul>
            ) : (
              <EmptyPanel
                icon={AudioLines}
                title={t('home.takes.emptyTitle')}
                description={t('home.takes.emptyDescription')}
              >
                <Button size="sm" variant="outline" asChild>
                  <Link to="/generate">{t('home.cards.generate.title')}</Link>
                </Button>
              </EmptyPanel>
            )}
          </section>

          <section aria-labelledby="home-voices">
            <SectionHeader
              id="home-voices"
              title={t('home.voices.title')}
              action={
                voices.length ? { label: t('home.voices.viewAll'), to: '/voices' } : undefined
              }
            />
            {profilesLoading ? (
              <div className="h-40 animate-pulse rounded-xl bg-muted/40" />
            ) : voices.length ? (
              <ul className="grid grid-cols-2 gap-2 xl:grid-cols-1 2xl:grid-cols-2">
                {voices.map((profile) => (
                  <VoiceTile key={profile.id} profile={profile} />
                ))}
              </ul>
            ) : (
              <EmptyPanel
                icon={Mic}
                title={t('home.voices.emptyTitle')}
                description={t('home.voices.emptyDescription')}
              >
                <Button size="sm" onClick={() => void newVoice('clone')}>
                  <Plus className="mr-1.5 h-3.5 w-3.5" />
                  {t('home.voices.emptyClone')}
                </Button>
                <Button size="sm" variant="outline" onClick={() => void newVoice('design')}>
                  {t('nav.sub.describeVoice')}
                </Button>
              </EmptyPanel>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
