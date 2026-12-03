import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from '@tanstack/react-router';
import { Laugh, type LucideIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import type { PresetVoice } from '@/lib/api/types';
import { useProfiles } from '@/lib/hooks/useProfiles';
import { cn } from '@/lib/utils/cn';
import type { EngineCapabilityFilter } from '@/lib/utils/engineCapabilities';
import { useUIStore } from '@/stores/uiStore';

const ROUND_BUTTON = 'h-10 w-10 rounded-full transition-all duration-200';

function ModelsLink({ capability }: { capability: EngineCapabilityFilter }) {
  const { t } = useTranslation();
  return (
    <Link
      to="/models"
      search={{ capability }}
      className="text-xs font-medium text-accent hover:underline"
    >
      {t(`generation.capabilities.link.${capability}`)}
    </Link>
  );
}

interface UnsupportedControlProps {
  icon: LucideIcon;
  label: string;
  reason: string;
  capability: EngineCapabilityFilter;
}

/**
 * A control the selected engine can't honour. It stays in place, dimmed, and
 * clicking it says why and links to the engines that can.
 */
export function UnsupportedControl({
  icon: Icon,
  label,
  reason,
  capability,
}: UnsupportedControlProps) {
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className={cn(
            ROUND_BUTTON,
            'bg-card border border-dashed border-border text-muted-foreground/50 hover:bg-background/50 hover:text-muted-foreground',
          )}
          aria-label={`${label}: ${reason}`}
          aria-disabled
        >
          <Icon className="h-4 w-4" />
        </Button>
      </PopoverTrigger>
      <PopoverContent side="top" className="w-64 p-3 space-y-2">
        <p className="text-xs font-medium">{label}</p>
        <p className="text-xs text-muted-foreground">{reason}</p>
        <ModelsLink capability={capability} />
      </PopoverContent>
    </Popover>
  );
}

interface TagMenuProps {
  engineName: string;
  vocabulary: readonly { tag: string; label: string; emoji: string }[];
  performed: ReadonlySet<string>;
  onInsert: (tag: string) => void;
}

/** Paralinguistic tags; the ones this engine would read aloud are greyed and can't be inserted. */
export function TagMenu({ engineName, vocabulary, performed, onInsert }: TagMenuProps) {
  const { t } = useTranslation();
  const none = performed.size === 0;
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className={cn(
            ROUND_BUTTON,
            none
              ? 'bg-card border border-dashed border-border text-muted-foreground/50 hover:bg-background/50'
              : 'bg-card border border-border hover:bg-background/50',
          )}
          aria-label={t('generation.tags.label')}
        >
          <Laugh className="h-4 w-4" />
        </Button>
      </PopoverTrigger>
      <PopoverContent side="top" align="end" className="w-64 p-2">
        <div className="px-1.5 pb-1.5 text-xs text-muted-foreground">
          {none
            ? t('generation.tags.noneSupported', { engine: engineName })
            : t('generation.tags.hint', { engine: engineName })}
        </div>
        <div className="max-h-64 overflow-y-auto">
          {vocabulary.map(({ tag, label, emoji }) => {
            const name = tag.slice(1, -1);
            const supported = performed.has(name);
            return (
              <button
                key={tag}
                type="button"
                disabled={!supported}
                onClick={() => onInsert(tag)}
                className={cn(
                  'flex w-full items-center gap-2 rounded px-1.5 py-1 text-left text-xs',
                  supported ? 'hover:bg-muted' : 'cursor-not-allowed text-muted-foreground/50',
                )}
              >
                <span aria-hidden>{emoji}</span>
                <span className="flex-1">{label}</span>
                {!supported && (
                  <span className="text-[10px]">{t('generation.tags.readAloud')}</span>
                )}
              </button>
            );
          })}
        </div>
        {none && (
          <div className="border-t mt-1.5 pt-1.5 px-1.5">
            <ModelsLink capability="tags" />
          </div>
        )}
      </PopoverContent>
    </Popover>
  );
}

interface NoticeProps {
  children: React.ReactNode;
  capability?: EngineCapabilityFilter;
}

/** One line under the text box about a control the engine won't honour. */
export function ComposerNotice({ children, capability }: NoticeProps) {
  return (
    <div className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-0.5 px-3 text-xs text-amber-600 dark:text-amber-400">
      <span>{children}</span>
      {capability && <ModelsLink capability={capability} />}
    </div>
  );
}

const ADD_PREFIX = 'add:';

interface PresetVoicePickerProps {
  engine: string;
  engineName: string;
}

/**
 * For engines whose voices are built-in speakers: pick one of its presets.
 * Voices already saved select their profile; the rest are added as a voice
 * on pick, since every take belongs to a voice profile.
 */
export function PresetVoicePicker({ engine, engineName }: PresetVoicePickerProps) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const selectedProfileId = useUIStore((s) => s.selectedProfileId);
  const setSelectedProfileId = useUIStore((s) => s.setSelectedProfileId);
  const { data: profiles } = useProfiles();
  const { data: presets } = useQuery({
    queryKey: ['presetVoices', engine],
    queryFn: () => apiClient.listPresetVoices(engine),
    staleTime: Number.POSITIVE_INFINITY,
  });

  const saved = (profiles ?? []).filter(
    (p) => p.voice_type === 'preset' && p.preset_engine === engine,
  );
  const savedVoiceIds = new Set(saved.map((p) => p.preset_voice_id));
  const unsaved = (presets?.voices ?? []).filter((v) => !savedVoiceIds.has(v.voice_id));

  const addVoice = useMutation({
    mutationFn: async (voice: PresetVoice) => {
      const base = {
        language: voice.language as never,
        voice_type: 'preset' as const,
        preset_engine: engine,
        preset_voice_id: voice.voice_id,
        default_engine: engine,
      };
      try {
        return await apiClient.createProfile({ ...base, name: voice.name });
      } catch {
        return apiClient.createProfile({ ...base, name: `${voice.name} (${engineName})` });
      }
    },
    onSuccess: async (profile) => {
      await queryClient.invalidateQueries({ queryKey: ['profiles'] });
      setSelectedProfileId(profile.id);
      toast({ title: t('generation.presetPicker.added', { name: profile.name }) });
    },
    onError: (err: Error) => {
      toast({
        title: t('generation.presetPicker.addFailed'),
        description: err.message,
        variant: 'destructive',
      });
    },
  });

  const value = saved.some((p) => p.id === selectedProfileId) ? (selectedProfileId ?? '') : '';

  return (
    <Select
      value={value}
      disabled={addVoice.isPending}
      onValueChange={(v) => {
        if (v.startsWith(ADD_PREFIX)) {
          const voice = unsaved.find((u) => u.voice_id === v.slice(ADD_PREFIX.length));
          if (voice) addVoice.mutate(voice);
        } else {
          setSelectedProfileId(v);
        }
      }}
    >
      <SelectTrigger
        className="h-8 text-xs bg-card border-border rounded-full hover:bg-background/50 transition-all"
        aria-label={t('generation.presetPicker.label', { engine: engineName })}
      >
        <SelectValue
          placeholder={t('generation.presetPicker.placeholder', { engine: engineName })}
        />
      </SelectTrigger>
      <SelectContent side="top" className="max-h-72">
        {saved.length > 0 && (
          <SelectGroup>
            <SelectLabel className="text-[10px]">
              {t('generation.presetPicker.yourVoices')}
            </SelectLabel>
            {saved.map((p) => (
              <SelectItem key={p.id} value={p.id} className="text-xs">
                {p.name}
              </SelectItem>
            ))}
          </SelectGroup>
        )}
        {unsaved.length > 0 && (
          <SelectGroup>
            <SelectLabel className="text-[10px]">
              {t('generation.presetPicker.builtIn', { engine: engineName })}
            </SelectLabel>
            {unsaved.map((v) => (
              <SelectItem key={v.voice_id} value={`${ADD_PREFIX}${v.voice_id}`} className="text-xs">
                {v.name}
                <span className="ml-1.5 text-muted-foreground">
                  {v.language} · {t(`generation.presetPicker.gender.${v.gender}`)}
                </span>
              </SelectItem>
            ))}
          </SelectGroup>
        )}
      </SelectContent>
    </Select>
  );
}
