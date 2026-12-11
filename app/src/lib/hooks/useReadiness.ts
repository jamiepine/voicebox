import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { TFunction } from 'i18next';
import { useMemo } from 'react';
import { apiClient } from '@/lib/api/client';
import type { CapabilityId, CapabilityReadiness } from '@/lib/api/types';
import { useServerStore } from '@/stores/serverStore';
import { useUIStore } from '@/stores/uiStore';

export const READINESS_QUERY_KEY = ['readiness'] as const;

/** A capability that can be used now: on disk (it loads on first use) or loading. */
export function isCapabilityUsable(capability: CapabilityReadiness | undefined): boolean {
  return !capability || capability.state === 'ready' || capability.state === 'loading';
}

function formatModelSize(sizeMb: number, language: string): string {
  const gb = sizeMb >= 1024;
  const value = new Intl.NumberFormat(language, { maximumFractionDigits: gb ? 1 : 0 }).format(
    gb ? sizeMb / 1024 : sizeMb,
  );
  return `${value} ${gb ? 'GB' : 'MB'}`;
}

/**
 * Translated sentence for a capability that isn't ready, built from the
 * structured readiness fields. The server's own ``reason`` is English (it also
 * serves API and MCP clients), so the UI only falls back to it as a technical
 * detail; null when the capability is ready.
 */
export function describeCapability(
  t: TFunction,
  language: string,
  capability: CapabilityReadiness,
): string | null {
  const params = {
    capability: t(`readiness.capability.${capability.id}`),
    model: capability.display_name ?? capability.model_name ?? '',
  };
  switch (capability.state) {
    case 'not_downloaded':
      return capability.size_mb
        ? t('readiness.reason.notDownloadedSize', {
            ...params,
            size: formatModelSize(capability.size_mb, language),
          })
        : t('readiness.reason.notDownloaded', params);
    case 'downloading':
      return t('readiness.banner.downloading', params);
    case 'loading':
      return t('readiness.reason.loading', params);
    case 'needs_setup':
      // No engine means the configured model name matched no known model.
      return capability.engine
        ? t('readiness.reason.unavailable', params)
        : t('readiness.reason.unknownModel', params);
    case 'error':
      return t('readiness.reason.error', params);
    default:
      return null;
  }
}

/**
 * Readiness of Speech, Dictation, Transcription and Writing help from
 * GET /system/readiness. Speech follows the model picked in the generate box.
 * Polls every second while something downloads or loads, else every 5 s;
 * model downloads and deletes also invalidate it so changes show at once.
 */
export function useReadiness() {
  const serverUrl = useServerStore((state) => state.serverUrl);
  const speechModel = useUIStore((state) => state.selectedSpeechModel);

  const query = useQuery({
    queryKey: [...READINESS_QUERY_KEY, serverUrl, speechModel],
    queryFn: () => apiClient.getReadiness(speechModel),
    refetchInterval: (q) =>
      q.state.data?.capabilities.some((c) => c.state === 'downloading' || c.state === 'loading')
        ? 1000
        : 5000,
    retry: false,
  });

  const byId = useMemo(() => {
    const map: Partial<Record<CapabilityId, CapabilityReadiness>> = {};
    for (const capability of query.data?.capabilities ?? []) map[capability.id] = capability;
    return map;
  }, [query.data]);

  return {
    ...query,
    capabilities: query.data?.capabilities ?? [],
    get: (id: CapabilityId) => byId[id],
  };
}

/** Download (or retry) the model a capability is missing. */
export function useReadinessDownload() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (capability: CapabilityReadiness) => {
      if (!capability.model_name) throw new Error('Nothing to download');
      return apiClient.triggerModelDownload(capability.model_name);
    },
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: READINESS_QUERY_KEY });
      queryClient.invalidateQueries({ queryKey: ['activeTasks'] });
    },
  });
}
