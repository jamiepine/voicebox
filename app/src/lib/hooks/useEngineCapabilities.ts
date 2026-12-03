import { useQuery } from '@tanstack/react-query';
import { useMemo } from 'react';
import { apiClient } from '@/lib/api/client';
import type { EngineCapabilities } from '@/lib/api/types';

/** What each TTS engine can do, keyed by engine. Static for a server's lifetime. */
export function useEngineCapabilities(): ReadonlyMap<string, EngineCapabilities> {
  const { data } = useQuery({
    queryKey: ['engineCapabilities'],
    queryFn: () => apiClient.listEngines(),
    staleTime: Number.POSITIVE_INFINITY,
  });
  return useMemo(() => new Map((data?.engines ?? []).map((caps) => [caps.engine, caps])), [data]);
}
