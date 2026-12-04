import type { AcceleratorReport } from '@/lib/api/types';
import { useServerHealth } from '@/lib/hooks/useServer';

/**
 * Below this much total VRAM the 1.7B Qwen models tend to run out of memory
 * while loading (bf16 weights plus the speech tokenizer need about 5 GB).
 * 4 GB cards report about 3.7 GiB; 6 GB cards report 5.6 GiB or more.
 */
export const SMALL_GPU_VRAM_MB = 5632;

/** Total VRAM of the GPU the server generates on, or null when unknown or not a CUDA/ROCm GPU. */
export function selectedGpuVramMb(accelerator: AcceleratorReport | undefined): number | null {
  if (!accelerator || accelerator.fallback_to_cpu || accelerator.selected !== 'cuda') return null;
  const test = accelerator.self_tests.find((t) => t.device === 'cuda' && t.status === 'passed');
  const total = test?.details?.vram_total_mb;
  return typeof total === 'number' && total > 0 ? total : null;
}

/** VRAM of the active GPU when it is too small for the 1.7B models, else null. */
export function useSmallGpuVramMb(): number | null {
  const { data: health } = useServerHealth();
  const vram = selectedGpuVramMb(health?.accelerator);
  return vram !== null && vram < SMALL_GPU_VRAM_MB ? vram : null;
}
