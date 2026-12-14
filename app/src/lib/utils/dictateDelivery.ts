import type { FocusSnapshot } from '@/lib/api/types';

export type DictateDelivery = 'pasted' | 'copied' | 'skipped' | 'failed';

export interface DictateDeliveryDeps {
  invoke: (cmd: string, args: Record<string, unknown>) => Promise<unknown>;
  writeClipboard: (text: string) => Promise<void>;
  onAccessibilityMissing: () => void;
}

/**
 * Decide what happens to a finished dictation transcript. With a focus
 * snapshot the text is pasted into that app; without one there is no paste
 * target, so it is left on the clipboard instead and the caller tells the
 * user so. Returns what actually happened so the UI never claims a copy that
 * did not land.
 */
export async function deliverDictation(
  text: string,
  focus: FocusSnapshot | null,
  deps: DictateDeliveryDeps,
): Promise<DictateDelivery> {
  if (!text.trim()) return 'skipped';
  if (!focus) {
    try {
      await deps.invoke('copy_final_text', { text });
      return 'copied';
    } catch (err) {
      console.warn('[dictate] copy_final_text failed:', err);
    }
    try {
      await deps.writeClipboard(text);
      return 'copied';
    } catch (err) {
      console.warn('[dictate] clipboard fallback failed:', err);
      return 'failed';
    }
  }
  try {
    const pasted = await deps.invoke('paste_final_text', { text, focus });
    return pasted === false ? 'skipped' : 'pasted';
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (/accessibility/i.test(msg)) deps.onAccessibilityMissing();
    console.warn('[dictate] paste_final_text failed:', err);
    return 'failed';
  }
}
