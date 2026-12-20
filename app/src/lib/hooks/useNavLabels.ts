import { useEffect, useState } from 'react';
import { useUIStore } from '@/stores/uiStore';

/** Windows at least this wide show the labelled sidebar until the user picks. */
export const NAV_LABELS_AUTO_MIN_WIDTH = 1280;

export const RAIL_WIDTH = '5rem';
export const LABELLED_SIDEBAR_WIDTH = '200px';

function isWideWindow() {
  return typeof window !== 'undefined' && window.innerWidth >= NAV_LABELS_AUTO_MIN_WIDTH;
}

/**
 * Whether the sidebar shows labels: the saved choice, or the window width
 * when the user hasn't chosen yet.
 */
export function useNavLabels(): boolean {
  const saved = useUIStore((state) => state.showNavLabels);
  const [wide, setWide] = useState(isWideWindow);

  useEffect(() => {
    if (saved !== null) return;
    const onResize = () => setWide(isWideWindow());
    onResize();
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [saved]);

  return saved ?? wide;
}
