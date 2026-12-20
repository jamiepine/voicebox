import { useTranslation } from 'react-i18next';
import {
  formatAudioLength,
  formatSampleRate,
  realTimeFactor,
} from '@/lib/utils/engineCapabilities';
import { formatElapsed } from '@/lib/utils/format';

interface RenderMetadataProps {
  duration: number;
  renderSeconds?: number | null;
  sampleRate?: number | null;
}

/** "4.2s · rendered in 12s · 24 kHz", with the real-time factor as its tooltip. */
export function RenderMetadata({ duration, renderSeconds, sampleRate }: RenderMetadataProps) {
  const { t } = useTranslation();
  const rtf = renderSeconds != null ? realTimeFactor(renderSeconds, duration) : null;
  const parts = [formatAudioLength(duration)];
  if (renderSeconds != null) {
    parts.push(t('history.renderedIn', { time: formatElapsed(renderSeconds) }));
  }
  if (sampleRate) parts.push(formatSampleRate(sampleRate));

  const tooltip =
    rtf != null
      ? t(rtf <= 1 ? 'history.rtfFaster' : 'history.rtfSlower', {
          rtf: rtf.toFixed(2),
          render: formatElapsed(renderSeconds ?? 0),
          audio: formatAudioLength(duration),
        })
      : undefined;

  return <span title={tooltip}>{parts.join(' · ')}</span>;
}
