import { useCallback, useEffect, useRef, useState } from 'react';
import i18n from '@/i18n';
import { isMicrophoneDenied, reportMicrophoneBlocked } from '@/lib/hooks/useMicrophonePermission';
import { convertToWav } from '@/lib/utils/audio';
import { usePlatform } from '@/platform/PlatformContext';
import { useUIStore } from '@/stores/uiStore';

interface UseAudioRecordingOptions {
  maxDurationSeconds?: number;
  onRecordingComplete?: (blob: Blob, duration?: number) => void;
}

export function useAudioRecording({
  maxDurationSeconds,
  onRecordingComplete,
}: UseAudioRecordingOptions = {}) {
  const platform = usePlatform();
  const isTauriRuntime =
    platform.metadata.isTauri &&
    typeof window !== 'undefined' &&
    Boolean((window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__);
  const [isRecording, setIsRecording] = useState(false);
  const [duration, setDuration] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const startTimeRef = useRef<number | null>(null);
  const cancelledRef = useRef<boolean>(false);
  const nativeRecordingRef = useRef<boolean>(false);
  const nativeSessionRef = useRef<number | null>(null);
  const unmountedRef = useRef<boolean>(false);
  const startingRef = useRef<boolean>(false);

  const stopNativeRecording = useCallback(
    async (cancelled: boolean) => {
      const sessionId = nativeSessionRef.current;
      if (!nativeRecordingRef.current || sessionId === null) return;
      nativeRecordingRef.current = false;
      nativeSessionRef.current = null;
      setIsRecording(false);
      if (timerRef.current !== null) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
      const recordedDuration = startTimeRef.current
        ? (Date.now() - startTimeRef.current) / 1000
        : undefined;
      try {
        const { invoke } = await import('@tauri-apps/api/core');
        const wavBase64 = await invoke<string>('stop_mic_capture', { sessionId });
        if (cancelled) return;
        const bin = atob(wavBase64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) {
          bytes[i] = bin.charCodeAt(i);
        }
        const wavBlob = new Blob([bytes], { type: 'audio/wav' });
        onRecordingComplete?.(wavBlob, recordedDuration);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
        }
      }
    },
    [onRecordingComplete],
  );

  const startRecording = useCallback(async () => {
    if (
      startingRef.current ||
      nativeRecordingRef.current ||
      mediaRecorderRef.current?.state === 'recording'
    ) {
      return;
    }
    startingRef.current = true;
    try {
      setError(null);
      chunksRef.current = [];
      cancelledRef.current = false;
      setDuration(0);

      // Dictation runs in its own webview with its own store, so pick up a
      // microphone chosen in Settings since this webview last hydrated.
      await useUIStore.persist.rehydrate();
      const selectedDeviceId = useUIStore.getState().selectedMicDeviceId;

      if (isTauriRuntime) {
        const { invoke } = await import('@tauri-apps/api/core');
        const sessionId = await invoke<number>('start_mic_capture', {
          deviceName: selectedDeviceId,
        });
        if (unmountedRef.current) {
          await invoke('stop_mic_capture', { sessionId }).catch(() => {});
          return;
        }
        nativeSessionRef.current = sessionId;
        nativeRecordingRef.current = true;
        setIsRecording(true);
        startTimeRef.current = Date.now();
        timerRef.current = window.setInterval(() => {
          if (startTimeRef.current) {
            const elapsed = (Date.now() - startTimeRef.current) / 1000;
            setDuration(elapsed);
            if (maxDurationSeconds !== undefined && elapsed >= maxDurationSeconds) {
              void stopNativeRecording(false);
            }
          }
        }, 100);
        return;
      }

      // Check if getUserMedia is available
      // In Tauri, navigator.mediaDevices might not be available immediately
      if (typeof navigator === 'undefined') {
        const errorMsg =
          'Navigator API is not available. This might be a Tauri configuration issue.';
        setError(errorMsg);
        throw new Error(errorMsg);
      }

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        // Try waiting a bit for Tauri webview to initialize
        await new Promise((resolve) => setTimeout(resolve, 100));

        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          console.error('MediaDevices check:', {
            hasNavigator: typeof navigator !== 'undefined',
            hasMediaDevices: !!navigator?.mediaDevices,
            hasGetUserMedia: !!navigator?.mediaDevices?.getUserMedia,
            isTauri: platform.metadata.isTauri,
          });

          const errorMsg = platform.metadata.isTauri
            ? 'Microphone access is not available. Please ensure:\n1. The app has microphone permissions in System Settings (macOS: System Settings > Privacy & Security > Microphone)\n2. You restart the app after granting permissions\n3. You are using Tauri v2 with a webview that supports getUserMedia'
            : 'Microphone access is not available. Please ensure you are using a secure context (HTTPS or localhost) and that your browser has microphone permissions enabled.';
          setError(errorMsg);
          throw new Error(errorMsg);
        }
      }

      // Request microphone access (honor selected device and fall back to bare
      // constraints when WebView2 / Windows drivers reject WebRTC processing).
      const deviceConstraint = selectedDeviceId ? { deviceId: { exact: selectedDeviceId } } : {};
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            ...deviceConstraint,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
      } catch {
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            audio: selectedDeviceId ? { deviceId: { exact: selectedDeviceId } } : true,
          });
        } catch {
          stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        }
      }

      streamRef.current = stream;

      // Create MediaRecorder with preferred MIME type
      const options: MediaRecorderOptions = {
        mimeType: 'audio/webm;codecs=opus',
      };

      // Fallback to default if webm not supported
      if (!MediaRecorder.isTypeSupported(options.mimeType!)) {
        delete options.mimeType;
      }

      const mediaRecorder = new MediaRecorder(stream, options);
      mediaRecorderRef.current = mediaRecorder;

      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onstop = async () => {
        // Snapshot the cancellation flag and recorded duration immediately —
        // cancelRecording() clears chunks and sets cancelledRef synchronously
        // before this async handler runs, so we must check it first.
        const wasCancelled = cancelledRef.current;
        const recordedDuration = startTimeRef.current
          ? (Date.now() - startTimeRef.current) / 1000
          : undefined;

        const webmBlob = new Blob(chunksRef.current, { type: 'audio/webm' });

        // Stop all tracks now that we have the data
        streamRef.current?.getTracks().forEach((track) => {
          track.stop();
        });
        streamRef.current = null;

        // Don't fire completion callback if the recording was cancelled
        if (wasCancelled) return;

        // Convert to WAV format to avoid needing ffmpeg on backend
        try {
          const wavBlob = await convertToWav(webmBlob);
          onRecordingComplete?.(wavBlob, recordedDuration);
        } catch (err) {
          console.error('Error converting audio to WAV:', err);
          // Fallback to original blob if conversion fails
          onRecordingComplete?.(webmBlob, recordedDuration);
        }
      };

      mediaRecorder.onerror = (event) => {
        setError('Recording error occurred');
        console.error('MediaRecorder error:', event);
      };

      // WebKit's MediaRecorder drops the WebM EBML header from chunks when
      // started with a timeslice, so concatenated blobs fail to parse in
      // both AudioContext and ffmpeg. Starting with no timeslice produces
      // exactly one dataavailable on stop() with a valid container.
      mediaRecorder.start();
      setIsRecording(true);
      startTimeRef.current = Date.now();

      // Start timer
      timerRef.current = window.setInterval(() => {
        if (startTimeRef.current) {
          const elapsed = (Date.now() - startTimeRef.current) / 1000;
          setDuration(elapsed);

          // Auto-stop at max duration when the caller opts in — dictation
          // sessions pass undefined and run until the user releases the
          // chord or hits stop; voice-clone sample recorders pass 29s to
          // keep reference clips short.
          if (maxDurationSeconds !== undefined && elapsed >= maxDurationSeconds) {
            if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
              mediaRecorderRef.current.stop();
              setIsRecording(false);
              if (timerRef.current !== null) {
                clearInterval(timerRef.current);
                timerRef.current = null;
              }
            }
          }
        }
      }, 100);
    } catch (err) {
      setIsRecording(false);
      if (await isMicrophoneDenied(err)) {
        reportMicrophoneBlocked(platform.metadata.isTauri);
        setError(i18n.t('microphonePermission.blockedError'));
        return;
      }
      const errorMessage =
        err instanceof Error
          ? err.message
          : typeof err === 'string'
            ? err
            : 'Failed to access microphone. Please check permissions.';
      setError(errorMessage);
    } finally {
      startingRef.current = false;
    }
  }, [
    maxDurationSeconds,
    onRecordingComplete,
    platform.metadata.isTauri,
    isTauriRuntime,
    stopNativeRecording,
  ]);

  const stopRecording = useCallback(() => {
    if (nativeRecordingRef.current && isRecording) {
      void stopNativeRecording(false);
      return;
    }
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);

      if (timerRef.current !== null) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    }
  }, [isRecording, stopNativeRecording]);

  const cancelRecording = useCallback(() => {
    if (nativeRecordingRef.current) {
      cancelledRef.current = true;
      setDuration(0);
      void stopNativeRecording(true);
      return;
    }
    if (mediaRecorderRef.current) {
      cancelledRef.current = true; // Must be set before stop() triggers onstop
      chunksRef.current = [];
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      setDuration(0);
    }

    // Stop all tracks
    streamRef.current?.getTracks().forEach((track) => {
      track.stop();
    });
    streamRef.current = null;

    if (timerRef.current !== null) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, [stopNativeRecording]);

  // Cleanup on unmount
  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      const sessionId = nativeSessionRef.current;
      if (nativeRecordingRef.current && sessionId !== null) {
        nativeRecordingRef.current = false;
        nativeSessionRef.current = null;
        import('@tauri-apps/api/core')
          .then(({ invoke }) => invoke('stop_mic_capture', { sessionId }).catch(() => {}))
          .catch(() => {});
      }
      if (timerRef.current !== null) {
        clearInterval(timerRef.current);
      }
      streamRef.current?.getTracks().forEach((track) => {
        track.stop();
      });
    };
  }, []);

  return {
    isRecording,
    duration,
    error,
    startRecording,
    stopRecording,
    cancelRecording,
  };
}
