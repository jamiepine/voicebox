import { useEffect, useRef } from 'react';

export const DUB_MEDIA_EXTENSIONS = [
  'mp4',
  'mov',
  'mkv',
  'webm',
  'm4v',
  'wav',
  'mp3',
  'm4a',
  'flac',
  'ogg',
] as const;

const VIDEO_EXTENSIONS = new Set(['mp4', 'mov', 'mkv', 'webm', 'm4v']);

export const DUB_MEDIA_ACCEPT = DUB_MEDIA_EXTENSIONS.map((ext) => `.${ext}`).join(',');

export type DubSource =
  | { kind: 'file'; file: File; name: string }
  | { kind: 'path'; path: string; name: string };

export function extensionOf(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot >= 0 ? name.slice(dot + 1).toLowerCase() : '';
}

export function isDubMedia(name: string): boolean {
  return (DUB_MEDIA_EXTENSIONS as readonly string[]).includes(extensionOf(name));
}

export function isVideoName(name: string): boolean {
  return VIDEO_EXTENSIONS.has(extensionOf(name));
}

export function baseName(path: string): string {
  return path.split(/[\\/]/).pop() || path;
}

export async function pickNativeMedia(title: string): Promise<DubSource | null> {
  const { open } = await import('@tauri-apps/plugin-dialog');
  const picked = await open({
    title,
    multiple: false,
    directory: false,
    filters: [{ name: 'Media', extensions: [...DUB_MEDIA_EXTENSIONS] }],
  });
  if (!picked || Array.isArray(picked)) return null;
  return { kind: 'path', path: picked, name: baseName(picked) };
}

export async function pickNativeSavePath(
  defaultName: string,
  extension: string,
): Promise<string | null> {
  const { save } = await import('@tauri-apps/plugin-dialog');
  return save({
    defaultPath: defaultName,
    filters: [{ name: extension.toUpperCase(), extensions: [extension] }],
  });
}

/**
 * In the desktop app the webview handles file drops itself and reports paths,
 * so dropped media is read from disk instead of uploaded.
 */
export function useNativeFileDrop(
  enabled: boolean,
  onDrop: (source: DubSource) => void,
  onHover?: (hovering: boolean) => void,
) {
  const dropRef = useRef(onDrop);
  const hoverRef = useRef(onHover);
  dropRef.current = onDrop;
  hoverRef.current = onHover;

  useEffect(() => {
    if (!enabled) return;
    let unlisten: (() => void) | undefined;
    let cancelled = false;
    import('@tauri-apps/api/webview')
      .then(({ getCurrentWebview }) =>
        getCurrentWebview().onDragDropEvent((event) => {
          const payload = event.payload;
          if (payload.type === 'enter' || payload.type === 'over') {
            hoverRef.current?.(true);
          } else if (payload.type === 'leave') {
            hoverRef.current?.(false);
          } else if (payload.type === 'drop') {
            hoverRef.current?.(false);
            const path = payload.paths.find((p) => isDubMedia(p));
            if (path) dropRef.current({ kind: 'path', path, name: baseName(path) });
          }
        }),
      )
      .then((fn) => {
        if (cancelled) fn();
        else unlisten = fn;
      })
      .catch(() => {});
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, [enabled]);
}
