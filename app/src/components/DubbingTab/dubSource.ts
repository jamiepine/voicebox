import { useEffect, useRef } from 'react';
import { usePlatform } from '@/platform/PlatformContext';
import type { Platform } from '@/platform/types';
import { isLocalServerUrl, useServerStore } from '@/stores/serverStore';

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

const MEDIA_FILTERS = [{ name: 'Media', extensions: [...DUB_MEDIA_EXTENSIONS] }];

/**
 * Native file paths only help when the server reads the same disk: the desktop
 * app talking to a backend on this machine. Otherwise media is uploaded and
 * exports are downloaded.
 */
export function useDubNativeFiles(): boolean {
  const platform = usePlatform();
  const serverUrl = useServerStore((s) => s.serverUrl);
  return platform.metadata.isTauri && isLocalServerUrl(serverUrl);
}

export async function pickNativeMedia(
  platform: Platform,
  title: string,
): Promise<DubSource | null> {
  const picked = await platform.filesystem.pickFile(title, MEDIA_FILTERS);
  return picked ? { kind: 'path', path: picked, name: baseName(picked) } : null;
}

export function pickNativeSavePath(
  platform: Platform,
  defaultName: string,
  extension: string,
): Promise<string | null> {
  return platform.filesystem.pickSavePath(defaultName, [
    { name: extension.toUpperCase(), extensions: [extension] },
  ]);
}

/**
 * In the desktop app the webview handles file drops itself and reports paths;
 * the browser delivers drops as DOM events, so this does nothing there.
 */
export function useNativeFileDrop(
  onDrop: (path: string | null) => void,
  onHover?: (hovering: boolean) => void,
) {
  const platform = usePlatform();
  const dropRef = useRef(onDrop);
  const hoverRef = useRef(onHover);
  dropRef.current = onDrop;
  hoverRef.current = onHover;

  useEffect(
    () =>
      platform.filesystem.subscribeToFileDrops((event) => {
        if (event.type === 'hover') hoverRef.current?.(true);
        else if (event.type === 'leave') hoverRef.current?.(false);
        else {
          hoverRef.current?.(false);
          dropRef.current(event.paths.find((p) => isDubMedia(p)) ?? null);
        }
      }),
    [platform],
  );
}
