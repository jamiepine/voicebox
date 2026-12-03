import { invoke } from '@tauri-apps/api/core';
import type { AppFolder, FileDropEvent, FileFilter, PlatformFilesystem } from '@/platform/types';

export const tauriFilesystem: PlatformFilesystem = {
  async saveFile(filename, contents, filters?: FileFilter[]) {
    const { save } = await import('@tauri-apps/plugin-dialog');
    const { writeFile } = await import('@tauri-apps/plugin-fs');

    const filePath = await save({
      defaultPath: filename,
      filters: filters || [],
    });

    if (!filePath) return null; // User cancelled the dialog

    const resolvedPath =
      typeof filePath === 'string' ? filePath : (filePath as { path: string }).path;

    if (!resolvedPath) {
      throw new Error('Failed to resolve save path from dialog');
    }

    const blob = typeof contents === 'function' ? await contents() : contents;
    const arrayBuffer = await blob.arrayBuffer();
    await writeFile(resolvedPath, new Uint8Array(arrayBuffer));
    return resolvedPath;
  },

  async openAppFolder(folder: AppFolder) {
    await invoke('reveal_app_folder', { folder });
  },

  async pickDirectory(title: string) {
    const { open } = await import('@tauri-apps/plugin-dialog');
    const selected = await open({ directory: true, title });
    if (!selected) return null;
    const dir = typeof selected === 'string' ? selected : (selected as { path: string }).path;
    return dir || null;
  },

  async pickFile(title: string, filters?: FileFilter[]) {
    const { open } = await import('@tauri-apps/plugin-dialog');
    const picked = await open({ title, multiple: false, directory: false, filters: filters || [] });
    if (!picked || Array.isArray(picked)) return null;
    return picked;
  },

  async pickSavePath(defaultName: string, filters?: FileFilter[]) {
    const { save } = await import('@tauri-apps/plugin-dialog');
    return save({ defaultPath: defaultName, filters: filters || [] });
  },

  subscribeToFileDrops(callback: (event: FileDropEvent) => void) {
    let unlisten: (() => void) | undefined;
    let cancelled = false;
    import('@tauri-apps/api/webview')
      .then(({ getCurrentWebview }) =>
        getCurrentWebview().onDragDropEvent((event) => {
          const payload = event.payload;
          if (payload.type === 'enter' || payload.type === 'over') callback({ type: 'hover' });
          else if (payload.type === 'leave') callback({ type: 'leave' });
          else if (payload.type === 'drop') callback({ type: 'drop', paths: payload.paths });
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
  },
};
