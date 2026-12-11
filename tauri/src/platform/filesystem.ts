import { invoke } from '@tauri-apps/api/core';
import type { AppFolder, FileDropEvent, FileFilter, PlatformFilesystem } from '@/platform/types';

// A stream goes to a temp file in the app cache first, so a failed download never
// touches an existing file at the destination.
async function streamToFile(body: ReadableStream<Uint8Array>, dest: string) {
  const { appCacheDir, join } = await import('@tauri-apps/api/path');
  const { copyFile, mkdir, open, remove, rename } = await import('@tauri-apps/plugin-fs');
  const dir = await join(await appCacheDir(), 'downloads');
  await mkdir(dir, { recursive: true });
  const tmp = await join(dir, `${crypto.randomUUID()}.part`);
  try {
    const file = await open(tmp, { write: true, createNew: true });
    try {
      const reader = body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        // A native write may be short; keep writing until the whole chunk is on disk.
        let offset = 0;
        while (offset < value.length) {
          const written = await file.write(value.subarray(offset));
          if (written <= 0) throw new Error('Could not write the download to disk');
          offset += written;
        }
      }
    } finally {
      await file.close();
    }
    try {
      await rename(tmp, dest);
    } catch {
      // Another volume: copy, which replaces the destination only now that the download is whole.
      await copyFile(tmp, dest);
    }
  } finally {
    await remove(tmp).catch(() => {});
  }
}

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

    const data = typeof contents === 'function' ? await contents() : contents;
    if (data instanceof Response && data.body) {
      await streamToFile(data.body, resolvedPath);
      return resolvedPath;
    }
    const blob = data instanceof Response ? await data.blob() : data;
    await writeFile(resolvedPath, new Uint8Array(await blob.arrayBuffer()));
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
