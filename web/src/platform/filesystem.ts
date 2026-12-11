import type { AppFolder, FileDropEvent, FileFilter, PlatformFilesystem } from '@/platform/types';

export const webFilesystem: PlatformFilesystem = {
  async saveFile(filename, contents, _filters?: FileFilter[]) {
    // Browser: trigger download
    const data = typeof contents === 'function' ? await contents() : contents;
    const blob = data instanceof Response ? await data.blob() : data;
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    window.URL.revokeObjectURL(url);
    document.body.removeChild(a);
    return filename;
  },

  async openAppFolder(_folder: AppFolder) {
    // No filesystem access in browser
  },

  async pickDirectory(_title: string) {
    return null;
  },

  async pickFile(_title: string, _filters?: FileFilter[]) {
    return null;
  },

  async pickSavePath(_defaultName: string, _filters?: FileFilter[]) {
    return null;
  },

  subscribeToFileDrops(_callback: (event: FileDropEvent) => void) {
    return () => {};
  },
};
