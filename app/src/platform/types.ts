/**
 * Platform abstraction types
 * These interfaces define the contract that platform implementations must fulfill
 */

export interface FileFilter {
  name: string;
  extensions: string[];
}

export type AppFolder = 'generations' | 'captures' | 'models';

export type FileDropEvent =
  | { type: 'hover' }
  | { type: 'leave' }
  | { type: 'drop'; paths: string[] };

export interface PlatformFilesystem {
  /** Save dialog, then write. A Response from ``contents`` is streamed to disk on desktop, so large files never sit in memory. */
  saveFile(
    filename: string,
    contents: Blob | (() => Promise<Blob | Response>),
    filters?: FileFilter[],
  ): Promise<string | null>;
  openAppFolder(folder: AppFolder): Promise<void>;
  pickDirectory(title: string): Promise<string | null>;
  /** Native open dialog for one file; returns its path, or null when cancelled or unsupported. */
  pickFile(title: string, filters?: FileFilter[]): Promise<string | null>;
  /** Native save dialog; returns the chosen path without writing, or null when cancelled or unsupported. */
  pickSavePath(defaultName: string, filters?: FileFilter[]): Promise<string | null>;
  /** Files dropped on the window as native paths. Browsers deliver drops as DOM events instead. */
  subscribeToFileDrops(callback: (event: FileDropEvent) => void): () => void;
}

export interface UpdateStatus {
  checking: boolean;
  available: boolean;
  version?: string;
  downloading: boolean;
  installing: boolean;
  readyToInstall: boolean;
  error?: string;
  downloadProgress?: number; // 0-100 percentage
  downloadedBytes?: number;
  totalBytes?: number;
}

export interface PlatformUpdater {
  checkForUpdates(): Promise<void>;
  downloadAndInstall(): Promise<void>;
  restartAndInstall(): Promise<void>;
  getStatus(): UpdateStatus;
  subscribe(callback: (status: UpdateStatus) => void): () => void;
}

export interface AudioDevice {
  id: string;
  name: string;
  is_default: boolean;
}

export interface PlatformAudio {
  isSystemAudioSupported(): Promise<boolean>;
  startSystemAudioCapture(maxDurationSecs: number): Promise<void>;
  stopSystemAudioCapture(): Promise<Blob>;
  listOutputDevices(): Promise<AudioDevice[]>;
  playToDevices(audioData: Uint8Array, deviceIds: string[]): Promise<void>;
  stopPlayback(): void;
}

export interface ServerLogEntry {
  stream: 'stdout' | 'stderr';
  line: string;
}

export interface PlatformLifecycle {
  startServer(remote?: boolean, modelsDir?: string | null): Promise<string>;
  stopServer(): Promise<void>;
  restartServer(modelsDir?: string | null): Promise<string>;
  setKeepServerRunning(keep: boolean): Promise<void>;
  setBackendOverride(backend?: string | null): Promise<void>;
  setupWindowCloseHandler(): Promise<void>;
  subscribeToServerLogs(callback: (entry: ServerLogEntry) => void): () => void;
  onServerReady?: () => void;
}

export interface PlatformMetadata {
  getVersion(): Promise<string>;
  isTauri: boolean;
}

export interface Platform {
  filesystem: PlatformFilesystem;
  updater: PlatformUpdater;
  audio: PlatformAudio;
  lifecycle: PlatformLifecycle;
  metadata: PlatformMetadata;
}
