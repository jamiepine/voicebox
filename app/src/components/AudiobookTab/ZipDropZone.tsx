import { FileArchive, Loader2, Upload, X } from 'lucide-react';
import {
  forwardRef,
  type ReactNode,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { useToast } from '@/components/ui/use-toast';
import type { AudiobookProjectDetail } from '@/lib/api/types';
import { useImportAudiobook } from '@/lib/hooks/useAudiobook';
import { cn } from '@/lib/utils/cn';
import { formatFileSize } from '@/lib/utils/format';

/** Server-side cap on the uploaded zip (spec: <= 200 MB). */
const MAX_ZIP_BYTES = 200 * 1024 * 1024;

export interface ZipDropZoneHandle {
  /** Open the native file picker (click-to-browse fallback). */
  browse: () => void;
}

interface ZipDropZoneProps {
  children: ReactNode;
  className?: string;
  /** Profile assigned to the new project at import time (pre-selection). */
  defaultProfileId?: string | null;
  onImported: (project: AudiobookProjectDetail) => void;
}

interface UploadState {
  fileName: string;
  fileSize: number;
  fraction: number;
}

function hasFiles(event: React.DragEvent): boolean {
  return !!event.dataTransfer?.types && Array.from(event.dataTransfer.types).includes('Files');
}

function isZip(file: File): boolean {
  return file.name.toLowerCase().endsWith('.zip');
}

/**
 * Full-area HTML5 drop target for script zips. Uses a dragDepth counter so
 * dragging across child elements does not flicker the overlay. Requires
 * `dragDropEnabled: false` on the Tauri window so drops reach the webview on
 * Windows.
 */
export const ZipDropZone = forwardRef<ZipDropZoneHandle, ZipDropZoneProps>(function ZipDropZone(
  { children, className, defaultProfileId, onImported },
  ref,
) {
  const { t } = useTranslation();
  const { toast } = useToast();
  const importAudiobook = useImportAudiobook();
  const inputRef = useRef<HTMLInputElement>(null);
  const dragDepthRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const uploadFractionRef = useRef(0);
  const [isDragging, setIsDragging] = useState(false);
  const [upload, setUpload] = useState<UploadState | null>(null);

  useImperativeHandle(ref, () => ({
    browse: () => inputRef.current?.click(),
  }));

  // Stop a file dropped just outside the zone from navigating the webview.
  useEffect(() => {
    const prevent = (e: DragEvent) => {
      if (e.dataTransfer && Array.from(e.dataTransfer.types).includes('Files')) {
        e.preventDefault();
      }
    };
    window.addEventListener('dragover', prevent);
    window.addEventListener('drop', prevent);
    return () => {
      window.removeEventListener('dragover', prevent);
      window.removeEventListener('drop', prevent);
    };
  }, []);

  // Leaving the tab: an upload still in flight is aborted (and the user told
  // so); once the zip is on the server, aborting would not stop the import, so
  // let it finish — the project shows up in the list when it is ready.
  // biome-ignore lint/correctness/useExhaustiveDependencies: unmount-only cleanup
  useEffect(
    () => () => {
      if (!abortRef.current) return;
      if (uploadFractionRef.current < 1) {
        abortRef.current.abort();
        toast({ title: t('audiobook.import.cancelledByNavigation'), variant: 'destructive' });
      } else {
        toast({ title: t('audiobook.import.continuesInBackground') });
      }
    },
    [],
  );

  const startImport = useCallback(
    (files: FileList | File[]) => {
      if (upload) {
        toast({ title: t('audiobook.import.busy'), variant: 'destructive' });
        return;
      }
      const list = Array.from(files);
      const file = list.find(isZip);
      if (!file) {
        toast({
          title: t('audiobook.import.notZip'),
          description: t('audiobook.import.notZipDescription'),
          variant: 'destructive',
        });
        return;
      }
      if (file.size > MAX_ZIP_BYTES) {
        toast({
          title: t('audiobook.import.tooLarge'),
          description: t('audiobook.import.tooLargeDescription', {
            size: formatFileSize(file.size),
          }),
          variant: 'destructive',
        });
        return;
      }
      if (list.length > 1) {
        toast({ title: t('audiobook.import.onlyFirst', { name: file.name }) });
      }

      const controller = new AbortController();
      abortRef.current = controller;
      uploadFractionRef.current = 0;
      setUpload({ fileName: file.name, fileSize: file.size, fraction: 0 });

      importAudiobook.mutate(
        {
          file,
          profileId: defaultProfileId ?? undefined,
          signal: controller.signal,
          onUploadProgress: (fraction) => {
            uploadFractionRef.current = fraction;
            setUpload((prev) => (prev ? { ...prev, fraction } : prev));
          },
        },
        {
          onSuccess: (project) => {
            toast({
              title: t('audiobook.import.success'),
              description: t('audiobook.import.successDescription', {
                name: project.name,
                count: project.chapters.length,
              }),
            });
            onImported(project);
          },
          onError: (error) => {
            if (error instanceof DOMException && error.name === 'AbortError') return;
            toast({
              title: t('audiobook.import.failed'),
              description: error.message,
              variant: 'destructive',
            });
          },
          onSettled: () => {
            abortRef.current = null;
            setUpload(null);
          },
        },
      );
    },
    [upload, toast, t, importAudiobook, defaultProfileId, onImported],
  );

  const uploadPercent = upload ? Math.round(upload.fraction * 100) : 0;
  const isProcessing = !!upload && upload.fraction >= 1;

  return (
    // biome-ignore lint/a11y/noStaticElementInteractions: container is a file drop target; click-to-browse is a real button
    <div
      className={cn('relative', className)}
      onDragEnter={(e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        dragDepthRef.current += 1;
        setIsDragging(true);
      }}
      onDragOver={(e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        e.dataTransfer.dropEffect = 'copy';
      }}
      onDragLeave={(e) => {
        if (!hasFiles(e)) return;
        dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
        if (dragDepthRef.current === 0) setIsDragging(false);
      }}
      onDrop={(e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        dragDepthRef.current = 0;
        setIsDragging(false);
        if (e.dataTransfer.files?.length) startImport(e.dataTransfer.files);
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".zip,application/zip,application/x-zip-compressed"
        className="hidden"
        onChange={(e) => {
          if (e.target.files?.length) startImport(e.target.files);
          e.target.value = '';
        }}
      />

      {children}

      {isDragging && (
        <div className="absolute inset-0 z-40 pointer-events-none flex items-center justify-center bg-accent/10 border-2 border-dashed border-accent rounded-2xl m-4">
          <div className="flex flex-col items-center gap-2 text-accent">
            <FileArchive className="h-10 w-10" />
            <span className="text-sm font-medium">{t('audiobook.import.dropHere')}</span>
            <span className="text-xs opacity-80">{t('audiobook.import.dropHint')}</span>
          </div>
        </div>
      )}

      {upload && (
        <div className="absolute left-1/2 top-4 z-40 w-[min(28rem,calc(100%-2rem))] -translate-x-1/2 rounded-xl border bg-card p-4 shadow-lg">
          <div className="flex items-center gap-3">
            {isProcessing ? (
              <Loader2 className="h-5 w-5 shrink-0 animate-spin text-accent" />
            ) : (
              <Upload className="h-5 w-5 shrink-0 text-accent" />
            )}
            <div className="min-w-0 flex-1">
              <div className="truncate text-sm font-medium">{upload.fileName}</div>
              <div className="text-xs text-muted-foreground">
                {isProcessing
                  ? t('audiobook.import.processing')
                  : t('audiobook.import.uploading', {
                      percent: uploadPercent,
                      size: formatFileSize(upload.fileSize),
                    })}
              </div>
            </div>
            {!isProcessing && (
              <Button
                variant="ghost"
                size="icon"
                className="h-7 w-7 shrink-0"
                onClick={() => abortRef.current?.abort()}
                aria-label={t('audiobook.import.cancelUpload')}
                title={t('audiobook.import.cancelUpload')}
              >
                <X className="h-4 w-4" />
              </Button>
            )}
          </div>
          <Progress value={isProcessing ? 100 : uploadPercent} className="mt-3 h-2" />
        </div>
      )}
    </div>
  );
});

interface ZipDropPromptProps {
  onBrowse: () => void;
  className?: string;
}

/** Empty-state call to action: drop a zip anywhere or click to browse. */
export function ZipDropPrompt({ onBrowse, className }: ZipDropPromptProps) {
  const { t } = useTranslation();
  return (
    <button
      type="button"
      onClick={onBrowse}
      className={cn(
        'w-full flex flex-col items-center justify-center gap-3 text-center py-16 px-6 border-2 border-dashed border-muted rounded-2xl text-muted-foreground hover:border-accent/60 hover:bg-accent/5 transition-colors',
        className,
      )}
    >
      <FileArchive className="h-12 w-12 opacity-60" />
      <div>
        <p className="text-base font-medium text-foreground">{t('audiobook.empty.title')}</p>
        <p className="text-sm mt-1">{t('audiobook.empty.hint')}</p>
      </div>
      <p className="text-xs max-w-md">{t('audiobook.empty.layout')}</p>
    </button>
  );
}
