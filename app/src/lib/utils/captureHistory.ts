import type { apiClient } from '@/lib/api/client';
import type { CaptureListResponse } from '@/lib/api/types';

const PAGE_SIZE = 200;

type Reader = Pick<typeof apiClient, 'listCaptures'>;
type Remover = Pick<typeof apiClient, 'deleteCapture'>;

async function readPages(
  client: Reader,
  pages: number,
  onPage?: (page: CaptureListResponse) => void,
) {
  const ids = new Set<string>();
  let expected: number | undefined;
  do {
    const { items, total } = await client.listCaptures(PAGE_SIZE, ids.size);
    expected ??= total;
    const before = ids.size;
    for (const item of items) ids.add(item.id);
    if (
      total !== expected ||
      ids.size !== before + items.length ||
      ids.size > total ||
      (!items.length && ids.size < total)
    ) {
      throw new Error('Capture history changed. Please try again.');
    }
    onPage?.({ items, total });
    pages--;
  } while (ids.size < expected && pages > 0);
  return [...ids];
}

export async function loadCaptureHistory(
  client: Reader,
  pages: number,
): Promise<CaptureListResponse> {
  const result: CaptureListResponse = { items: [], total: 0 };
  await readPages(client, pages, ({ items, total }) => {
    result.items.push(...items);
    result.total = total;
  });
  return result;
}

// Read every ID before the dialog opens. Deleting while paging by offset
// skips rows, and fetching again on confirm would include new recordings.
export function snapshotCaptureIds(client: Reader) {
  return readPages(client, Infinity);
}

export async function deleteCaptureIds(client: Remover, ids: readonly string[]) {
  const deleted: string[] = [];
  const failed: string[] = [];
  // Each request unlinks one audio file and commits a SQLite transaction.
  // Avoid a burst of concurrent writes, and retain failures for retry.
  for (const id of new Set(ids)) {
    try {
      await client.deleteCapture(id);
      deleted.push(id);
    } catch {
      failed.push(id);
    }
  }
  return { deleted, failed };
}
