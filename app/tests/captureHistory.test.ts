import { describe, expect, mock, test } from 'bun:test';
import type { CaptureListResponse, CaptureResponse } from '../src/lib/api/types';
import {
  deleteCaptureIds,
  loadCaptureHistory,
  snapshotCaptureIds,
} from '../src/lib/utils/captureHistory';

const item = (id: string) => ({ id }) as CaptureResponse;

describe('capture history', () => {
  test('freezes all pages before confirmation, leaving later captures alone', async () => {
    const rows = Array.from({ length: 406 }, (_, i) => item(String(i)));
    const list = mock(async (limit = 50, offset = 0) => ({
      total: rows.length,
      items: rows.slice(offset, offset + limit),
    }));
    const remove = mock(async (_id: string) => ({ message: 'ok' }));
    const client = { listCaptures: list, deleteCapture: remove };
    const snapshot = await snapshotCaptureIds(client);
    expect(list.mock.calls).toEqual([
      [200, 0],
      [200, 200],
      [200, 400],
    ]);
    expect(remove).not.toHaveBeenCalled();
    expect((await loadCaptureHistory(client, 2)).items).toEqual(rows.slice(0, 400));
    rows.unshift(item('new'));
    const result = await deleteCaptureIds(client, snapshot);
    expect(result.deleted).toEqual(rows.slice(1).map((row) => row.id));
    expect(remove).not.toHaveBeenCalledWith('new');
  });

  test('rejects inconsistent pages before any deletion', async () => {
    const list = mock(async (): Promise<CaptureListResponse> => ({ total: 0, items: [] }));
    for (const next of [
      { total: 3, items: [item('b')] },
      { total: 2, items: [item('a')] },
      { total: 2, items: [] },
    ]) {
      list.mockResolvedValueOnce({ total: 2, items: [item('a')] }).mockResolvedValueOnce(next);
      await expect(snapshotCaptureIds({ listCaptures: list })).rejects.toThrow('changed');
    }
  });

  test('empty history has no deletion targets', async () => {
    const listCaptures = async () => ({ total: 0, items: [] });
    expect(await snapshotCaptureIds({ listCaptures })).toEqual([]);
  });

  test('only deletes checked IDs once and separates partial failures', async () => {
    const remove = mock(async (id: string) => {
      if (id === 'b') throw new Error('busy');
      return { message: 'ok' };
    });
    expect(await deleteCaptureIds({ deleteCapture: remove }, ['a', 'b', 'c', 'a'])).toEqual({
      deleted: ['a', 'c'],
      failed: ['b'],
    });
    expect(remove.mock.calls).toEqual([['a'], ['b'], ['c']]);
  });
});
