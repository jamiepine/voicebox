import { describe, expect, test } from 'bun:test';
import { deliverDictation, type DictateDeliveryDeps } from '../src/lib/utils/dictateDelivery';

const focus = { pid: 42, bundle_id: 'com.example.app', role: 'AXTextField' };

function makeDeps(overrides: Partial<DictateDeliveryDeps> = {}) {
  const calls: string[] = [];
  const deps: DictateDeliveryDeps = {
    invoke: async (cmd) => {
      calls.push(cmd);
      return cmd === 'paste_final_text' ? true : undefined;
    },
    writeClipboard: async () => {
      calls.push('webview-clipboard');
    },
    onAccessibilityMissing: () => {
      calls.push('accessibility-missing');
    },
    ...overrides,
  };
  return { deps, calls };
}

describe('deliverDictation', () => {
  test('pastes when a focus target exists and never touches copy', async () => {
    const { deps, calls } = makeDeps();
    expect(await deliverDictation('hello', focus, deps)).toBe('pasted');
    expect(calls).toEqual(['paste_final_text']);
  });

  test('copies to the clipboard when there is no paste target', async () => {
    const { deps, calls } = makeDeps();
    expect(await deliverDictation('hello', null, deps)).toBe('copied');
    expect(calls).toEqual(['copy_final_text']);
  });

  test('falls back to the webview clipboard when the native copy is unsupported', async () => {
    const { deps, calls } = makeDeps({
      invoke: async () => {
        throw new Error('clipboard snapshot is not yet implemented on this platform');
      },
    });
    expect(await deliverDictation('hello', null, deps)).toBe('copied');
    expect(calls).toEqual(['webview-clipboard']);
  });

  test('reports failure, not a copy, when both clipboard paths fail', async () => {
    const { deps } = makeDeps({
      invoke: async () => {
        throw new Error('nope');
      },
      writeClipboard: async () => {
        throw new Error('denied');
      },
    });
    expect(await deliverDictation('hello', null, deps)).toBe('failed');
  });

  test('skips blank transcripts', async () => {
    const { deps, calls } = makeDeps();
    expect(await deliverDictation('   ', null, deps)).toBe('skipped');
    expect(calls).toEqual([]);
  });

  test('a paste skipped by the backend (Voicebox focused) is not reported as a paste', async () => {
    const { deps } = makeDeps({ invoke: async () => false });
    expect(await deliverDictation('hello', focus, deps)).toBe('skipped');
  });

  test('missing accessibility permission still prompts and does not copy', async () => {
    const { deps, calls } = makeDeps({
      invoke: async () => {
        throw new Error('Accessibility permission required for auto-paste.');
      },
    });
    expect(await deliverDictation('hello', focus, deps)).toBe('failed');
    expect(calls).toEqual(['accessibility-missing']);
  });
});
