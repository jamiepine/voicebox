import { describe, expect, test } from 'bun:test';
import type { DesignStartingPoint } from '../src/lib/api/types';
import {
  activeStartingPoint,
  designDetailRows,
  designPromptToSend,
} from '../src/lib/utils/voiceDesign';

const attributes = {
  gender: 'male',
  age: 'elderly',
  pitch: 'low',
  pace: 'slow',
  accent: 'scottish',
  tone: ['gravelly'],
};

const points: DesignStartingPoint[] = [
  { id: 'sage', description: 'An old man with a low voice.', attributes, tips: [] },
  {
    id: 'kid',
    description: 'A cheerful child.',
    attributes: { ...attributes, gender: null, age: 'child' },
    tips: [],
  },
];

describe('design starting points', () => {
  test('sends the trimmed description', () => {
    expect(designPromptToSend('  A calm voice.\n')).toBe('A calm voice.');
  });

  test('marks the chip whose description is the prompt', () => {
    expect(activeStartingPoint('A cheerful child. ', points)?.id).toBe('kid');
  });

  test('an edited prompt no longer matches a chip', () => {
    expect(activeStartingPoint('A cheerful child, whispering.', points)).toBeUndefined();
    expect(activeStartingPoint('', points)).toBeUndefined();
  });

  test('summary rows follow the attributes in a fixed order', () => {
    expect(designDetailRows(points[1].attributes)).toEqual([
      { field: 'gender', value: null },
      { field: 'age', value: 'child' },
      { field: 'pitch', value: 'low' },
      { field: 'pace', value: 'slow' },
      { field: 'accent', value: 'scottish' },
    ]);
  });
});
