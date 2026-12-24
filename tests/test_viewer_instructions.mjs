import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {test} from 'node:test';

const source = await readFile(new URL('../src/loom_data/viewer/instructions.js', import.meta.url), 'utf8');
const {intervals} = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));

test('prefix, interior and suffix gaps have no label', () => {
  const a = {start: 2, end: 5, text: 'Pick up'};
  const b = {start: 7, end: 8, text: 'Place'};
  const c = {start: 8, end: 9, text: 'Release'};
  assert.deepEqual(intervals([a, b, c], 10), [
    {start: 0, end: 2}, a, {start: 5, end: 7}, b, c, {start: 9, end: 10},
  ]);
  assert.deepEqual(intervals([], 10), [{start: 0, end: 10}]);
});
