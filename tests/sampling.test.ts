import test from 'node:test';
import assert from 'node:assert/strict';
import { argmaxLogits, sampleFromLogits } from '../lib/inference/sampling';

test('argmaxLogits ignores NaN/Infinity and returns highest finite index', () => {
  const logits = new Float32Array([Number.NaN, -3.5, 4.25, Number.POSITIVE_INFINITY, 1.0]);
  assert.equal(argmaxLogits(logits), 2);
});

test('sampleFromLogits handles greedy temperature <= 0 and repetitionPenalty', () => {
  const logits = new Float32Array([1.0, 2.0, 1.8]);
  assert.equal(sampleFromLogits(logits, { temperature: 0, topP: 1 }), 1);

  // Penalize token 1 strongly so token 2 becomes argmax (2.0 / 1.5 = 1.333 < 1.8)
  assert.equal(
    sampleFromLogits(logits, {
      temperature: 0,
      topP: 1,
      repetitionPenalty: 1.5,
      recentTokenIds: [1],
    }),
    2
  );
  // Original array must not be mutated
  assert.equal(logits[1], 2.0);
});

test('sampleFromLogits handles NaN logits and top-p deterministic sampling safely', () => {
  const allNan = new Float32Array([Number.NaN, Number.NaN, Number.NaN]);
  assert.equal(sampleFromLogits(allNan, { temperature: 0.8, topP: 0.9 }), 0);

  const peaked = new Float32Array([0, 10, 8, -20]);
  // With randomFn = 0.0 -> picks top token (1); randomFn = 0.9999 -> picks within top-p nucleus
  assert.equal(sampleFromLogits(peaked, { temperature: 1.0, topP: 0.99 }, () => 0.0), 1);
  assert.equal(sampleFromLogits(peaked, { temperature: 1.0, topP: 0.99 }, () => 0.95), 2);
});
