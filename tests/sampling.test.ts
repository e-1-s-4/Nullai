import test from 'node:test';
import assert from 'node:assert/strict';
import {
  argmaxLogits,
  createSeededRandom,
  hasRepetitionDoomLoop,
  sampleFromLogits,
} from '../lib/inference/sampling';

test('argmaxLogits ignores NaN/Infinity and returns highest finite index', () => {
  const logits = new Float32Array([Number.NaN, -3.5, 4.25, Number.POSITIVE_INFINITY, 1.0]);
  assert.equal(argmaxLogits(logits), 2);
});

test('sampleFromLogits handles greedy doSample=false, temperature <= 0, and repetitionPenalty', () => {
  const logits = new Float32Array([1.0, 2.0, 1.8]);
  assert.equal(sampleFromLogits(logits, { temperature: 0, topP: 1 }), 1);
  // Explicit doSample: false overrides non-zero temperature and non-unit topP/topK
  assert.equal(
    sampleFromLogits(logits, { doSample: false, temperature: 0.9, topP: 0.5, topK: 1 }, () => 0.99),
    1
  );

  // Penalize token 1 strongly so token 2 becomes argmax (2.0 / 1.5 = 1.333 < 1.8)
  assert.equal(
    sampleFromLogits(logits, {
      doSample: false,
      temperature: 0.7,
      topP: 0.9,
      repetitionPenalty: 1.5,
      recentTokenIds: [1],
    }),
    2
  );
  // Original array must not be mutated
  assert.equal(logits[1], 2.0);
});

test('sampleFromLogits handles NaN logits, top-p, top-k, and low-probability tail inclusion', () => {
  const allNan = new Float32Array([Number.NaN, Number.NaN, Number.NaN]);
  assert.equal(sampleFromLogits(allNan, { temperature: 0.8, topP: 0.9 }), 0);

  const peaked = new Float32Array([0, 10, 8, -20]);
  // With randomFn = 0.0 -> picks top token (1); randomFn = 0.95 -> picks within top-p nucleus (2)
  assert.equal(sampleFromLogits(peaked, { doSample: true, temperature: 1.0, topP: 0.99 }, () => 0.0), 1);
  assert.equal(sampleFromLogits(peaked, { doSample: true, temperature: 1.0, topP: 0.99 }, () => 0.95), 2);

  // Top-k = 1 forces greedy top token even with randomFn = 0.999
  assert.equal(
    sampleFromLogits(peaked, { doSample: true, temperature: 1.0, topP: 1.0, topK: 1 }, () => 0.999),
    1
  );
  // Top-k = 2 restricts candidates to {1, 2} and excludes tail index 0
  assert.equal(
    sampleFromLogits(peaked, { doSample: true, temperature: 1.0, topP: 1.0, topK: 2 }, () => 0.999),
    2
  );

  // Tail inclusion: token 3 has exp(-20) ~ 2e-9 -> p > 0 under Float64, so topP = 1.0 with topK = 0 includes it at r -> 1
  const tailLogits = new Float32Array([5, 0, -5, -12]);
  assert.equal(
    sampleFromLogits(tailLogits, { doSample: true, temperature: 1.0, topP: 1.0, topK: 0 }, () => 0.999999999),
    3
  );
});

test('createSeededRandom produces deterministic identical streams for the same seed and diverges across seeds', () => {
  const rngA1 = createSeededRandom(42);
  const rngA2 = createSeededRandom(42);
  const rngB = createSeededRandom(1337);

  const seqA1 = Array.from({ length: 8 }, () => rngA1());
  const seqA2 = Array.from({ length: 8 }, () => rngA2());
  const seqB = Array.from({ length: 8 }, () => rngB());

  assert.deepEqual(seqA1, seqA2);
  assert.notDeepEqual(seqA1, seqB);
  for (const v of seqA1) {
    assert.ok(v >= 0 && v < 1);
  }
});

test('hasRepetitionDoomLoop detects 8+ exact repeats while tolerating shorter runs', () => {
  const sevenRepeats = Array.from({ length: 21 }, (_, i) => [10, 20, 30][i % 3]);
  assert.equal(hasRepetitionDoomLoop(sevenRepeats, 8), false);

  const eightRepeats = [1, 2, ...Array.from({ length: 24 }, (_, i) => [10, 20, 30][i % 3])];
  assert.equal(hasRepetitionDoomLoop(eightRepeats, 8), true);

  assert.equal(hasRepetitionDoomLoop(new Array(16).fill(99), 8), false);
  assert.equal(hasRepetitionDoomLoop(new Array(24).fill(99), 8), true);
});

