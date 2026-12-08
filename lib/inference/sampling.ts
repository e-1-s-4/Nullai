/**
 * Shared logits decoding and sampling utilities for CPU/WASM and WebGPU engines.
 */

export interface SampleOptions {
  doSample?: boolean;
  temperature: number;
  topP: number;
  topK?: number;
  repetitionPenalty?: number;
  recentTokenIds?: ArrayLike<number>;
  suppressTokenIds?: ArrayLike<number>;
}

/**
 * Deterministic Mulberry32 PRNG for reproducible seeded sampling.
 */
export function createSeededRandom(seed: number): () => number {
  let state = (Math.trunc(seed) >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function applySuppressedTokensInPlace(
  logits: Float32Array,
  suppressTokenIds?: ArrayLike<number>
): void {
  if (!suppressTokenIds || suppressTokenIds.length === 0) return;
  for (let i = 0; i < suppressTokenIds.length; i++) {
    const tid = suppressTokenIds[i];
    if (tid >= 0 && tid < logits.length) {
      logits[tid] = -Infinity;
    }
  }
}

export function argmaxLogits(logits: Float32Array): number {
  let bestId = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (Number.isFinite(v) && v > bestVal) {
      bestVal = v;
      bestId = i;
    }
  }
  return bestId;
}

export function sampleFromLogits(
  logits: Float32Array,
  opts: SampleOptions,
  randomFn: () => number = Math.random
): number {
  if (logits.length === 0) return 0;

  let working = logits;
  const hasSuppress = Boolean(opts.suppressTokenIds && opts.suppressTokenIds.length > 0);
  const repPenalty = opts.repetitionPenalty ?? 1.0;
  const hasRep = repPenalty > 1.0 && Boolean(opts.recentTokenIds && opts.recentTokenIds.length > 0);

  if (hasSuppress || hasRep) {
    working = new Float32Array(logits);
    if (hasSuppress) {
      applySuppressedTokensInPlace(working, opts.suppressTokenIds);
    }
    if (hasRep && opts.recentTokenIds) {
      const seen = new Set<number>();
      const start = Math.max(0, opts.recentTokenIds.length - 128);
      for (let i = start; i < opts.recentTokenIds.length; i++) {
        const tid = opts.recentTokenIds[i];
        if (tid >= 0 && tid < working.length && !seen.has(tid)) {
          seen.add(tid);
          const val = working[tid];
          if (Number.isFinite(val)) {
            working[tid] = val >= 0 ? val / repPenalty : val * repPenalty;
          }
        }
      }
    }
  }

  if (opts.doSample === false || opts.temperature <= 0 || !Number.isFinite(opts.temperature)) {
    return argmaxLogits(working);
  }

  const invTemp = 1.0 / opts.temperature;
  const V = working.length;
  const scaled = new Float32Array(V);
  let maxL = -Infinity;
  for (let i = 0; i < V; i++) {
    const v = working[i] * invTemp;
    scaled[i] = v;
    if (Number.isFinite(v) && v > maxL) maxL = v;
  }

  if (!Number.isFinite(maxL)) {
    return argmaxLogits(logits);
  }

  const probs = new Float32Array(V);
  let sum = 0;
  for (let i = 0; i < V; i++) {
    const s = scaled[i];
    if (!Number.isFinite(s)) {
      probs[i] = 0;
      continue;
    }
    const p = Math.exp(s - maxL);
    if (Number.isFinite(p) && p > 0) {
      probs[i] = p;
      sum += p;
    }
  }

  if (!Number.isFinite(sum) || sum <= 0) {
    return argmaxLogits(logits);
  }

  const invSum = 1.0 / sum;
  const indexed: Array<{ id: number; p: number }> = [];
  for (let i = 0; i < V; i++) {
    const p = probs[i] * invSum;
    if (p > 0) indexed.push({ id: i, p });
  }

  if (indexed.length === 0) {
    return argmaxLogits(working);
  }

  indexed.sort((a, b) => b.p - a.p || a.id - b.id);

  // Top-k truncation (0 disables top-k filtering)
  if (opts.topK !== undefined && Number.isFinite(opts.topK) && opts.topK >= 1) {
    const k = Math.max(1, Math.floor(opts.topK));
    if (indexed.length > k) {
      indexed.length = k;
    }
  }

  // Re-normalize over remaining candidates before applying nucleus top-p cutoff
  let availSum = 0;
  for (let i = 0; i < indexed.length; i++) availSum += indexed[i].p;
  if (!Number.isFinite(availSum) || availSum <= 0) {
    return indexed[0].id;
  }

  const topP = Math.max(0.01, Math.min(1.0, opts.topP));
  let cum = 0;
  let cutoff = indexed.length;
  for (let i = 0; i < indexed.length; i++) {
    cum += indexed[i].p / availSum;
    if (cum >= topP) {
      cutoff = i + 1;
      break;
    }
  }

  let keptSum = 0;
  for (let i = 0; i < cutoff; i++) keptSum += indexed[i].p;
  if (!Number.isFinite(keptSum) || keptSum <= 0) {
    return indexed[0].id;
  }

  let r = randomFn() * keptSum;
  for (let i = 0; i < cutoff; i++) {
    r -= indexed[i].p;
    if (r <= 0) return indexed[i].id;
  }
  return indexed[0].id;
}

export function isLoopedTokenSequence(ids: number[]): boolean {
  if (ids.length < 96) return false;
  const tail = ids.slice(-192);
  const n = tail.length;
  const last = tail[n - 1];
  const limit = Math.min(64, Math.floor(n / 4));
  for (let p = 1; p <= limit; p++) {
    if (tail[n - 1 - p] !== last) continue;
    const run = Math.max(4 * p, 64);
    if (run <= n) {
      let same = true;
      for (let k = 0; k < run - p; k++) {
        if (tail[n - run + p + k] !== tail[n - run + k]) {
          same = false;
          break;
        }
      }
      if (same) return true;
    }
  }
  return false;
}

/**
 * Detects an exact repeating token cycle of `minRepeats` (default 8) consecutive
 * occurrences at the tail of single-turn generation so degenerate loops terminate cleanly.
 * Period 1 requires at least 24 repeated tokens to avoid stopping valid formatting runs.
 */
export function hasRepetitionDoomLoop(ids: number[], minRepeats = 8): boolean {
  const repeats = Math.max(2, Math.floor(minRepeats));
  if (ids.length < 16) return false;
  const maxWindow = 512;
  const tail = ids.length > maxWindow ? ids.slice(-maxWindow) : ids;
  const n = tail.length;
  const last = tail[n - 1];
  const limit = Math.min(64, Math.floor(n / repeats));
  for (let p = 1; p <= limit; p++) {
    if (tail[n - 1 - p] !== last) continue;
    const run = p === 1 ? Math.max(repeats, 24) : repeats * p;
    if (run <= n) {
      if (p >= 2) {
        let allEqual = true;
        for (let i = 1; i < p; i++) {
          if (tail[n - p + i] !== last) {
            allEqual = false;
            break;
          }
        }
        if (allEqual) continue;
      }
      let same = true;
      for (let k = 0; k < run - p; k++) {
        if (tail[n - run + p + k] !== tail[n - run + k]) {
          same = false;
          break;
        }
      }
      if (same) return true;
    }
  }
  return false;
}
