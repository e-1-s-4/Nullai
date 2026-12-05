/**
 * Shared logits sampling utilities for Boris-2-Think CPU/WASM and WebGPU engines.
 */

export interface SampleOptions {
  temperature: number;
  topP: number;
  repetitionPenalty?: number;
  recentTokenIds?: ArrayLike<number>;
  suppressTokenIds?: ArrayLike<number>;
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

  if (opts.temperature <= 0 || !Number.isFinite(opts.temperature)) {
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
    if (p > 1e-7) indexed.push({ id: i, p });
  }

  if (indexed.length === 0) {
    return argmaxLogits(working);
  }

  indexed.sort((a, b) => b.p - a.p || a.id - b.id);

  const topP = Math.max(0.01, Math.min(1.0, opts.topP));
  let cum = 0;
  let cutoff = indexed.length;
  for (let i = 0; i < indexed.length; i++) {
    cum += indexed[i].p;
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
