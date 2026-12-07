/**
 * Boris-2-Think F32 CPU/WASM Inference Engine.
 * Uses the bundled WebAssembly F32 GEMV kernel (wasm-gemv.ts) for matrix-vector
 * projections and supports both KV-cached decoding and uncached full-sequence
 * forward passes (for exact numerical verification).
 */

import {
  BORIS2_THINK_MANIFEST,
  type Boris2ArchitectureConfig,
  type ModelManifest,
} from '../model/manifest';
import type { SafetensorsFile } from './safetensors';
import { Boris2Tokenizer } from './tokenizer';
import { StopStringMatcher } from './stop-matcher';
import {
  applySuppressedTokensInPlace,
  createSeededRandom,
  isLoopedTokenSequence,
  sampleFromLogits,
} from './sampling';
import { createWasmGemvRuntime, type WasmGemvRuntime } from './wasm-gemv';
import type {
  EngineStatus,
  FinishReason,
  GenerateRequest,
  GenerationResult,
  InferenceEngine,
  LoadProgress,
  ScoreOptionsRequest,
  SwarmBatchCandidateResult,
  SwarmBatchProgressEvent,
  SwarmBatchRequest,
  SwarmBatchResult,
  TokenEvent,
} from './types';

interface LayerWasmWeights {
  inputNorm: Float32Array;
  postAttnNorm: Float32Array;
  canon: Float32Array; // [1536, 3]
  qkvPtr: number; // WASM linear memory pointer [1536, 512]
  oPtr: number; // WASM linear memory pointer [512, 512]
  gateUpPtr: number; // WASM linear memory pointer [3328, 512]
  downPtr: number; // WASM linear memory pointer [512, 1664]
}

interface Boris2CpuWeights {
  embedTokens: Float32Array; // [32768, 512] (kept in JS for fast row indexing + also copied to WASM for lm_head!)
  lmHeadPtr: number; // WASM pointer to [32768, 512]
  finalNorm: Float32Array; // [512]
  ngram: {
    bigramKeys: BigInt64Array;
    bigramRows: Uint32Array;
    trigramKeys: BigInt64Array;
    trigramRows: Uint32Array;
    table: Float32Array; // [234376, 64]
    proj: Float32Array; // [512, 64]
  };
  layers: LayerWasmWeights[];
}

const PREFILL_CHUNK = 256;
const LM_CHUNK = 64;

export interface Boris2CpuContext {
  wasm: WasmGemvRuntime;
  weights: Boris2CpuWeights;
  cfg: Boris2ArchitectureConfig;
  // Scratch buffers in WASM linear memory
  xPtr: number; // [3328] max input vector
  yPtr: number; // [32768] max output vector (logits)
  xMatPtr: number; // [PREFILL_CHUNK * 1664] batched GEMM input
  yMatPtr: number; // [PREFILL_CHUNK * 32768] or [PREFILL_CHUNK * 3328] batched GEMM output
  qMatPtr: number; // [maxPos * qd] WASM attention Q buffer
  kMatPtr: number; // [maxPos * kd] WASM attention K buffer
  vMatPtr: number; // [maxPos * kd] WASM attention V buffer
  attnMatPtr: number; // [maxPos * qd] WASM attention output buffer
  scoresPtr: number; // [maxPos] WASM attention scores buffer
  ropeCos: Float32Array; // [maxPos * (headDim/2)]
  ropeSin: Float32Array; // [maxPos * (headDim/2)]
  // Reusable JS scratch for single-step forward to avoid per-step GC
  scratch: {
    h: Float32Array;
    normBuf: Float32Array;
    qkvRaw: Float32Array;
    qkvConv: Float32Array;
    qVec: Float32Array;
    kVec: Float32Array;
    vVec: Float32Array;
    attnOut: Float32Array;
    mlpAct: Float32Array;
    scores: Float32Array;
    ngramBuf: Float32Array;
  };
}

function binarySearchKey(keys: BigInt64Array, rows: Uint32Array, q: bigint, oov: number): number {
  if (keys.length === 0) return oov;
  let lo = 0;
  let hi = keys.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (keys[mid] < q) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return keys[lo] === q ? rows[lo] : oov;
}

function rmsnormInto(
  x: Float32Array,
  xOffset: number,
  w: Float32Array,
  out: Float32Array,
  outOffset: number,
  dim: number,
  eps: number
): void {
  let ss = 0;
  for (let i = 0; i < dim; i++) {
    const v = x[xOffset + i];
    ss += v * v;
  }
  const scale = 1.0 / Math.sqrt(ss / dim + eps);
  for (let i = 0; i < dim; i++) {
    out[outOffset + i] = x[xOffset + i] * scale * w[i];
  }
}

export async function loadBoris2CpuContext(
  sf: SafetensorsFile,
  cfg: Boris2ArchitectureConfig = BORIS2_THINK_MANIFEST.architecture as Boris2ArchitectureConfig,
  onProgress?: (loaded: number, total: number, label: string) => void,
  signal?: AbortSignal
): Promise<Boris2CpuContext> {
  if (signal?.aborted) throw new Error('Model loading aborted');
  // ~640 MB initial WASM memory for F32 weights + batched scratch
  const wasm = await createWasmGemvRuntime(640 * 1024 * 1024);

  const allocAndCopy = (arr: Float32Array): number => {
    const ptr = wasm.allocBytes(arr.byteLength, 16);
    wasm.f32View().set(arr, ptr >>> 2);
    return ptr;
  };

  const totalSteps = cfg.numHiddenLayers + 3;
  let step = 0;
  const report = (label: string) => {
    step++;
    onProgress?.(step, totalSteps, label);
  };

  if (signal?.aborted) throw new Error('Model loading aborted');
  const embedTokens = await sf.readFloat32('model.embed_tokens.weight');
  const lmHeadPtr = allocAndCopy(embedTokens);
  const finalNorm = await sf.readFloat32('model.norm.weight');
  report('embeddings');

  if (signal?.aborted) throw new Error('Model loading aborted');
  const bigramKeys = await sf.readInt64AsBigInt('model.ngram.bigram_keys');
  const bigramRows = await sf.readInt64AsUint32('model.ngram.bigram_rows');
  const trigramKeys = await sf.readInt64AsBigInt('model.ngram.trigram_keys');
  const trigramRows = await sf.readInt64AsUint32('model.ngram.trigram_rows');
  const table = await sf.readFloat32('model.ngram.table');
  const proj = await sf.readFloat32('model.ngram.proj');
  report('ngram');

  const layers: LayerWasmWeights[] = [];
  for (let i = 0; i < cfg.numHiddenLayers; i++) {
    if (signal?.aborted) throw new Error('Model loading aborted');
    const p = `model.layers.${i}`;
    const inputNorm = await sf.readFloat32(`${p}.input_layernorm.weight`);
    const postAttnNorm = await sf.readFloat32(`${p}.post_attention_layernorm.weight`);
    const canon = await sf.readFloat32(`${p}.self_attn.canon`);
    const qkvW = await sf.readFloat32(`${p}.self_attn.qkv_proj.weight`);
    const oW = await sf.readFloat32(`${p}.self_attn.o_proj.weight`);
    const gateUpW = await sf.readFloat32(`${p}.mlp.gate_up_proj.weight`);
    const downW = await sf.readFloat32(`${p}.mlp.down_proj.weight`);

    layers.push({
      inputNorm,
      postAttnNorm,
      canon,
      qkvPtr: allocAndCopy(qkvW),
      oPtr: allocAndCopy(oW),
      gateUpPtr: allocAndCopy(gateUpW),
      downPtr: allocAndCopy(downW),
    });
    report(`layer ${i + 1}/${cfg.numHiddenLayers}`);
  }

  const qd = cfg.numAttentionHeads * cfg.headDim;
  const kd = cfg.numKeyValueHeads * cfg.headDim;
  const qkvDim = qd + 2 * kd;

  // Scratch buffers
  const xPtr = wasm.allocBytes(Math.max(cfg.intermediateSize * 2, cfg.hiddenSize) * 4, 16);
  const yPtr = wasm.allocBytes(cfg.vocabSize * 4, 16);
  const xMatPtr = wasm.allocBytes(PREFILL_CHUNK * Math.max(cfg.intermediateSize, cfg.hiddenSize) * 4, 16);
  const yMatBytes = Math.max(PREFILL_CHUNK * cfg.intermediateSize * 2, LM_CHUNK * cfg.vocabSize) * 4;
  const yMatPtr = wasm.allocBytes(yMatBytes, 16);
  const qMatPtr = wasm.allocBytes(cfg.maxPositionEmbeddings * qd * 4, 16);
  const kMatPtr = wasm.allocBytes(cfg.maxPositionEmbeddings * kd * 4, 16);
  const vMatPtr = wasm.allocBytes(cfg.maxPositionEmbeddings * kd * 4, 16);
  const attnMatPtr = wasm.allocBytes(cfg.maxPositionEmbeddings * qd * 4, 16);
  const scoresPtr = wasm.allocBytes(cfg.maxPositionEmbeddings * 4, 16);

  // Precompute RoPE cos/sin table for positions [0..maxPos-1]
  const halfHd = cfg.headDim >>> 1;
  const ropeCos = new Float32Array(cfg.maxPositionEmbeddings * halfHd);
  const ropeSin = new Float32Array(cfg.maxPositionEmbeddings * halfHd);
  const invFreq = new Float32Array(halfHd);
  for (let j = 0; j < halfHd; j++) {
    invFreq[j] = 1.0 / Math.pow(cfg.ropeTheta, (2 * j) / cfg.headDim);
  }
  for (let pos = 0; pos < cfg.maxPositionEmbeddings; pos++) {
    const base = pos * halfHd;
    for (let j = 0; j < halfHd; j++) {
      const angle = pos * invFreq[j];
      ropeCos[base + j] = Math.fround(Math.cos(angle));
      ropeSin[base + j] = Math.fround(Math.sin(angle));
    }
  }

  report('ready');

  return {
    wasm,
    weights: {
      embedTokens,
      lmHeadPtr,
      finalNorm,
      ngram: { bigramKeys, bigramRows, trigramKeys, trigramRows, table, proj },
      layers,
    },
    cfg,
    xPtr,
    yPtr,
    xMatPtr,
    yMatPtr,
    qMatPtr,
    kMatPtr,
    vMatPtr,
    attnMatPtr,
    scoresPtr,
    ropeCos,
    ropeSin,
    scratch: {
      h: new Float32Array(cfg.hiddenSize),
      normBuf: new Float32Array(cfg.hiddenSize),
      qkvRaw: new Float32Array(qkvDim),
      qkvConv: new Float32Array(qkvDim),
      qVec: new Float32Array(qd),
      kVec: new Float32Array(kd),
      vVec: new Float32Array(kd),
      attnOut: new Float32Array(qd),
      mlpAct: new Float32Array(cfg.intermediateSize),
      scores: new Float32Array(cfg.maxPositionEmbeddings),
      ngramBuf: new Float32Array(cfg.hiddenSize),
    },
  };
}

export interface CpuKvCache {
  maxLen: number;
  length: number;
  docStart: number;
  // Per layer: K [maxLen * kvDim], V [maxLen * kvDim], rawQkvPrev [2 * qkvDim]
  k: Float32Array[];
  v: Float32Array[];
  rawPrev: Float32Array[];
}

export function createCpuKvCache(cfg: Boris2ArchitectureConfig, maxLen = cfg.maxPositionEmbeddings): CpuKvCache {
  const kvDim = cfg.numKeyValueHeads * cfg.headDim;
  const qkvDim = (cfg.numAttentionHeads + 2 * cfg.numKeyValueHeads) * cfg.headDim;
  const k: Float32Array[] = [];
  const v: Float32Array[] = [];
  const rawPrev: Float32Array[] = [];
  for (let i = 0; i < cfg.numHiddenLayers; i++) {
    k.push(new Float32Array(maxLen * kvDim));
    v.push(new Float32Array(maxLen * kvDim));
    rawPrev.push(new Float32Array(2 * qkvDim));
  }
  return { maxLen, length: 0, docStart: 0, k, v, rawPrev };
}

export function cloneCpuKvCache(
  src: CpuKvCache,
  cfg: Boris2ArchitectureConfig,
  maxLen = src.maxLen
): CpuKvCache {
  const kvDim = cfg.numKeyValueHeads * cfg.headDim;
  const copyFloats = Math.min(src.length, maxLen) * kvDim;
  const k: Float32Array[] = [];
  const v: Float32Array[] = [];
  const rawPrev: Float32Array[] = [];
  for (let i = 0; i < cfg.numHiddenLayers; i++) {
    const dk = new Float32Array(maxLen * kvDim);
    const dv = new Float32Array(maxLen * kvDim);
    if (copyFloats > 0) {
      dk.set(src.k[i].subarray(0, copyFloats));
      dv.set(src.v[i].subarray(0, copyFloats));
    }
    k.push(dk);
    v.push(dv);
    rawPrev.push(new Float32Array(src.rawPrev[i]));
  }
  return {
    maxLen,
    length: src.length,
    docStart: src.docStart,
    k,
    v,
    rawPrev,
  };
}

function wasmGemv(
  ctx: Boris2CpuContext,
  wPtr: number,
  input: Float32Array,
  inOffset: number,
  inDim: number,
  outDim: number
): Float32Array {
  const f32 = ctx.wasm.f32View();
  const xBase = ctx.xPtr >>> 2;
  f32.set(input.subarray(inOffset, inOffset + inDim), xBase);
  ctx.wasm.gemv(wPtr, ctx.xPtr, ctx.yPtr, outDim, inDim);
  const yBase = ctx.yPtr >>> 2;
  return f32.subarray(yBase, yBase + outDim);
}

function wasmGemmChunk(
  ctx: Boris2CpuContext,
  wPtr: number,
  input: Float32Array,
  inDim: number,
  outDim: number,
  nTokens: number
): Float32Array {
  const f32 = ctx.wasm.f32View();
  const xBase = ctx.xMatPtr >>> 2;
  f32.set(input.subarray(0, nTokens * inDim), xBase);
  ctx.wasm.gemm(wPtr, ctx.xMatPtr, ctx.yMatPtr, outDim, inDim, nTokens);
  const yBase = ctx.yMatPtr >>> 2;
  return f32.subarray(yBase, yBase + nTokens * outDim);
}

function applyCanonAndRope(
  qkvRaw: Float32Array,
  qkvRawOff: number,
  prev1: Float32Array | null,
  prev1Off: number,
  prev2: Float32Array | null,
  prev2Off: number,
  canon: Float32Array,
  cosTable: Float32Array,
  sinTable: Float32Array,
  pos: number,
  cfg: Boris2ArchitectureConfig,
  qkvConv: Float32Array,
  qOut: Float32Array,
  qOutOff: number,
  kOut: Float32Array,
  kOutOff: number,
  vOut: Float32Array,
  vOutOff: number
): void {
  const qd = cfg.numAttentionHeads * cfg.headDim;
  const kd = cfg.numKeyValueHeads * cfg.headDim;
  const qkvDim = qd + 2 * kd;

  for (let c = 0; c < qkvDim; c++) {
    const w0 = canon[c * 3];
    const w1 = canon[c * 3 + 1];
    const w2 = canon[c * 3 + 2];
    const r0 = qkvRaw[qkvRawOff + c];
    let val = r0 + r0 * w0;
    if (prev1) val += prev1[prev1Off + c] * w1;
    if (prev2) val += prev2[prev2Off + c] * w2;
    qkvConv[c] = val;
  }

  const halfHd = cfg.headDim >>> 1;
  const ropeBase = pos * halfHd;

  // Apply RoPE to Q
  for (let h = 0; h < cfg.numAttentionHeads; h++) {
    const hOff = h * cfg.headDim;
    for (let j = 0; j < halfHd; j++) {
      const a = qkvConv[hOff + j];
      const b = qkvConv[hOff + j + halfHd];
      const c = cosTable[ropeBase + j];
      const s = sinTable[ropeBase + j];
      qOut[qOutOff + hOff + j] = a * c - b * s;
      qOut[qOutOff + hOff + j + halfHd] = a * s + b * c;
    }
  }

  // Apply RoPE to K
  for (let h = 0; h < cfg.numKeyValueHeads; h++) {
    const hOff = h * cfg.headDim;
    const srcOff = qd + hOff;
    for (let j = 0; j < halfHd; j++) {
      const a = qkvConv[srcOff + j];
      const b = qkvConv[srcOff + j + halfHd];
      const c = cosTable[ropeBase + j];
      const s = sinTable[ropeBase + j];
      kOut[kOutOff + hOff + j] = a * c - b * s;
      kOut[kOutOff + hOff + j + halfHd] = a * s + b * c;
    }
  }

  // Copy V
  vOut.set(qkvConv.subarray(qd + kd, qkvDim), vOutOff);
}

function computeNgramResidual(
  ctx: Boris2CpuContext,
  i0: number,
  i1: number,
  i2: number,
  ok1: boolean,
  ok2: boolean,
  out: Float32Array
): void {
  const { cfg, weights } = ctx;
  const V = BigInt(cfg.vocabSize);
  const biRow = ok1
    ? binarySearchKey(
        weights.ngram.bigramKeys,
        weights.ngram.bigramRows,
        BigInt(i1) * V + BigInt(i0),
        cfg.ngramOovRow
      )
    : cfg.ngramOovRow;
  const triRow = ok2
    ? binarySearchKey(
        weights.ngram.trigramKeys,
        weights.ngram.trigramRows,
        (BigInt(i2) * V + BigInt(i1)) * V + BigInt(i0),
        cfg.ngramOovRow
      )
    : cfg.ngramOovRow;
  const row = triRow !== cfg.ngramOovRow ? triRow : biRow;

  const rank = cfg.ngramRank;
  const tableOff = row * rank;
  const table = weights.ngram.table;
  const proj = weights.ngram.proj;

  for (let d = 0; d < cfg.hiddenSize; d++) {
    let sum = 0;
    const pOff = d * rank;
    for (let k = 0; k < rank; k++) {
      sum += proj[pOff + k] * table[tableOff + k];
    }
    out[d] = sum;
  }
}

/**
 * Single-step cached forward pass at sequence position `t` given history `ids[0..t]`.
 * Returns a fresh Float32Array of logits [vocabSize] if `computeLogits` is true (or empty Float32Array).
 */
export function forwardStepCached(
  ctx: Boris2CpuContext,
  cache: CpuKvCache,
  ids: ArrayLike<number>,
  t: number,
  computeLogits: boolean
): Float32Array {
  const { cfg, weights, scratch } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const qkvDim = qd + 2 * kd;
  const inter = cfg.intermediateSize;
  const scale = 1.0 / Math.sqrt(hd);

  const tokenId = ids[t];
  if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= cfg.vocabSize) {
    throw new Error(`Token ID out of range (${tokenId}) for vocabSize ${cfg.vocabSize}`);
  }
  const isBoundary =
    t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId);
  if (isBoundary) {
    cache.docStart = t;
  }
  const pos = t - cache.docStart;
  const m1 = pos >= 1;
  const m2 = pos >= 2;

  const { h, normBuf, qkvRaw, qkvConv, qVec, kVec, vVec, attnOut, mlpAct, scores, ngramBuf } = scratch;
  h.set(weights.embedTokens.subarray(tokenId * H, (tokenId + 1) * H));

  for (let li = 0; li < cfg.numHiddenLayers; li++) {
    if (li === cfg.ngramInsertAfter) {
      computeNgramResidual(
        ctx,
        tokenId,
        t >= 1 ? ids[t - 1] : 0,
        t >= 2 ? ids[t - 2] : 0,
        m1,
        m2,
        ngramBuf
      );
      for (let d = 0; d < H; d++) h[d] += ngramBuf[d];
    }

    const layer = weights.layers[li];

    // 1. Attention
    rmsnormInto(h, 0, layer.inputNorm, normBuf, 0, H, cfg.rmsNormEps);
    const qkvRawView = wasmGemv(ctx, layer.qkvPtr, normBuf, 0, H, qkvDim);
    qkvRaw.set(qkvRawView);

    const rawPrev = cache.rawPrev[li];
    const prev1 = m1 ? rawPrev : null;
    const prev2 = m2 ? rawPrev : null;

    applyCanonAndRope(
      qkvRaw,
      0,
      prev1,
      0,
      prev2,
      qkvDim,
      layer.canon,
      ctx.ropeCos,
      ctx.ropeSin,
      pos,
      cfg,
      qkvConv,
      qVec,
      0,
      kVec,
      0,
      vVec,
      0
    );

    // Shift rawPrev: slot1 <- slot0, slot0 <- qkvRaw
    rawPrev.copyWithin(qkvDim, 0, qkvDim);
    rawPrev.set(qkvRaw, 0);

    // Write K, V into cache at index t
    const kCache = cache.k[li];
    const vCache = cache.v[li];
    kCache.set(kVec, t * kd);
    vCache.set(vVec, t * kd);

    // Attend over [docStart .. t]
    const winLen = t - cache.docStart + 1;
    const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;

    for (let head = 0; head < cfg.numAttentionHeads; head++) {
      const qOff = head * hd;
      const kvHead = Math.floor(head / kvRatio);
      const kvOff = kvHead * hd;

      let maxScore = -Infinity;
      for (let s = 0; s < winLen; s++) {
        const kBase = (cache.docStart + s) * kd + kvOff;
        let dot = 0;
        for (let j = 0; j < hd; j++) {
          dot += qVec[qOff + j] * kCache[kBase + j];
        }
        const sc = dot * scale;
        scores[s] = sc;
        if (sc > maxScore) maxScore = sc;
      }

      let sumExp = 0;
      for (let s = 0; s < winLen; s++) {
        const e = Math.exp(scores[s] - maxScore);
        scores[s] = e;
        sumExp += e;
      }
      const invSum = 1.0 / sumExp;

      for (let j = 0; j < hd; j++) attnOut[qOff + j] = 0;
      for (let s = 0; s < winLen; s++) {
        const w = scores[s] * invSum;
        const vBase = (cache.docStart + s) * kd + kvOff;
        for (let j = 0; j < hd; j++) {
          attnOut[qOff + j] += w * vCache[vBase + j];
        }
      }
    }

    const oProj = wasmGemv(ctx, layer.oPtr, attnOut, 0, qd, H);
    for (let d = 0; d < H; d++) h[d] += oProj[d];

    // 2. MLP (SwiGLU)
    rmsnormInto(h, 0, layer.postAttnNorm, normBuf, 0, H, cfg.rmsNormEps);
    const gateUp = wasmGemv(ctx, layer.gateUpPtr, normBuf, 0, H, 2 * inter);
    for (let j = 0; j < inter; j++) {
      const g = gateUp[j];
      const u = gateUp[inter + j];
      const silu = g / (1.0 + Math.exp(-g));
      mlpAct[j] = silu * u;
    }
    const down = wasmGemv(ctx, layer.downPtr, mlpAct, 0, inter, H);
    for (let d = 0; d < H; d++) h[d] += down[d];
  }

  cache.length = t + 1;

  if (!computeLogits) {
    return new Float32Array(0);
  }

  rmsnormInto(h, 0, weights.finalNorm, normBuf, 0, H, cfg.rmsNormEps);
  const logitsView = wasmGemv(ctx, weights.lmHeadPtr, normBuf, 0, H, cfg.vocabSize);
  const logits = new Float32Array(cfg.vocabSize);
  logits.set(logitsView);
  return logits;
}

/**
 * Batched prefill forward pass over `ids[0..nTokens-1]` using L2-tiled WASM SIMD GEMM.
 * Processes chunks of PREFILL_CHUNK tokens cleanly while maintaining exact per-token
 * document boundary tracking (`docStart`) and KV cache history.
 */
export function forwardPrefillBatch(
  ctx: Boris2CpuContext,
  cache: CpuKvCache,
  ids: ArrayLike<number>,
  nTokens: number,
  computeAllLogits: boolean
): { lastLogits: Float32Array; allLogits?: Float32Array[] } {
  const { cfg, weights, scratch } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const qkvDim = qd + 2 * kd;
  const inter = cfg.intermediateSize;
  const scale = 1.0 / Math.sqrt(hd);
  const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;

  // Track docStart and pos for every token [0..nTokens-1]
  const docStarts = new Int32Array(nTokens);
  const positions = new Int32Array(nTokens);
  let curDocStart = 0;
  for (let t = 0; t < nTokens; t++) {
    if (t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId)) {
      curDocStart = t;
    }
    docStarts[t] = curDocStart;
    positions[t] = t - curDocStart;
  }
  cache.docStart = curDocStart;

  const hAll = new Float32Array(nTokens * H);
  for (let t = 0; t < nTokens; t++) {
    const tid = ids[t];
    if (!Number.isInteger(tid) || tid < 0 || tid >= cfg.vocabSize) {
      throw new Error(`Token ID out of range (${tid}) for vocabSize ${cfg.vocabSize}`);
    }
    hAll.set(weights.embedTokens.subarray(tid * H, (tid + 1) * H), t * H);
  }

  const normAll = new Float32Array(nTokens * H);
  const qkvAll = new Float32Array(nTokens * qkvDim);
  const qAll = new Float32Array(nTokens * qd);
  const attnAll = new Float32Array(nTokens * qd);
  const mlpAll = new Float32Array(nTokens * inter);
  const qkvConv = scratch.qkvConv;
  const ngramBuf = scratch.ngramBuf;

  const runChunkGemm = (
    wPtr: number,
    src: Float32Array,
    dst: Float32Array,
    inDim: number,
    outDim: number
  ) => {
    for (let offset = 0; offset < nTokens; offset += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, nTokens - offset);
      const outView = wasmGemmChunk(
        ctx,
        wPtr,
        src.subarray(offset * inDim, (offset + cnt) * inDim),
        inDim,
        outDim,
        cnt
      );
      dst.set(outView, offset * outDim);
    }
  };

  for (let li = 0; li < cfg.numHiddenLayers; li++) {
    if (li === cfg.ngramInsertAfter) {
      for (let t = 0; t < nTokens; t++) {
        const pos = positions[t];
        computeNgramResidual(
          ctx,
          ids[t],
          t >= 1 ? ids[t - 1] : 0,
          t >= 2 ? ids[t - 2] : 0,
          pos >= 1,
          pos >= 2,
          ngramBuf
        );
        const hBase = t * H;
        for (let d = 0; d < H; d++) hAll[hBase + d] += ngramBuf[d];
      }
    }

    const layer = weights.layers[li];

    // 1. Input RMSNorm + batched QKV GEMM
    for (let t = 0; t < nTokens; t++) {
      rmsnormInto(hAll, t * H, layer.inputNorm, normAll, t * H, H, cfg.rmsNormEps);
    }
    runChunkGemm(layer.qkvPtr, normAll, qkvAll, H, qkvDim);

    // 2. Canon + RoPE sequentially into Q, K_cache, V_cache; keep last 2 rawQkv in rawPrev
    const kCache = cache.k[li];
    const vCache = cache.v[li];
    for (let t = 0; t < nTokens; t++) {
      const pos = positions[t];
      applyCanonAndRope(
        qkvAll,
        t * qkvDim,
        pos >= 1 ? qkvAll : null,
        (t - 1) * qkvDim,
        pos >= 2 ? qkvAll : null,
        (t - 2) * qkvDim,
        layer.canon,
        ctx.ropeCos,
        ctx.ropeSin,
        pos,
        cfg,
        qkvConv,
        qAll,
        t * qd,
        kCache,
        t * kd,
        vCache,
        t * kd
      );
    }
    if (nTokens >= 1) {
      cache.rawPrev[li].set(qkvAll.subarray((nTokens - 1) * qkvDim, nTokens * qkvDim), 0);
      if (nTokens >= 2) {
        cache.rawPrev[li].set(qkvAll.subarray((nTokens - 2) * qkvDim, (nTokens - 1) * qkvDim), qkvDim);
      }
    }

    // 3. Causal GQA Attention over [docStarts[t] .. t] via WASM SIMD kernels
    const f32 = ctx.wasm.f32View();
    const qBaseWasm = ctx.qMatPtr >>> 2;
    const kBaseWasm = ctx.kMatPtr >>> 2;
    const vBaseWasm = ctx.vMatPtr >>> 2;
    const aBaseWasm = ctx.attnMatPtr >>> 2;
    const sBaseWasm = ctx.scoresPtr >>> 2;

    f32.set(qAll, qBaseWasm);
    f32.set(kCache.subarray(0, nTokens * kd), kBaseWasm);
    f32.set(vCache.subarray(0, nTokens * kd), vBaseWasm);

    const kStrideBytes = kd * 4;
    const scoresView = f32.subarray(sBaseWasm, sBaseWasm + nTokens);

    for (let t = 0; t < nTokens; t++) {
      const ds = docStarts[t];
      const winLen = t - ds + 1;
      const qTokByteOff = ctx.qMatPtr + t * qd * 4;
      const aTokByteOff = ctx.attnMatPtr + t * qd * 4;
      const dsByteOff = ds * kStrideBytes;

      for (let head = 0; head < cfg.numAttentionHeads; head++) {
        const hByteOff = head * hd * 4;
        const kvHead = Math.floor(head / kvRatio);
        const kvByteOff = dsByteOff + kvHead * hd * 4;

        const maxScore = ctx.wasm.attnQk(
          qTokByteOff + hByteOff,
          ctx.kMatPtr + kvByteOff,
          kStrideBytes,
          ctx.scoresPtr,
          winLen,
          hd,
          scale
        );

        let sumExp = 0;
        for (let s = 0; s < winLen; s++) {
          const e = Math.exp(scoresView[s] - maxScore);
          scoresView[s] = e;
          sumExp += e;
        }
        const invSum = 1.0 / sumExp;
        for (let s = 0; s < winLen; s++) {
          scoresView[s] *= invSum;
        }

        ctx.wasm.attnVAcc(
          ctx.scoresPtr,
          ctx.vMatPtr + kvByteOff,
          kStrideBytes,
          aTokByteOff + hByteOff,
          winLen,
          hd
        );
      }
    }
    attnAll.set(f32.subarray(aBaseWasm, aBaseWasm + nTokens * qd));

    // 4. Batched O-proj GEMM + residual add (reuse normAll as oProj destination)
    runChunkGemm(layer.oPtr, attnAll, normAll, qd, H);
    for (let i = 0; i < nTokens * H; i++) hAll[i] += normAll[i];

    // 5. Post-attn RMSNorm + batched GateUp GEMM + SwiGLU + batched Down GEMM + residual add
    for (let t = 0; t < nTokens; t++) {
      rmsnormInto(hAll, t * H, layer.postAttnNorm, normAll, t * H, H, cfg.rmsNormEps);
    }

    const twoInter = 2 * inter;
    for (let offset = 0; offset < nTokens; offset += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, nTokens - offset);
      const guView = wasmGemmChunk(
        ctx,
        layer.gateUpPtr,
        normAll.subarray(offset * H, (offset + cnt) * H),
        H,
        twoInter,
        cnt
      );
      for (let t = 0; t < cnt; t++) {
        const guBase = t * twoInter;
        const mBase = (offset + t) * inter;
        for (let j = 0; j < inter; j++) {
          const g = guView[guBase + j];
          const u = guView[guBase + inter + j];
          mlpAll[mBase + j] = (g / (1.0 + Math.exp(-g))) * u;
        }
      }
    }

    runChunkGemm(layer.downPtr, mlpAll, normAll, inter, H);
    for (let i = 0; i < nTokens * H; i++) hAll[i] += normAll[i];
  }

  cache.length = nTokens;

  if (!computeAllLogits) {
    rmsnormInto(hAll, (nTokens - 1) * H, weights.finalNorm, scratch.normBuf, 0, H, cfg.rmsNormEps);
    const logitsView = wasmGemv(ctx, weights.lmHeadPtr, scratch.normBuf, 0, H, cfg.vocabSize);
    const lastLogits = new Float32Array(cfg.vocabSize);
    lastLogits.set(logitsView);
    return { lastLogits };
  }

  // Compute logits at every position via chunked GEMM
  for (let t = 0; t < nTokens; t++) {
    rmsnormInto(hAll, t * H, weights.finalNorm, normAll, t * H, H, cfg.rmsNormEps);
  }
  const allLogits: Float32Array[] = new Array(nTokens);
  for (let offset = 0; offset < nTokens; offset += LM_CHUNK) {
    const cnt = Math.min(LM_CHUNK, nTokens - offset);
    const lv = wasmGemmChunk(
      ctx,
      weights.lmHeadPtr,
      normAll.subarray(offset * H, (offset + cnt) * H),
      H,
      cfg.vocabSize,
      cnt
    );
    for (let t = 0; t < cnt; t++) {
      const row = new Float32Array(cfg.vocabSize);
      row.set(lv.subarray(t * cfg.vocabSize, (t + 1) * cfg.vocabSize));
      allLogits[offset + t] = row;
    }
  }
  return { lastLogits: allLogits[nTokens - 1], allLogits };
}

/**
 * Uncached full-sequence forward pass returning last-token logits [vocabSize].
 * Used for Gate G2 cached-vs-uncached numerical equivalence verification.
 */
export function forwardUncachedLastLogits(
  ctx: Boris2CpuContext,
  ids: ArrayLike<number>
): Float32Array {
  const cache = createCpuKvCache(ctx.cfg, ids.length);
  return forwardPrefillBatch(ctx, cache, ids, ids.length, false).lastLogits;
}

/**
 * Teacher-forced pass over `ids`, collecting logits at every position [0..T-1].
 */
export function forwardTeacherForcedAll(
  ctx: Boris2CpuContext,
  ids: ArrayLike<number>
): Float32Array[] {
  const cache = createCpuKvCache(ctx.cfg, ids.length);
  return forwardPrefillBatch(ctx, cache, ids, ids.length, true).allLogits!;
}

/**
 * Cooperative async batched prefill used by Boris2CpuEngine.generate so long
 * prompts (e.g. >1000 tokens) can be aborted mid-prefill without changing any math.
 */
async function forwardPrefillBatchAsync(
  ctx: Boris2CpuContext,
  cache: CpuKvCache,
  ids: ArrayLike<number>,
  nTokens: number,
  shouldAbort: () => boolean
): Promise<{ lastLogits: Float32Array; aborted: boolean }> {
  const { cfg, weights, scratch } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const qkvDim = qd + 2 * kd;
  const inter = cfg.intermediateSize;
  const scale = 1.0 / Math.sqrt(hd);
  const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;

  const docStarts = new Int32Array(nTokens);
  const positions = new Int32Array(nTokens);
  let curDocStart = 0;
  for (let t = 0; t < nTokens; t++) {
    if (t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId)) {
      curDocStart = t;
    }
    docStarts[t] = curDocStart;
    positions[t] = t - curDocStart;
  }
  cache.docStart = curDocStart;

  const hAll = new Float32Array(nTokens * H);
  for (let t = 0; t < nTokens; t++) {
    const tid = ids[t];
    if (!Number.isInteger(tid) || tid < 0 || tid >= cfg.vocabSize) {
      throw new Error(`Token ID out of range (${tid}) for vocabSize ${cfg.vocabSize}`);
    }
    hAll.set(weights.embedTokens.subarray(tid * H, (tid + 1) * H), t * H);
  }

  const normAll = new Float32Array(nTokens * H);
  const qkvAll = new Float32Array(nTokens * qkvDim);
  const qAll = new Float32Array(nTokens * qd);
  const attnAll = new Float32Array(nTokens * qd);
  const mlpAll = new Float32Array(nTokens * inter);
  const qkvConv = scratch.qkvConv;
  const ngramBuf = scratch.ngramBuf;

  const runChunkGemm = (
    wPtr: number,
    src: Float32Array,
    dst: Float32Array,
    inDim: number,
    outDim: number
  ) => {
    for (let offset = 0; offset < nTokens; offset += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, nTokens - offset);
      const outView = wasmGemmChunk(
        ctx,
        wPtr,
        src.subarray(offset * inDim, (offset + cnt) * inDim),
        inDim,
        outDim,
        cnt
      );
      dst.set(outView, offset * outDim);
    }
  };

  for (let li = 0; li < cfg.numHiddenLayers; li++) {
    if (shouldAbort()) {
      return { lastLogits: new Float32Array(0), aborted: true };
    }
    if (li === cfg.ngramInsertAfter) {
      for (let t = 0; t < nTokens; t++) {
        const pos = positions[t];
        computeNgramResidual(
          ctx,
          ids[t],
          t >= 1 ? ids[t - 1] : 0,
          t >= 2 ? ids[t - 2] : 0,
          pos >= 1,
          pos >= 2,
          ngramBuf
        );
        const hBase = t * H;
        for (let d = 0; d < H; d++) hAll[hBase + d] += ngramBuf[d];
      }
    }

    const layer = weights.layers[li];

    for (let t = 0; t < nTokens; t++) {
      rmsnormInto(hAll, t * H, layer.inputNorm, normAll, t * H, H, cfg.rmsNormEps);
    }
    runChunkGemm(layer.qkvPtr, normAll, qkvAll, H, qkvDim);

    const kCache = cache.k[li];
    const vCache = cache.v[li];
    for (let t = 0; t < nTokens; t++) {
      const pos = positions[t];
      applyCanonAndRope(
        qkvAll,
        t * qkvDim,
        pos >= 1 ? qkvAll : null,
        (t - 1) * qkvDim,
        pos >= 2 ? qkvAll : null,
        (t - 2) * qkvDim,
        layer.canon,
        ctx.ropeCos,
        ctx.ropeSin,
        pos,
        cfg,
        qkvConv,
        qAll,
        t * qd,
        kCache,
        t * kd,
        vCache,
        t * kd
      );
    }
    if (nTokens >= 1) {
      cache.rawPrev[li].set(qkvAll.subarray((nTokens - 1) * qkvDim, nTokens * qkvDim), 0);
      if (nTokens >= 2) {
        cache.rawPrev[li].set(qkvAll.subarray((nTokens - 2) * qkvDim, (nTokens - 1) * qkvDim), qkvDim);
      }
    }

    const f32 = ctx.wasm.f32View();
    const qBaseWasm = ctx.qMatPtr >>> 2;
    const kBaseWasm = ctx.kMatPtr >>> 2;
    const vBaseWasm = ctx.vMatPtr >>> 2;
    const aBaseWasm = ctx.attnMatPtr >>> 2;
    const sBaseWasm = ctx.scoresPtr >>> 2;

    f32.set(qAll, qBaseWasm);
    f32.set(kCache.subarray(0, nTokens * kd), kBaseWasm);
    f32.set(vCache.subarray(0, nTokens * kd), vBaseWasm);

    const kStrideBytes = kd * 4;
    const scoresView = f32.subarray(sBaseWasm, sBaseWasm + nTokens);

    for (let t = 0; t < nTokens; t++) {
      const ds = docStarts[t];
      const winLen = t - ds + 1;
      const qTokByteOff = ctx.qMatPtr + t * qd * 4;
      const aTokByteOff = ctx.attnMatPtr + t * qd * 4;
      const dsByteOff = ds * kStrideBytes;

      for (let head = 0; head < cfg.numAttentionHeads; head++) {
        const hByteOff = head * hd * 4;
        const kvHead = Math.floor(head / kvRatio);
        const kvByteOff = dsByteOff + kvHead * hd * 4;

        const maxScore = ctx.wasm.attnQk(
          qTokByteOff + hByteOff,
          ctx.kMatPtr + kvByteOff,
          kStrideBytes,
          ctx.scoresPtr,
          winLen,
          hd,
          scale
        );

        let sumExp = 0;
        for (let s = 0; s < winLen; s++) {
          const e = Math.exp(scoresView[s] - maxScore);
          scoresView[s] = e;
          sumExp += e;
        }
        const invSum = 1.0 / sumExp;
        for (let s = 0; s < winLen; s++) {
          scoresView[s] *= invSum;
        }

        ctx.wasm.attnVAcc(
          ctx.scoresPtr,
          ctx.vMatPtr + kvByteOff,
          kStrideBytes,
          aTokByteOff + hByteOff,
          winLen,
          hd
        );
      }
    }
    attnAll.set(f32.subarray(aBaseWasm, aBaseWasm + nTokens * qd));

    runChunkGemm(layer.oPtr, attnAll, normAll, qd, H);
    for (let i = 0; i < nTokens * H; i++) hAll[i] += normAll[i];

    for (let t = 0; t < nTokens; t++) {
      rmsnormInto(hAll, t * H, layer.postAttnNorm, normAll, t * H, H, cfg.rmsNormEps);
    }

    const twoInter = 2 * inter;
    for (let offset = 0; offset < nTokens; offset += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, nTokens - offset);
      const guView = wasmGemmChunk(
        ctx,
        layer.gateUpPtr,
        normAll.subarray(offset * H, (offset + cnt) * H),
        H,
        twoInter,
        cnt
      );
      for (let t = 0; t < cnt; t++) {
        const guBase = t * twoInter;
        const mBase = (offset + t) * inter;
        for (let j = 0; j < inter; j++) {
          const g = guView[guBase + j];
          const u = guView[guBase + inter + j];
          mlpAll[mBase + j] = (g / (1.0 + Math.exp(-g))) * u;
        }
      }
    }

    runChunkGemm(layer.downPtr, mlpAll, normAll, inter, H);
    for (let i = 0; i < nTokens * H; i++) hAll[i] += normAll[i];

    // Yield periodically on multi-token prefills so worker abort messages can be delivered promptly
    if (nTokens >= 64 && (li & 7) === 7) {
      await new Promise((r) => setTimeout(r, 0));
      if (shouldAbort()) {
        return { lastLogits: new Float32Array(0), aborted: true };
      }
    }
  }

  cache.length = nTokens;
  rmsnormInto(hAll, (nTokens - 1) * H, weights.finalNorm, scratch.normBuf, 0, H, cfg.rmsNormEps);
  const logitsView = wasmGemv(ctx, weights.lmHeadPtr, scratch.normBuf, 0, H, cfg.vocabSize);
  const lastLogits = new Float32Array(cfg.vocabSize);
  lastLogits.set(logitsView);
  return { lastLogits, aborted: false };
}

export class Boris2CpuEngine implements InferenceEngine {
  private ctx: Boris2CpuContext | null = null;
  private tokenizer: Boris2Tokenizer | null = null;
  private aborted = false;
  private status: EngineStatus = {
    state: 'uninitialized',
    backend: 'wasm-cpu',
    precision: 'float32',
    kvCacheEnabled: true,
    adapterInfo: null,
  };

  constructor(
    private readonly openSafetensors: () => Promise<{
      sf: SafetensorsFile;
      tokenizer: Boris2Tokenizer;
    }>,
    private readonly manifest: ModelManifest = BORIS2_THINK_MANIFEST
  ) {
    this.status.modelId = manifest.id;
  }

  public async load(onProgress: (p: LoadProgress) => void, signal?: AbortSignal): Promise<void> {
    this.status = { ...this.status, modelId: this.manifest.id, state: 'loading', error: undefined };
    try {
      if (signal?.aborted) throw new Error('Model loading aborted');
      const { sf, tokenizer } = await this.openSafetensors();
      this.tokenizer = tokenizer;
      const arch = this.manifest.architecture;
      if (arch.modelType !== 'boris2') {
        throw new Error(`Invalid architecture for Boris2CpuEngine: ${arch.modelType}`);
      }
      this.ctx = await loadBoris2CpuContext(
        sf,
        arch,
        (loaded, total, label) => {
          onProgress({
            stage: 'loading',
            loadedBytes: loaded,
            totalBytes: total,
            message: `Loading ${this.manifest.displayName} into WASM memory (${label})`,
          });
        },
        signal
      );
      this.status = {
        state: 'ready',
        modelId: this.manifest.id,
        backend: 'wasm-cpu',
        precision: 'float32',
        kvCacheEnabled: true,
        adapterInfo: null,
        memoryBytesEstimate: this.ctx.wasm.memory.buffer.byteLength,
      };
      onProgress({
        stage: 'ready',
        loadedBytes: 1,
        totalBytes: 1,
        message: `${this.manifest.displayName} WASM/CPU runtime ready`,
      });
    } catch (err) {
      this.ctx = null;
      this.tokenizer = null;
      const msg = err instanceof Error ? err.message : String(err);
      this.status = { ...this.status, state: 'error', error: msg };
      throw err;
    }
  }

  public getContext(): Boris2CpuContext {
    if (!this.ctx) throw new Error('CPU engine not loaded');
    return this.ctx;
  }

  public async generate(
    req: GenerateRequest,
    onToken: (t: TokenEvent) => void,
    onPrefillLogits?: (logits: Float32Array) => void
  ): Promise<GenerationResult> {
    if (!this.ctx || !this.tokenizer) {
      throw new Error('Engine not loaded');
    }
    if (req.promptIds.length === 0) {
      throw new Error('Cannot generate from an empty prompt.');
    }

    this.aborted = false;
    this.status = { ...this.status, state: 'generating', error: undefined };

    const tStart = performance.now();
    let ttftMs = 0;

    const cfg = this.ctx.cfg;
    const maxTotal = Math.min(cfg.maxPositionEmbeddings, req.promptIds.length + req.maxNewTokens);
    const maxNew = Math.max(0, maxTotal - req.promptIds.length);
    const ids = [...req.promptIds];
    const generatedIds: number[] = [];
    const matcher = new StopStringMatcher(req.stopStrings);
    const streamDec = this.tokenizer.createStreamingDecoder({ skipSpecialTokens: false });
    const cache = createCpuKvCache(cfg, maxTotal);

    let finishReason: GenerationResult['finishReason'] = 'length';
    let rawText = '';
    let emittedClean = '';

    try {
      // Batched Prefill (cooperative async so Abort works even on near-context-limit prompts)
      let lastLogits: Float32Array = new Float32Array(0);
      if (this.aborted) {
        finishReason = 'abort';
      } else {
        const prefillRes = await forwardPrefillBatchAsync(
          this.ctx,
          cache,
          ids,
          req.promptIds.length,
          () => this.aborted
        );
        if (prefillRes.aborted || this.aborted) {
          finishReason = 'abort';
        } else {
          lastLogits = prefillRes.lastLogits;
          onPrefillLogits?.(lastLogits);
        }
      }

      const decodeStart = performance.now();
      let lastYieldMs = decodeStart;

      const suppressIds =
        req.suppressTokenIds && req.suppressTokenIds.length > 0
          ? req.suppressTokenIds
          : this.manifest.suppressedTokenIds;
      const randomFn =
        req.seed != null && Number.isFinite(req.seed)
          ? createSeededRandom(req.seed)
          : Math.random;

      for (let step = 0; step < maxNew && !this.aborted && finishReason !== 'abort'; step++) {
        let nextId: number;
        const hasRepPenalty = (req.repetitionPenalty ?? 1.0) > 1.0;
        const isGreedy =
          req.doSample === false || req.temperature <= 0 || !Number.isFinite(req.temperature);
        if (isGreedy && !hasRepPenalty) {
          const yBase = this.ctx.yPtr >>> 2;
          const f32 = this.ctx.wasm.f32View();
          f32.set(lastLogits, yBase);
          if (suppressIds && suppressIds.length > 0) {
            applySuppressedTokensInPlace(f32.subarray(yBase, yBase + cfg.vocabSize), suppressIds);
          }
          nextId = this.ctx.wasm.argmax(this.ctx.yPtr, cfg.vocabSize);
        } else {
          nextId = sampleFromLogits(
            lastLogits,
            {
              doSample: req.doSample,
              temperature: req.temperature,
              topP: req.topP,
              topK: req.topK,
              repetitionPenalty: req.repetitionPenalty,
              recentTokenIds: ids,
              suppressTokenIds: suppressIds,
            },
            randomFn
          );
        }

        if (step === 0) {
          ttftMs = performance.now() - tStart;
        }

        generatedIds.push(nextId);
        ids.push(nextId);

        if (
          nextId === req.eosTokenId ||
          (req.stopTokenIds && req.stopTokenIds.includes(nextId))
        ) {
          rawText += streamDec.pushToken(nextId) + streamDec.flush();
          finishReason = 'stop';
          break;
        }

        const delta = streamDec.pushToken(nextId);
        if (delta) {
          rawText += delta;
        }

        const matchRes = matcher.push(delta);
        if (matchRes.emit) {
          emittedClean += matchRes.emit;
        }

        const elapsedSec = Math.max(0.001, (performance.now() - decodeStart) / 1000);
        const tps = step > 0 ? generatedIds.length / elapsedSec : 0;

        if (matchRes.emit || matchRes.matched) {
          onToken({
            tokenId: nextId,
            textDelta: matchRes.emit,
            generatedCount: generatedIds.length,
            tokensPerSec: tps,
          });
        }

        if (matchRes.matched) {
          rawText += streamDec.flush();
          finishReason = 'stop';
          break;
        }
        if (step + 1 >= maxNew) {
          finishReason = 'length';
          break;
        }

        const now = performance.now();
        if (now - lastYieldMs >= 16) {
          lastYieldMs = now;
          await new Promise((r) => setTimeout(r, 0));
          if (this.aborted) {
            finishReason = 'abort';
            break;
          }
        }

        lastLogits = forwardStepCached(this.ctx, cache, ids, ids.length - 1, true);
      }

      if (this.aborted) {
        finishReason = 'abort';
      }

      if (finishReason !== 'stop') {
        const tailBytes = streamDec.flush();
        if (tailBytes) {
          rawText += tailBytes;
          const tailMatch = matcher.push(tailBytes);
          if (tailMatch.emit) {
            emittedClean += tailMatch.emit;
            onToken({
              tokenId: -1,
              textDelta: tailMatch.emit,
              generatedCount: generatedIds.length,
              tokensPerSec:
                generatedIds.length / Math.max(0.001, (performance.now() - decodeStart) / 1000),
            });
          }
        }
      }

      const flushed = matcher.flush();
      if (flushed) {
        emittedClean += flushed;
        onToken({
          tokenId: -1,
          textDelta: flushed,
          generatedCount: generatedIds.length,
          tokensPerSec:
            generatedIds.length / Math.max(0.001, (performance.now() - decodeStart) / 1000),
        });
      }

      const decodeMs = Math.max(1, performance.now() - decodeStart);
      const totalMs = performance.now() - tStart;
      const tps =
        generatedIds.length > 0 ? generatedIds.length / Math.max(0.001, decodeMs / 1000) : 0;

      this.status = { ...this.status, state: 'ready', error: undefined };

      return {
        generatedIds,
        rawText,
        cleanText: emittedClean,
        finishReason,
        promptTokens: req.promptIds.length,
        generatedTokens: generatedIds.length,
        ttftMs,
        decodeMs,
        totalMs,
        tokensPerSec: tps,
        backend: 'wasm-cpu',
        precision: 'float32',
        modelId: this.manifest.id,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (this.ctx && this.tokenizer) {
        this.status = { ...this.status, state: 'ready', error: undefined };
      } else {
        this.status = { ...this.status, state: 'error', error: msg };
      }
      throw err;
    }
  }

  public async generateSwarmBatch(
    req: SwarmBatchRequest,
    onProgress: (ev: SwarmBatchProgressEvent) => void
  ): Promise<SwarmBatchResult> {
    if (!this.ctx || !this.tokenizer) {
      throw new Error('Engine not loaded');
    }
    if (req.candidates.length === 0) {
      return { results: [], backend: 'wasm-cpu', decodeMs: 0, totalMs: 0, tokensPerSec: 0 };
    }

    this.aborted = false;
    this.status = { ...this.status, state: 'generating', error: undefined };
    const tStart = performance.now();
    const cfg = this.ctx.cfg;
    const defaultSuppress =
      req.suppressTokenIds && req.suppressTokenIds.length > 0
        ? req.suppressTokenIds
        : this.manifest.suppressedTokenIds;

    try {
      // Group identical prompts to share prefill computation
      const groups = new Map<
        string,
        { promptIds: number[]; maxTotal: number; indices: number[] }
      >();
      req.candidates.forEach((c, idx) => {
        const key = c.promptIds.join(',');
        const maxTotal = Math.min(cfg.maxPositionEmbeddings, c.promptIds.length + c.maxNewTokens);
        const g = groups.get(key);
        if (g) {
          g.maxTotal = Math.max(g.maxTotal, maxTotal);
          g.indices.push(idx);
        } else {
          groups.set(key, { promptIds: c.promptIds, maxTotal, indices: [idx] });
        }
      });

      interface CpuSwarmSlot {
        id: number;
        specIdx: number;
        ids: number[];
        generatedIds: number[];
        maxNew: number;
        matcher: StopStringMatcher;
        streamDec: ReturnType<Boris2Tokenizer['createStreamingDecoder']>;
        rawText: string;
        emittedClean: string;
        finishReason: FinishReason;
        looped: boolean;
        done: boolean;
        promptTokens: number;
        cache: CpuKvCache;
        lastLogits: Float32Array;
        randomFn: () => number;
      }

      const slots: CpuSwarmSlot[] = new Array(req.candidates.length);
      for (const grp of groups.values()) {
        if (this.aborted) break;
        const baseCache = createCpuKvCache(cfg, grp.maxTotal);
        const prefill = await forwardPrefillBatchAsync(
          this.ctx,
          baseCache,
          grp.promptIds,
          grp.promptIds.length,
          () => this.aborted
        );
        if (prefill.aborted || this.aborted) break;

        for (let k = 0; k < grp.indices.length; k++) {
          const specIdx = grp.indices[k];
          const spec = req.candidates[specIdx];
          const maxTotal = Math.min(
            cfg.maxPositionEmbeddings,
            spec.promptIds.length + spec.maxNewTokens
          );
          const maxNew = Math.max(0, maxTotal - spec.promptIds.length);
          const cache =
            k === grp.indices.length - 1
              ? baseCache
              : cloneCpuKvCache(baseCache, cfg, grp.maxTotal);
          slots[specIdx] = {
            id: spec.id,
            specIdx,
            ids: [...spec.promptIds],
            generatedIds: [],
            maxNew,
            matcher: new StopStringMatcher(spec.stopStrings),
            streamDec: this.tokenizer.createStreamingDecoder({ skipSpecialTokens: false }),
            rawText: '',
            emittedClean: '',
            finishReason: maxNew === 0 ? 'length' : 'length',
            looped: false,
            done: maxNew === 0,
            promptTokens: spec.promptIds.length,
            cache,
            lastLogits: new Float32Array(prefill.lastLogits),
            randomFn:
              spec.seed != null && Number.isFinite(spec.seed)
                ? createSeededRandom(spec.seed)
                : Math.random,
          };
        }
      }

      const decodeStart = performance.now();
      let lastYieldMs = decodeStart;
      let totalTokens = 0;

      for (let step = 0; !this.aborted; step++) {
        let activeCount = 0;
        for (const slot of slots) {
          if (!slot || slot.done) continue;
          activeCount++;
          const spec = req.candidates[slot.specIdx];
          const nextId = sampleFromLogits(
            slot.lastLogits,
            {
              doSample: spec.doSample,
              temperature: spec.temperature,
              topP: spec.topP,
              topK: spec.topK,
              repetitionPenalty: spec.repetitionPenalty,
              recentTokenIds: slot.ids,
              suppressTokenIds: defaultSuppress,
            },
            slot.randomFn
          );

          slot.generatedIds.push(nextId);
          slot.ids.push(nextId);
          totalTokens++;

          if (
            nextId === req.eosTokenId ||
            (req.stopTokenIds && req.stopTokenIds.includes(nextId))
          ) {
            slot.rawText += slot.streamDec.pushToken(nextId) + slot.streamDec.flush();
            slot.finishReason = 'stop';
            slot.done = true;
          } else {
            const delta = slot.streamDec.pushToken(nextId);
            if (delta) slot.rawText += delta;
            const matchRes = slot.matcher.push(delta);
            if (matchRes.emit) slot.emittedClean += matchRes.emit;
            if (matchRes.matched) {
              slot.rawText += slot.streamDec.flush();
              slot.finishReason = 'stop';
              slot.done = true;
            } else if (slot.generatedIds.length >= slot.maxNew) {
              slot.finishReason = 'length';
              slot.done = true;
            } else if (
              req.checkLooped !== false &&
              slot.generatedIds.length >= 96 &&
              (slot.generatedIds.length & 7) === 0 &&
              isLoopedTokenSequence(slot.generatedIds)
            ) {
              slot.looped = true;
              slot.finishReason = 'stop';
              slot.done = true;
            }
          }

          if (!slot.done) {
            slot.lastLogits = forwardStepCached(
              this.ctx,
              slot.cache,
              slot.ids,
              slot.ids.length - 1,
              true
            );
          } else {
            if (slot.finishReason !== 'stop') {
              const tail = slot.streamDec.flush();
              if (tail) {
                slot.rawText += tail;
                slot.emittedClean += slot.matcher.push(tail).emit;
              }
            }
            slot.emittedClean += slot.matcher.flush();
          }
        }

        if (activeCount === 0) break;

        const now = performance.now();
        if (now - lastYieldMs >= 16) {
          lastYieldMs = now;
          const elapsedSec = Math.max(0.001, (now - decodeStart) / 1000);
          onProgress({
            activeIds: slots.filter((s) => s && !s.done).map((s) => s.id),
            completedIds: slots.filter((s) => s && s.done).map((s) => s.id),
            totalTokens,
            tokensPerSec: step > 0 ? totalTokens / elapsedSec : 0,
          });
          await new Promise((r) => setTimeout(r, 0));
        }
      }

      const decodeMs = Math.max(1, performance.now() - decodeStart);
      const totalMs = Math.max(1, performance.now() - tStart);
      const results: SwarmBatchCandidateResult[] = req.candidates.map((spec, idx) => {
        const slot = slots[idx];
        if (!slot) {
          return {
            id: spec.id,
            generatedIds: [],
            rawText: '',
            cleanText: '',
            finishReason: this.aborted ? 'abort' : 'error',
            promptTokens: spec.promptIds.length,
            generatedTokens: 0,
            looped: false,
          };
        }
        if (!slot.done) {
          const tail = slot.streamDec.flush();
          if (tail) {
            slot.rawText += tail;
            slot.emittedClean += slot.matcher.push(tail).emit;
          }
          slot.emittedClean += slot.matcher.flush();
        }
        return {
          id: slot.id,
          generatedIds: slot.generatedIds,
          rawText: slot.rawText,
          cleanText: slot.emittedClean,
          finishReason: this.aborted && !slot.done ? 'abort' : slot.finishReason,
          promptTokens: slot.promptTokens,
          generatedTokens: slot.generatedIds.length,
          looped: slot.looped || isLoopedTokenSequence(slot.generatedIds),
        };
      });

      this.status = { ...this.status, state: 'ready', error: undefined };
      const tps = totalTokens / Math.max(0.001, decodeMs / 1000);
      onProgress({
        activeIds: [],
        completedIds: results.map((r) => r.id),
        totalTokens,
        tokensPerSec: tps,
      });

      return {
        results,
        backend: 'wasm-cpu',
        decodeMs,
        totalMs,
        tokensPerSec: tps,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (this.ctx && this.tokenizer) {
        this.status = { ...this.status, state: 'ready', error: undefined };
      } else {
        this.status = { ...this.status, state: 'error', error: msg };
      }
      throw err;
    }
  }

  public async scoreOptions(req: ScoreOptionsRequest): Promise<number[]> {
    if (!this.ctx) {
      throw new Error('CPU engine not loaded');
    }
    if (req.promptIds.length === 0 || req.optionTokenIds.length === 0) {
      return req.optionTokenIds.map(() => 1 / Math.max(1, req.optionTokenIds.length));
    }
    this.aborted = false;
    const cfg = this.ctx.cfg;
    const clampedIds =
      req.promptIds.length > cfg.maxPositionEmbeddings
        ? req.promptIds.slice(req.promptIds.length - cfg.maxPositionEmbeddings)
        : req.promptIds;
    const cache = createCpuKvCache(cfg, clampedIds.length);
    const prefillRes = await forwardPrefillBatchAsync(
      this.ctx,
      cache,
      clampedIds,
      clampedIds.length,
      () => this.aborted
    );
    if (prefillRes.aborted || prefillRes.lastLogits.length === 0) {
      return req.optionTokenIds.map(() => 1 / req.optionTokenIds.length);
    }
    const temp = Math.max(0.05, req.temperature ?? 1.0);
    const rawVals = req.optionTokenIds.map((id) => (prefillRes.lastLogits[id] ?? -1e9) / temp);
    let maxVal = -Infinity;
    for (const v of rawVals) if (v > maxVal) maxVal = v;
    const exps = rawVals.map((v) => Math.exp(v - maxVal));
    const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map((e) => e / sumExp);
  }

  public abort(): void {
    this.aborted = true;
  }

  public async unload(): Promise<void> {
    this.aborted = false;
    this.ctx = null;
    this.tokenizer = null;
    this.status = {
      state: 'uninitialized',
      modelId: this.manifest.id,
      backend: 'wasm-cpu',
      precision: 'float32',
      kvCacheEnabled: true,
      adapterInfo: null,
    };
  }

  public getStatus(): EngineStatus {
    return { ...this.status };
  }
}
