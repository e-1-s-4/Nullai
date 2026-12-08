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
  hasRepetitionDoomLoop,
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
  inputNormPtr: number;
  postAttnNorm: Float32Array;
  postAttnNormPtr: number;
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
  finalNormPtr: number;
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
  // Single-step WASM-resident buffers for zero-copy decode
  hPtr: number; // [H]
  normPtr: number; // [H]
  qkvRawPtr: number; // [qkvDim]
  qStepPtr: number; // [qd]
  kStepPtr: number; // [kd]
  vStepPtr: number; // [kd]
  attnStepPtr: number; // [qd]
  oOutPtr: number; // [H]
  gateUpStepPtr: number; // [2 * inter]
  mlpActPtr: number; // [inter]
  ngramBufPtr: number; // [H]
  decodeKvBasePtr: number;
  decodeKvCap: number;
  decodeKPtrs: number[];
  decodeVPtrs: number[];
  wasmKvCacheRef: CpuKvCache | null;
  wasmKvDocStart: number;
  wasmKvNextT: number;
  ropeCos: Float32Array; // [maxPos * (headDim/2)]
  ropeSin: Float32Array; // [maxPos * (headDim/2)]
  // Reusable JS scratch for single-step forward / prefill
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
  prefillScratch: {
    cap: number;
    docStarts: Int32Array;
    positions: Int32Array;
    hAll: Float32Array;
    normAll: Float32Array;
    qkvAll: Float32Array;
    qAll: Float32Array;
    attnAll: Float32Array;
    mlpAll: Float32Array;
    lastLogits: Float32Array;
  };
  swarmScratch: {
    cap: number;
    tPos: Int32Array;
    docStarts: Int32Array;
    inDocPos: Int32Array;
    hBatch: Float32Array;
    normBatch: Float32Array;
    qkvBatch: Float32Array;
    attnBatch: Float32Array;
    mlpBatch: Float32Array;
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

  try {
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
    const finalNormPtr = allocAndCopy(finalNorm);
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
        inputNormPtr: allocAndCopy(inputNorm),
        postAttnNorm,
        postAttnNormPtr: allocAndCopy(postAttnNorm),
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
    const H = cfg.hiddenSize;
    const inter = cfg.intermediateSize;

    // Scratch buffers
    const xPtr = wasm.allocBytes(Math.max(inter * 2, H) * 4, 16);
    const yPtr = wasm.allocBytes(cfg.vocabSize * 4, 16);
    const xMatPtr = wasm.allocBytes(PREFILL_CHUNK * Math.max(inter, H) * 4, 16);
    const yMatBytes = Math.max(PREFILL_CHUNK * inter * 2, LM_CHUNK * cfg.vocabSize) * 4;
    const yMatPtr = wasm.allocBytes(yMatBytes, 16);
    const qMatPtr = wasm.allocBytes(cfg.maxPositionEmbeddings * qd * 4, 16);
    const kMatPtr = wasm.allocBytes(cfg.maxPositionEmbeddings * kd * 4, 16);
    const vMatPtr = wasm.allocBytes(cfg.maxPositionEmbeddings * kd * 4, 16);
    const attnMatPtr = wasm.allocBytes(cfg.maxPositionEmbeddings * qd * 4, 16);
    const scoresPtr = wasm.allocBytes(cfg.maxPositionEmbeddings * 4, 16);

    // Single-step WASM buffers
    const hPtr = wasm.allocBytes(H * 4, 16);
    const normPtr = wasm.allocBytes(H * 4, 16);
    const qkvRawPtr = wasm.allocBytes(qkvDim * 4, 16);
    const qStepPtr = wasm.allocBytes(qd * 4, 16);
    const kStepPtr = wasm.allocBytes(kd * 4, 16);
    const vStepPtr = wasm.allocBytes(kd * 4, 16);
    const attnStepPtr = wasm.allocBytes(qd * 4, 16);
    const oOutPtr = wasm.allocBytes(H * 4, 16);
    const gateUpStepPtr = wasm.allocBytes(2 * inter * 4, 16);
    const mlpActPtr = wasm.allocBytes(inter * 4, 16);
    const ngramBufPtr = wasm.allocBytes(H * 4, 16);
    const decodeKvBasePtr = wasm.getHeapTop();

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

    await wasm.initThreadPool();
    report('ready');

    return {
      wasm,
      weights: {
        embedTokens,
        lmHeadPtr,
        finalNorm,
        finalNormPtr,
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
      hPtr,
      normPtr,
      qkvRawPtr,
      qStepPtr,
      kStepPtr,
      vStepPtr,
      attnStepPtr,
      oOutPtr,
      gateUpStepPtr,
      mlpActPtr,
      ngramBufPtr,
      decodeKvBasePtr,
      decodeKvCap: 0,
      decodeKPtrs: [],
      decodeVPtrs: [],
      wasmKvCacheRef: null,
      wasmKvDocStart: -1,
      wasmKvNextT: -1,
      ropeCos,
      ropeSin,
      scratch: {
        h: new Float32Array(H),
        normBuf: new Float32Array(H),
        qkvRaw: new Float32Array(qkvDim),
        qkvConv: new Float32Array(qkvDim),
        qVec: new Float32Array(qd),
        kVec: new Float32Array(kd),
        vVec: new Float32Array(kd),
        attnOut: new Float32Array(qd),
        mlpAct: new Float32Array(inter),
        scores: new Float32Array(cfg.maxPositionEmbeddings),
        ngramBuf: new Float32Array(H),
      },
      prefillScratch: {
        cap: 0,
        docStarts: new Int32Array(0),
        positions: new Int32Array(0),
        hAll: new Float32Array(0),
        normAll: new Float32Array(0),
        qkvAll: new Float32Array(0),
        qAll: new Float32Array(0),
        attnAll: new Float32Array(0),
        mlpAll: new Float32Array(0),
        lastLogits: new Float32Array(cfg.vocabSize),
      },
      swarmScratch: {
        cap: 0,
        tPos: new Int32Array(0),
        docStarts: new Int32Array(0),
        inDocPos: new Int32Array(0),
        hBatch: new Float32Array(0),
        normBatch: new Float32Array(0),
        qkvBatch: new Float32Array(0),
        attnBatch: new Float32Array(0),
        mlpBatch: new Float32Array(0),
      },
    };
  } catch (err) {
    await wasm.destroy().catch(() => {});
    throw err;
  }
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

function ensureBorisDecodeKvMirror(ctx: Boris2CpuContext, cache: CpuKvCache, t: number): void {
  const { cfg, wasm } = ctx;
  const kd = cfg.numKeyValueHeads * cfg.headDim;
  const reqCap = Math.max(cache.maxLen, t + 1, 64);

  let capacityReallocated = false;
  if (reqCap > ctx.decodeKvCap || ctx.decodeKPtrs.length !== cfg.numHiddenLayers) {
    wasm.setHeapTop(ctx.decodeKvBasePtr);
    ctx.decodeKPtrs = new Array(cfg.numHiddenLayers);
    ctx.decodeVPtrs = new Array(cfg.numHiddenLayers);
    for (let li = 0; li < cfg.numHiddenLayers; li++) {
      ctx.decodeKPtrs[li] = wasm.allocBytes(reqCap * kd * 4, 16);
      ctx.decodeVPtrs[li] = wasm.allocBytes(reqCap * kd * 4, 16);
    }
    ctx.decodeKvCap = reqCap;
    capacityReallocated = true;
  }

  const nextDocStart = cache.docStart;
  if (
    capacityReallocated ||
    ctx.wasmKvCacheRef !== cache ||
    ctx.wasmKvDocStart !== nextDocStart ||
    ctx.wasmKvNextT !== t
  ) {
    if (t > nextDocStart) {
      const f32 = wasm.f32View();
      const copyStart = nextDocStart * kd;
      const copyEnd = t * kd;
      for (let li = 0; li < cfg.numHiddenLayers; li++) {
        f32.set(cache.k[li].subarray(copyStart, copyEnd), (ctx.decodeKPtrs[li] >>> 2) + copyStart);
        f32.set(cache.v[li].subarray(copyStart, copyEnd), (ctx.decodeVPtrs[li] >>> 2) + copyStart);
      }
    }
    ctx.wasmKvCacheRef = cache;
    ctx.wasmKvDocStart = nextDocStart;
  }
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

function forwardStepCachedToWasm(
  ctx: Boris2CpuContext,
  cache: CpuKvCache,
  ids: ArrayLike<number>,
  t: number,
  computeLogits: boolean
): void {
  const { cfg, weights, scratch, wasm } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const qkvDim = qd + 2 * kd;
  const inter = cfg.intermediateSize;
  const scale = 1.0 / Math.sqrt(hd);
  const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;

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

  ensureBorisDecodeKvMirror(ctx, cache, t);

  const f32 = wasm.f32View();
  const hIdx = ctx.hPtr >>> 2;
  const qkvIdx = ctx.qkvRawPtr >>> 2;
  const qStepIdx = ctx.qStepPtr >>> 2;
  const kStepIdx = ctx.kStepPtr >>> 2;
  const vStepIdx = ctx.vStepPtr >>> 2;

  f32.set(weights.embedTokens.subarray(tokenId * H, (tokenId + 1) * H), hIdx);

  const { qkvConv, ngramBuf } = scratch;
  const kStrideBytes = kd * 4;
  const dsByteOff = cache.docStart * kStrideBytes;
  const winLen = t - cache.docStart + 1;
  const tKvFloatOff = t * kd;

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
      f32.set(ngramBuf, ctx.ngramBufPtr >>> 2);
      wasm.vecAdd(ctx.hPtr, ctx.ngramBufPtr, H);
    }

    const layer = weights.layers[li];

    // 1. Attention
    wasm.rmsnorm(ctx.hPtr, layer.inputNormPtr, ctx.normPtr, H, cfg.rmsNormEps, true);
    wasm.gemv(layer.qkvPtr, ctx.normPtr, ctx.qkvRawPtr, qkvDim, H);

    const rawPrev = cache.rawPrev[li];
    const prev1 = m1 ? rawPrev : null;
    const prev2 = m2 ? rawPrev : null;

    applyCanonAndRope(
      f32,
      qkvIdx,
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
      f32,
      qStepIdx,
      f32,
      kStepIdx,
      f32,
      vStepIdx
    );

    // Shift rawPrev: slot1 <- slot0, slot0 <- qkvRaw
    rawPrev.copyWithin(qkvDim, 0, qkvDim);
    rawPrev.set(f32.subarray(qkvIdx, qkvIdx + qkvDim), 0);

    // Write K, V to both JS cache (for cloning/branching safety) and WASM decode KV mirror
    const kSub = f32.subarray(kStepIdx, kStepIdx + kd);
    const vSub = f32.subarray(vStepIdx, vStepIdx + kd);
    cache.k[li].set(kSub, tKvFloatOff);
    cache.v[li].set(vSub, tKvFloatOff);
    const decodeKPtr = ctx.decodeKPtrs[li];
    const decodeVPtr = ctx.decodeVPtrs[li];
    f32.set(kSub, (decodeKPtr >>> 2) + tKvFloatOff);
    f32.set(vSub, (decodeVPtr >>> 2) + tKvFloatOff);

    // Attend over [docStart .. t] strictly inside WASM SIMD
    for (let head = 0; head < cfg.numAttentionHeads; head++) {
      const hByteOff = head * hd * 4;
      const kvHead = Math.floor(head / kvRatio);
      const kvByteOff = dsByteOff + kvHead * hd * 4;

      const maxScore = wasm.attnQk(
        ctx.qStepPtr + hByteOff,
        decodeKPtr + kvByteOff,
        kStrideBytes,
        ctx.scoresPtr,
        winLen,
        hd,
        scale
      );
      wasm.softmax(ctx.scoresPtr, winLen, maxScore);
      wasm.attnVAcc(
        ctx.scoresPtr,
        decodeVPtr + kvByteOff,
        kStrideBytes,
        ctx.attnStepPtr + hByteOff,
        winLen,
        hd
      );
    }

    wasm.gemv(layer.oPtr, ctx.attnStepPtr, ctx.oOutPtr, H, qd);
    wasm.vecAdd(ctx.hPtr, ctx.oOutPtr, H);

    // 2. MLP (SwiGLU)
    wasm.rmsnorm(ctx.hPtr, layer.postAttnNormPtr, ctx.normPtr, H, cfg.rmsNormEps, true);
    wasm.gemv(layer.gateUpPtr, ctx.normPtr, ctx.gateUpStepPtr, 2 * inter, H);
    wasm.swiglu(ctx.gateUpStepPtr, ctx.gateUpStepPtr + inter * 4, ctx.mlpActPtr, inter);
    wasm.gemv(layer.downPtr, ctx.mlpActPtr, ctx.oOutPtr, H, inter);
    wasm.vecAdd(ctx.hPtr, ctx.oOutPtr, H);
  }

  cache.length = t + 1;
  ctx.wasmKvNextT = t + 1;

  if (!computeLogits) return;

  wasm.rmsnorm(ctx.hPtr, weights.finalNormPtr, ctx.normPtr, H, cfg.rmsNormEps, true);
  wasm.gemv(weights.lmHeadPtr, ctx.normPtr, ctx.yPtr, cfg.vocabSize, H);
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
  forwardStepCachedToWasm(ctx, cache, ids, t, computeLogits);
  if (!computeLogits) {
    return new Float32Array(0);
  }
  const yBase = ctx.yPtr >>> 2;
  const logits = new Float32Array(ctx.cfg.vocabSize);
  logits.set(ctx.wasm.f32View().subarray(yBase, yBase + ctx.cfg.vocabSize));
  return logits;
}

function forwardStepCachedGreedy(
  ctx: Boris2CpuContext,
  cache: CpuKvCache,
  ids: ArrayLike<number>,
  t: number,
  suppressIds?: number[]
): number {
  forwardStepCachedToWasm(ctx, cache, ids, t, true);
  if (suppressIds && suppressIds.length > 0) {
    const yBase = ctx.yPtr >>> 2;
    applySuppressedTokensInPlace(
      ctx.wasm.f32View().subarray(yBase, yBase + ctx.cfg.vocabSize),
      suppressIds
    );
  }
  return ctx.wasm.argmax(ctx.yPtr, ctx.cfg.vocabSize);
}

function ensureBorisPrefillScratch(ctx: Boris2CpuContext, nTokens: number) {
  const ps = ctx.prefillScratch;
  if (nTokens <= ps.cap) return ps;
  const { cfg } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const qkvDim = qd + 2 * kd;
  const inter = cfg.intermediateSize;
  const nextCap = Math.min(cfg.maxPositionEmbeddings, Math.max(nTokens, ps.cap * 2, 128));
  ps.cap = nextCap;
  ps.docStarts = new Int32Array(nextCap);
  ps.positions = new Int32Array(nextCap);
  ps.hAll = new Float32Array(nextCap * H);
  ps.normAll = new Float32Array(nextCap * H);
  ps.qkvAll = new Float32Array(nextCap * qkvDim);
  ps.qAll = new Float32Array(nextCap * qd);
  ps.attnAll = new Float32Array(nextCap * qd);
  ps.mlpAll = new Float32Array(nextCap * inter);
  return ps;
}

function ensureBorisSwarmScratch(ctx: Boris2CpuContext, B: number) {
  const ss = ctx.swarmScratch;
  if (B <= ss.cap) return ss;
  const { cfg } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const qkvDim = qd + 2 * kd;
  const inter = cfg.intermediateSize;
  const nextCap = Math.max(B, ss.cap * 2, 8);
  ss.cap = nextCap;
  ss.tPos = new Int32Array(nextCap);
  ss.docStarts = new Int32Array(nextCap);
  ss.inDocPos = new Int32Array(nextCap);
  ss.hBatch = new Float32Array(nextCap * H);
  ss.normBatch = new Float32Array(nextCap * H);
  ss.qkvBatch = new Float32Array(nextCap * qkvDim);
  ss.attnBatch = new Float32Array(nextCap * qd);
  ss.mlpBatch = new Float32Array(nextCap * inter);
  return ss;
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

  const ps = ensureBorisPrefillScratch(ctx, nTokens);
  const { docStarts, positions, hAll, normAll, qkvAll, qAll, attnAll, mlpAll } = ps;

  // Track docStart and pos for every token [0..nTokens-1]
  let curDocStart = 0;
  for (let t = 0; t < nTokens; t++) {
    if (t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId)) {
      curDocStart = t;
    }
    docStarts[t] = curDocStart;
    positions[t] = t - curDocStart;
  }
  cache.docStart = curDocStart;

  for (let t = 0; t < nTokens; t++) {
    const tid = ids[t];
    if (!Number.isInteger(tid) || tid < 0 || tid >= cfg.vocabSize) {
      throw new Error(`Token ID out of range (${tid}) for vocabSize ${cfg.vocabSize}`);
    }
    hAll.set(weights.embedTokens.subarray(tid * H, (tid + 1) * H), t * H);
  }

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

    f32.set(qAll.subarray(0, nTokens * qd), qBaseWasm);
    f32.set(kCache.subarray(0, nTokens * kd), kBaseWasm);
    f32.set(vCache.subarray(0, nTokens * kd), vBaseWasm);

    const kStrideBytes = kd * 4;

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

        ctx.wasm.softmax(ctx.scoresPtr, winLen, maxScore);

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
  shouldAbort: () => boolean,
  reuseLogitsOut?: Float32Array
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

  const ps = ensureBorisPrefillScratch(ctx, nTokens);
  const { docStarts, positions, hAll, normAll, qkvAll, qAll, attnAll, mlpAll } = ps;

  let curDocStart = 0;
  for (let t = 0; t < nTokens; t++) {
    if (t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId)) {
      curDocStart = t;
    }
    docStarts[t] = curDocStart;
    positions[t] = t - curDocStart;
  }
  cache.docStart = curDocStart;

  for (let t = 0; t < nTokens; t++) {
    const tid = ids[t];
    if (!Number.isInteger(tid) || tid < 0 || tid >= cfg.vocabSize) {
      throw new Error(`Token ID out of range (${tid}) for vocabSize ${cfg.vocabSize}`);
    }
    hAll.set(weights.embedTokens.subarray(tid * H, (tid + 1) * H), t * H);
  }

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

    f32.set(qAll.subarray(0, nTokens * qd), qBaseWasm);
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

        ctx.wasm.softmax(ctx.scoresPtr, winLen, maxScore);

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
  const lastLogits = reuseLogitsOut ?? new Float32Array(cfg.vocabSize);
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
    if (this.ctx) {
      await this.ctx.wasm.destroy();
      this.ctx = null;
    }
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
      if (this.ctx) {
        await this.ctx.wasm.destroy().catch(() => {});
      }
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
    let stopReasonDetail: string | undefined;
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
          () => this.aborted,
          onPrefillLogits ? undefined : this.ctx.prefillScratch.lastLogits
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

      const hasRepPenalty = (req.repetitionPenalty ?? 1.0) > 1.0;
      const isGreedy =
        req.doSample === false || req.temperature <= 0 || !Number.isFinite(req.temperature);
      const fastGreedy = isGreedy && !hasRepPenalty;
      let precomputedGreedyId = -1;

      for (let step = 0; step < maxNew && !this.aborted && finishReason !== 'abort'; step++) {
        let nextId: number;
        if (fastGreedy && precomputedGreedyId >= 0) {
          nextId = precomputedGreedyId;
        } else if (fastGreedy) {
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
        if (generatedIds.length >= 16 && hasRepetitionDoomLoop(generatedIds, 8)) {
          rawText += streamDec.flush();
          finishReason = 'stop';
          stopReasonDetail = 'Stopped early: detected 8× repetition doom-loop.';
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

        if (fastGreedy) {
          precomputedGreedyId = forwardStepCachedGreedy(
            this.ctx,
            cache,
            ids,
            ids.length - 1,
            suppressIds
          );
        } else {
          lastLogits = forwardStepCached(this.ctx, cache, ids, ids.length - 1, true);
        }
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
        ...(stopReasonDetail ? { stopReasonDetail } : {}),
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
        fastGreedy: boolean;
        greedyNextId: number;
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
          () => this.aborted,
          this.ctx.prefillScratch.lastLogits
        );
        if (prefill.aborted || this.aborted) break;

        let groupGreedyNextId = -1;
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
          const hasRepPenalty = (spec.repetitionPenalty ?? 1.0) > 1.0;
          const isGreedy =
            spec.doSample === false ||
            spec.temperature <= 0 ||
            !Number.isFinite(spec.temperature);
          const fastGreedy = isGreedy && !hasRepPenalty;

          if (fastGreedy && groupGreedyNextId < 0) {
            const yBase = this.ctx.yPtr >>> 2;
            const f32 = this.ctx.wasm.f32View();
            f32.set(prefill.lastLogits, yBase);
            if (defaultSuppress && defaultSuppress.length > 0) {
              applySuppressedTokensInPlace(
                f32.subarray(yBase, yBase + cfg.vocabSize),
                defaultSuppress
              );
            }
            groupGreedyNextId = this.ctx.wasm.argmax(this.ctx.yPtr, cfg.vocabSize);
          }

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
            finishReason: 'length',
            looped: false,
            done: maxNew === 0,
            promptTokens: spec.promptIds.length,
            cache,
            fastGreedy,
            greedyNextId: fastGreedy ? groupGreedyNextId : -1,
            lastLogits: fastGreedy ? new Float32Array(0) : new Float32Array(prefill.lastLogits),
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
      const decodeSlots: CpuSwarmSlot[] = [];
      const greedyMask = new Uint8Array(req.candidates.length);
      const greedyOut = new Int32Array(req.candidates.length);

      for (let step = 0; !this.aborted; step++) {
        let activeCount = 0;
        decodeSlots.length = 0;
        for (const slot of slots) {
          if (!slot || slot.done) continue;
          activeCount++;
          const spec = req.candidates[slot.specIdx];
          const nextId = slot.fastGreedy
            ? slot.greedyNextId
            : sampleFromLogits(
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
            decodeSlots.push(slot);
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

        if (decodeSlots.length === 1) {
          const onlySlot = decodeSlots[0];
          if (onlySlot.fastGreedy) {
            onlySlot.greedyNextId = forwardStepCachedGreedy(
              this.ctx,
              onlySlot.cache,
              onlySlot.ids,
              onlySlot.ids.length - 1,
              defaultSuppress
            );
          } else {
            onlySlot.lastLogits = forwardStepCached(
              this.ctx,
              onlySlot.cache,
              onlySlot.ids,
              onlySlot.ids.length - 1,
              true
            );
          }
        } else if (decodeSlots.length > 1) {
          let anyGreedy = false;
          for (let i = 0; i < decodeSlots.length; i++) {
            const g = decodeSlots[i].fastGreedy ? 1 : 0;
            greedyMask[i] = g;
            if (g) anyGreedy = true;
          }
          forwardSwarmStepBatchBoris2(
            this.ctx,
            decodeSlots,
            anyGreedy
              ? { greedyMask, greedyOut, suppressTokenIds: defaultSuppress }
              : undefined
          );
          if (anyGreedy) {
            for (let i = 0; i < decodeSlots.length; i++) {
              if (greedyMask[i]) {
                decodeSlots[i].greedyNextId = greedyOut[i];
              }
            }
          }
        }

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
      () => this.aborted,
      this.ctx.prefillScratch.lastLogits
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
    const prev = this.ctx;
    this.ctx = null;
    this.tokenizer = null;
    if (prev) {
      await prev.wasm.destroy();
    }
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

export interface Boris2SwarmBatchSlot {
  ids: number[];
  cache: CpuKvCache;
  lastLogits: Float32Array;
}

export interface CpuSwarmStepOptions {
  greedyMask?: Uint8Array;
  greedyOut?: Int32Array;
  suppressTokenIds?: number[];
}

export function forwardSwarmStepBatchBoris2(
  ctx: Boris2CpuContext,
  slots: Boris2SwarmBatchSlot[],
  options?: CpuSwarmStepOptions
): void {
  const { cfg, weights, scratch, wasm } = ctx;
  const B = slots.length;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const qkvDim = qd + 2 * kd;
  const inter = cfg.intermediateSize;
  const scale = 1.0 / Math.sqrt(hd);
  const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;

  ctx.wasmKvNextT = -1;

  const ss = ensureBorisSwarmScratch(ctx, B);
  const { tPos, docStarts, inDocPos, hBatch, normBatch, qkvBatch, attnBatch, mlpBatch } = ss;

  for (let b = 0; b < B; b++) {
    const slot = slots[b];
    const t = slot.ids.length - 1;
    const tokenId = slot.ids[t];
    if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= cfg.vocabSize) {
      throw new Error(`Token ID out of range (${tokenId}) for vocabSize ${cfg.vocabSize}`);
    }
    const isBoundary =
      t === 0 || (cfg.eosResetsContext && slot.ids[t - 1] === cfg.eosTokenId);
    if (isBoundary) {
      slot.cache.docStart = t;
    }
    tPos[b] = t;
    docStarts[b] = slot.cache.docStart;
    inDocPos[b] = t - slot.cache.docStart;
    hBatch.set(weights.embedTokens.subarray(tokenId * H, (tokenId + 1) * H), b * H);
  }

  const { qkvConv, ngramBuf } = scratch;
  const kStrideBytes = kd * 4;

  for (let li = 0; li < cfg.numHiddenLayers; li++) {
    if (li === cfg.ngramInsertAfter) {
      for (let b = 0; b < B; b++) {
        const slot = slots[b];
        const t = tPos[b];
        const pos = inDocPos[b];
        computeNgramResidual(
          ctx,
          slot.ids[t],
          t >= 1 ? slot.ids[t - 1] : 0,
          t >= 2 ? slot.ids[t - 2] : 0,
          pos >= 1,
          pos >= 2,
          ngramBuf
        );
        const hBase = b * H;
        for (let d = 0; d < H; d++) hBatch[hBase + d] += ngramBuf[d];
      }
    }

    const layer = weights.layers[li];

    for (let b = 0; b < B; b++) {
      rmsnormInto(hBatch, b * H, layer.inputNorm, normBatch, b * H, H, cfg.rmsNormEps);
    }

    for (let off = 0; off < B; off += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, B - off);
      const view = wasmGemmChunk(
        ctx,
        layer.qkvPtr,
        normBatch.subarray(off * H, (off + cnt) * H),
        H,
        qkvDim,
        cnt
      );
      qkvBatch.set(view, off * qkvDim);
    }

    const f32 = wasm.f32View();
    const qStepIdx = ctx.qStepPtr >>> 2;
    const kStepIdx = ctx.kStepPtr >>> 2;
    const vStepIdx = ctx.vStepPtr >>> 2;
    const kMatIdx = ctx.kMatPtr >>> 2;
    const vMatIdx = ctx.vMatPtr >>> 2;
    const aStepIdx = ctx.attnStepPtr >>> 2;

    for (let b = 0; b < B; b++) {
      const slot = slots[b];
      const t = tPos[b];
      const ds = docStarts[b];
      const pos = inDocPos[b];
      const rawPrev = slot.cache.rawPrev[li];

      applyCanonAndRope(
        qkvBatch,
        b * qkvDim,
        pos >= 1 ? rawPrev : null,
        0,
        pos >= 2 ? rawPrev : null,
        qkvDim,
        layer.canon,
        ctx.ropeCos,
        ctx.ropeSin,
        pos,
        cfg,
        qkvConv,
        f32,
        qStepIdx,
        f32,
        kStepIdx,
        f32,
        vStepIdx
      );

      rawPrev.copyWithin(qkvDim, 0, qkvDim);
      rawPrev.set(qkvBatch.subarray(b * qkvDim, (b + 1) * qkvDim), 0);

      const kCache = slot.cache.k[li];
      const vCache = slot.cache.v[li];
      kCache.set(f32.subarray(kStepIdx, kStepIdx + kd), t * kd);
      vCache.set(f32.subarray(vStepIdx, vStepIdx + kd), t * kd);

      const winLen = t - ds + 1;
      const kvStart = ds * kd;
      const kvEnd = (t + 1) * kd;
      f32.set(kCache.subarray(kvStart, kvEnd), kMatIdx);
      f32.set(vCache.subarray(kvStart, kvEnd), vMatIdx);

      for (let head = 0; head < cfg.numAttentionHeads; head++) {
        const hByteOff = head * hd * 4;
        const kvHead = Math.floor(head / kvRatio);
        const kvByteOff = kvHead * hd * 4;

        const maxScore = wasm.attnQk(
          ctx.qStepPtr + hByteOff,
          ctx.kMatPtr + kvByteOff,
          kStrideBytes,
          ctx.scoresPtr,
          winLen,
          hd,
          scale
        );
        wasm.softmax(ctx.scoresPtr, winLen, maxScore);
        wasm.attnVAcc(
          ctx.scoresPtr,
          ctx.vMatPtr + kvByteOff,
          kStrideBytes,
          ctx.attnStepPtr + hByteOff,
          winLen,
          hd
        );
      }

      attnBatch.set(f32.subarray(aStepIdx, aStepIdx + qd), b * qd);
    }

    for (let off = 0; off < B; off += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, B - off);
      const oView = wasmGemmChunk(
        ctx,
        layer.oPtr,
        attnBatch.subarray(off * qd, (off + cnt) * qd),
        qd,
        H,
        cnt
      );
      const base = off * H;
      for (let i = 0; i < cnt * H; i++) hBatch[base + i] += oView[i];
    }

    for (let b = 0; b < B; b++) {
      rmsnormInto(hBatch, b * H, layer.postAttnNorm, normBatch, b * H, H, cfg.rmsNormEps);
    }

    const twoInter = 2 * inter;
    for (let off = 0; off < B; off += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, B - off);
      const guView = wasmGemmChunk(
        ctx,
        layer.gateUpPtr,
        normBatch.subarray(off * H, (off + cnt) * H),
        H,
        twoInter,
        cnt
      );
      for (let b = 0; b < cnt; b++) {
        const guBase = b * twoInter;
        const mBase = (off + b) * inter;
        for (let j = 0; j < inter; j++) {
          const g = guView[guBase + j];
          const u = guView[guBase + inter + j];
          mlpBatch[mBase + j] = (g / (1.0 + Math.exp(-g))) * u;
        }
      }
    }

    for (let off = 0; off < B; off += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, B - off);
      const dView = wasmGemmChunk(
        ctx,
        layer.downPtr,
        mlpBatch.subarray(off * inter, (off + cnt) * inter),
        inter,
        H,
        cnt
      );
      const base = off * H;
      for (let i = 0; i < cnt * H; i++) hBatch[base + i] += dView[i];
    }
  }

  for (let b = 0; b < B; b++) {
    slots[b].cache.length = tPos[b] + 1;
    rmsnormInto(hBatch, b * H, weights.finalNorm, normBatch, b * H, H, cfg.rmsNormEps);
  }

  const gMask = options?.greedyMask;
  const gOut = options?.greedyOut;
  const suppressIds = options?.suppressTokenIds;
  for (let off = 0; off < B; off += LM_CHUNK) {
    const cnt = Math.min(LM_CHUNK, B - off);
    const lv = wasmGemmChunk(
      ctx,
      weights.lmHeadPtr,
      normBatch.subarray(off * H, (off + cnt) * H),
      H,
      cfg.vocabSize,
      cnt
    );
    for (let b = 0; b < cnt; b++) {
      const slotIdx = off + b;
      if (gMask && gOut && gMask[slotIdx]) {
        if (suppressIds && suppressIds.length > 0) {
          applySuppressedTokensInPlace(
            lv.subarray(b * cfg.vocabSize, (b + 1) * cfg.vocabSize),
            suppressIds
          );
        }
        gOut[slotIdx] = wasm.argmax(ctx.yMatPtr + b * cfg.vocabSize * 4, cfg.vocabSize);
      } else {
        slots[slotIdx].lastLogits.set(lv.subarray(b * cfg.vocabSize, (b + 1) * cfg.vocabSize));
      }
    }
  }
}
