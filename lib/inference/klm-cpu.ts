/**
 * MinimaLabs/KLM-1.6 F32 CPU/WASM Inference Engine.
 *
 * Implements the full KLM-1.6 hybrid architecture equation-for-equation with
 * transformers modeling_klm.py:
 * - Tie-weight token embeddings + LM head [4160, 512]
 * - NgramMemory with I32 bigram keys [125000] & I64 trigram keys [38000] + EOS history reset
 * - Block AttnResSources (unweighted RMSNorm keys, 49 learned query*norm vectors)
 * - 24 residual blocks:
 *   - Blocks 3, 7, 11, 15, 19, 23: GQA Attention (8 Q heads, 4 KV heads, dim 64)
 *     with per-head QK-RMSNorm, half-rotation RoPE at absolute sequence positions,
 *     v_first value residual mixing, document-boundary causal mask, and sigmoid output gate
 *   - All other 18 blocks: GatedDeltaNet-2 (4 heads x 128) with causal depthwise
 *     short_conv (width 4, document-start masking + SiLU), L2-normalized Q/K,
 *     fp32 log_decay with A_log/dt_bias and decay_floor=-20, delta recurrence with
 *     document-start state reset, per-head o_norm (eps=1e-5), and sigmoid-gated output
 * - SwiGLU MLP (512 -> 1408 -> 512)
 */

import {
  KLM_1_6_MANIFEST,
  type KlmArchitectureConfig,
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

interface KlmAttentionBlockWeights {
  isAttention: true;
  mixerNorm: Float32Array;
  mixerNormPtr: number; // WASM [H]
  ffnNorm: Float32Array;
  ffnNormPtr: number; // WASM [H]
  qkvGatePtr: number; // WASM concatenated [qd + 2*kd + H, H]
  oPtr: number; // [H, H]
  qNorm: Float32Array; // [headDim]
  kNorm: Float32Array; // [headDim]
  valueMix: Float32Array; // [2]
  ffnGateUpPtr: number; // WASM concatenated [2*inter, H]
  ffnDownPtr: number; // [H, inter]
}

interface KlmGdnBlockWeights {
  isAttention: false;
  mixerNorm: Float32Array;
  mixerNormPtr: number; // WASM [H]
  ffnNorm: Float32Array;
  ffnNormPtr: number; // WASM [H]
  gdnInputPtr: number; // WASM concatenated [5*inner + 2*gdnHeadDim, H]
  f1Ptr: number; // [inner, gdnHeadDim]
  g1Ptr: number; // [inner, gdnHeadDim]
  g1Bias: Float32Array; // [inner]
  g1BiasPtr: number; // WASM [inner]
  qConv: Float32Array; // [inner, 4]
  kConv: Float32Array; // [inner, 4]
  vConv: Float32Array; // [inner, 4]
  aLog: Float32Array; // [gdnHeads]
  dtBias: Float32Array; // [inner]
  oNorm: Float32Array; // [gdnHeadDim]
  oNormPtr: number; // WASM [gdnHeadDim]
  oPtr: number; // [H, inner]
  ffnGateUpPtr: number; // WASM concatenated [2*inter, H]
  ffnDownPtr: number; // [H, inter]
}

type KlmBlockWeights = KlmAttentionBlockWeights | KlmGdnBlockWeights;

interface KlmCpuWeights {
  embedTokens: Float32Array; // [vocabSize, H]
  lmHeadPtr: number; // WASM [vocabSize, H]
  finalNorm: Float32Array; // [H]
  finalNormPtr: number; // WASM [H]
  attnResQueries: Float32Array; // [2 * L + 1, H] pre-multiplied query * norm
  attnResQueriesPtr: number; // WASM [2 * L + 1, H]
  memory: {
    bigramKeys: Int32Array; // [nBigrams]
    bigram: Float32Array; // [nBigrams + 1, ngramDim]
    bigramProj: Float32Array; // [H, ngramDim]
    trigramKeys: BigInt64Array; // [nTrigrams]
    trigram: Float32Array; // [nTrigrams + 1, ngramDim]
    trigramProj: Float32Array; // [H, ngramDim]
  };
  blocks: KlmBlockWeights[];
}

const PREFILL_CHUNK = 128;
const LM_CHUNK = 64;

export interface KlmCpuContext {
  wasm: WasmGemvRuntime;
  weights: KlmCpuWeights;
  cfg: KlmArchitectureConfig;
  xPtr: number;
  yPtr: number;
  xMatPtr: number;
  yMatPtr: number;
  qMatPtr: number;
  kMatPtr: number;
  vMatPtr: number;
  attnMatPtr: number;
  scoresPtr: number;
  attnScratchBasePtr: number;
  attnCap: number;
  // WASM-resident single-step decode buffers
  srcValuesPtr: number;
  srcNormedPtr: number;
  resScoresPtr: number;
  partialNormPtr: number;
  mixedPtr: number;
  normPtr: number;
  mixerOutPtr: number;
  blockSumPtr: number;
  qkvGateOutPtr: number;
  vFirstPtr: number;
  attnOutPtr: number;
  gdnInputOutPtr: number;
  gdnQConvPtr: number;
  gdnKConvPtr: number;
  gdnVConvPtr: number;
  gdnGPtr: number;
  gdnFPtr: number;
  gdnGatePtr: number;
  gdnErasePtr: number;
  gdnOPtr: number;
  ffnGateUpOutPtr: number;
  ffnActPtr: number;
  gdnStatePtrs: number[];
  decodeAttnKPtrs: number[];
  decodeAttnVPtrs: number[];
  decodeBasePtr: number;
  decodeCap: number;
  decodeCacheRef: KlmCpuCache | null;
  decodeDocStart: number;
  decodeNextT: number;
  ropeCos: Float32Array;
  ropeSin: Float32Array;
  maxSources: number;
  scratch: {
    srcValues: Float32Array; // [maxSources * H]
    srcNormed: Float32Array; // [maxSources * H]
    partialNorm: Float32Array; // [H]
    resLogits: Float32Array; // [maxSources + 1]
    resWeights: Float32Array; // [maxSources + 1]
    mixed: Float32Array; // [H]
    normBuf: Float32Array; // [H]
    ngramBuf: Float32Array; // [H]
    vFirst: Float32Array; // [kd]
    hasVFirst: boolean;
    qAttn: Float32Array; // [qd]
    kAttn: Float32Array; // [kd]
    vAttn: Float32Array; // [kd]
    attnOut: Float32Array; // [qd]
    attnGate: Float32Array; // [H]
    scores: Float32Array; // [maxPos]
    gdnQ: Float32Array; // [inner]
    gdnK: Float32Array; // [inner]
    gdnV: Float32Array; // [inner]
    gdnQConv: Float32Array; // [inner]
    gdnKConv: Float32Array; // [inner]
    gdnVConv: Float32Array; // [inner]
    gdnB: Float32Array; // [inner]
    gdnW: Float32Array; // [inner]
    gdnF: Float32Array; // [inner]
    gdnG: Float32Array; // [inner]
    gdnGate: Float32Array; // [inner]
    gdnO: Float32Array; // [inner]
    gdnErase: Float32Array; // [gdnHeadDim]
    ffnGate: Float32Array; // [inter]
    ffnUp: Float32Array; // [inter]
    mixerOut: Float32Array; // [H]
    blockSum: Float32Array; // [H]
  };
  prefillScratch: {
    cap: number;
    docStarts: Int32Array;
    inDocPositions: Int32Array;
    allSrcValues: Float32Array;
    allSrcNormed: Float32Array;
    mixedAll: Float32Array;
    normAll: Float32Array;
    mixerOutAll: Float32Array;
    blockSumAll: Float32Array;
    vFirstAll: Float32Array;
    qAttnAll: Float32Array;
    attnGateAll: Float32Array;
    attnOutAll: Float32Array;
    gdnQAll: Float32Array;
    gdnKAll: Float32Array;
    gdnVAll: Float32Array;
    gdnBAll: Float32Array;
    gdnWAll: Float32Array;
    gdnF0All: Float32Array;
    gdnFAll: Float32Array;
    gdnG0All: Float32Array;
    gdnG1All: Float32Array;
    gdnOAll: Float32Array;
    ffnActAll: Float32Array;
    ffnDownAll: Float32Array;
    lastLogits: Float32Array;
  };
  swarmScratch: {
    cap: number;
    tPos: Int32Array;
    docStarts: Int32Array;
    inDocPos: Int32Array;
    isDocStartArr: Uint8Array;
    allSrcValues: Float32Array;
    allSrcNormed: Float32Array;
    mixedBatch: Float32Array;
    normBatch: Float32Array;
    mixerOutBatch: Float32Array;
    blockSumBatch: Float32Array;
    vFirstBatch: Float32Array;
    qkvGateBatch: Float32Array;
    attnOutBatch: Float32Array;
    gdnInputBatch: Float32Array;
    gdnF0Batch: Float32Array;
    gdnFBatch: Float32Array;
    gdnG0Batch: Float32Array;
    gdnG1Batch: Float32Array;
    gdnOBatch: Float32Array;
    ffnActBatch: Float32Array;
    ffnDownBatch: Float32Array;
  };
}

export interface KlmCpuCache {
  maxLen: number;
  length: number;
  docStart: number;
  // Attention KV cache per block index (populated only where isAttention)
  attnK: Array<Float32Array | null>;
  attnV: Array<Float32Array | null>;
  // GDN state [heads * headDim * headDim] and 3-slot conv windows [3 * inner] per block index
  gdnState: Array<Float32Array | null>;
  gdnWinQ: Array<Float32Array | null>;
  gdnWinK: Array<Float32Array | null>;
  gdnWinV: Array<Float32Array | null>;
}

export function createKlmCpuCache(cfg: KlmArchitectureConfig, maxLen = cfg.maxPositionEmbeddings): KlmCpuCache {
  const kd = cfg.numKeyValueHeads * cfg.headDim;
  const inner = cfg.gdnHeads * cfg.gdnHeadDim;
  const winLen = cfg.gdnConvKernel - 1;
  const attnK: Array<Float32Array | null> = [];
  const attnV: Array<Float32Array | null> = [];
  const gdnState: Array<Float32Array | null> = [];
  const gdnWinQ: Array<Float32Array | null> = [];
  const gdnWinK: Array<Float32Array | null> = [];
  const gdnWinV: Array<Float32Array | null> = [];

  try {
    for (let i = 0; i < cfg.numHiddenLayers; i++) {
      const isAttn = i % cfg.attentionEvery === cfg.attentionEvery - 1;
      if (isAttn) {
        attnK.push(new Float32Array(maxLen * kd));
        attnV.push(new Float32Array(maxLen * kd));
        gdnState.push(null);
        gdnWinQ.push(null);
        gdnWinK.push(null);
        gdnWinV.push(null);
      } else {
        attnK.push(null);
        attnV.push(null);
        gdnState.push(new Float32Array(cfg.gdnHeads * cfg.gdnHeadDim * cfg.gdnHeadDim));
        gdnWinQ.push(new Float32Array(winLen * inner));
        gdnWinK.push(new Float32Array(winLen * inner));
        gdnWinV.push(new Float32Array(winLen * inner));
      }
    }
  } catch (err) {
    attnK.length = 0;
    attnV.length = 0;
    gdnState.length = 0;
    gdnWinQ.length = 0;
    gdnWinK.length = 0;
    gdnWinV.length = 0;
    const attnLayers = Math.floor(cfg.numHiddenLayers / cfg.attentionEvery);
    const estMiB = Math.round((attnLayers * 2 * maxLen * kd * 4) / (1024 * 1024));
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(
      `Insufficient browser memory to allocate ${maxLen}-token KLM KV cache (~${estMiB} MiB). Reduce Max Tokens or shorten the prompt. (${detail})`
    );
  }

  return {
    maxLen,
    length: 0,
    docStart: 0,
    attnK,
    attnV,
    gdnState,
    gdnWinQ,
    gdnWinK,
    gdnWinV,
  };
}

export function cloneKlmCpuCache(
  src: KlmCpuCache,
  cfg: KlmArchitectureConfig,
  maxLen = src.maxLen
): KlmCpuCache {
  const kd = cfg.numKeyValueHeads * cfg.headDim;
  const copyKv = Math.min(src.length, maxLen) * kd;
  const attnK: Array<Float32Array | null> = [];
  const attnV: Array<Float32Array | null> = [];
  const gdnState: Array<Float32Array | null> = [];
  const gdnWinQ: Array<Float32Array | null> = [];
  const gdnWinK: Array<Float32Array | null> = [];
  const gdnWinV: Array<Float32Array | null> = [];

  for (let i = 0; i < cfg.numHiddenLayers; i++) {
    if (src.attnK[i] && src.attnV[i]) {
      const dk = new Float32Array(maxLen * kd);
      const dv = new Float32Array(maxLen * kd);
      if (copyKv > 0) {
        dk.set(src.attnK[i]!.subarray(0, copyKv));
        dv.set(src.attnV[i]!.subarray(0, copyKv));
      }
      attnK.push(dk);
      attnV.push(dv);
      gdnState.push(null);
      gdnWinQ.push(null);
      gdnWinK.push(null);
      gdnWinV.push(null);
    } else {
      attnK.push(null);
      attnV.push(null);
      gdnState.push(new Float32Array(src.gdnState[i]!));
      gdnWinQ.push(new Float32Array(src.gdnWinQ[i]!));
      gdnWinK.push(new Float32Array(src.gdnWinK[i]!));
      gdnWinV.push(new Float32Array(src.gdnWinV[i]!));
    }
  }

  return {
    maxLen,
    length: src.length,
    docStart: src.docStart,
    attnK,
    attnV,
    gdnState,
    gdnWinQ,
    gdnWinK,
    gdnWinV,
  };
}

function binarySearchInt32Row(keys: Int32Array, query: number): number {
  const n = keys.length;
  if (n === 0) return 0;
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (keys[mid] < query) lo = mid + 1;
    else hi = mid;
  }
  return keys[lo] === query ? lo + 1 : 0;
}

function binarySearchInt64Row(keys: BigInt64Array, query: bigint): number {
  const n = keys.length;
  if (n === 0) return 0;
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (keys[mid] < query) lo = mid + 1;
    else hi = mid;
  }
  return keys[lo] === query ? lo + 1 : 0;
}

function rmsnormWeighted(
  x: Float32Array,
  xOff: number,
  w: Float32Array,
  out: Float32Array,
  outOff: number,
  dim: number,
  eps: number
): void {
  let ss = 0;
  for (let i = 0; i < dim; i++) {
    const v = x[xOff + i];
    ss += v * v;
  }
  const scale = 1.0 / Math.sqrt(ss / dim + eps);
  for (let i = 0; i < dim; i++) {
    out[outOff + i] = x[xOff + i] * scale * w[i];
  }
}

function rmsnormUnweighted(
  x: Float32Array,
  xOff: number,
  out: Float32Array,
  outOff: number,
  dim: number,
  eps: number
): void {
  let ss = 0;
  for (let i = 0; i < dim; i++) {
    const v = x[xOff + i];
    ss += v * v;
  }
  const scale = 1.0 / Math.sqrt(ss / dim + eps);
  for (let i = 0; i < dim; i++) {
    out[outOff + i] = x[xOff + i] * scale;
  }
}


function wasmGemmChunk(
  ctx: KlmCpuContext,
  wPtr: number,
  input: Float32Array,
  inDim: number,
  outDim: number,
  nTokens: number
): Float32Array {
  const f32 = ctx.wasm.f32View();
  f32.set(input.subarray(0, nTokens * inDim), ctx.xMatPtr >>> 2);
  ctx.wasm.gemm(wPtr, ctx.xMatPtr, ctx.yMatPtr, outDim, inDim, nTokens);
  const yBase = ctx.yMatPtr >>> 2;
  return f32.subarray(yBase, yBase + nTokens * outDim);
}

export function computeYarnRopeTables(cfg: KlmArchitectureConfig): {
  ropeCos: Float32Array;
  ropeSin: Float32Array;
} {
  const halfHd = cfg.headDim >>> 1;
  const ropeCos = new Float32Array(cfg.maxPositionEmbeddings * halfHd);
  const ropeSin = new Float32Array(cfg.maxPositionEmbeddings * halfHd);
  const invFreq = new Float32Array(halfHd);
  const yarnFactor = cfg.yarnFactor ?? 1.0;
  const origMaxPos = cfg.yarnOriginalMaxPositionEmbeddings ?? 2048;

  for (let j = 0; j < halfHd; j++) {
    invFreq[j] = 1.0 / Math.pow(cfg.ropeTheta, (2 * j) / cfg.headDim);
  }

  let mscale = 1.0;
  if (yarnFactor > 1.0) {
    const twoPi = 2 * Math.PI;
    const denom = 2 * Math.log(cfg.ropeTheta);
    const findCorrectionDim = (numRotations: number) =>
      (cfg.headDim * Math.log(origMaxPos / (numRotations * twoPi))) / denom;
    const low = Math.max(Math.floor(findCorrectionDim(32)), 0);
    const high = Math.min(Math.ceil(findCorrectionDim(1)), cfg.headDim - 1);
    const span = Math.max(high - low, 1e-3);
    for (let j = 0; j < halfHd; j++) {
      const ramp = Math.max(0, Math.min(1, (j - low) / span));
      invFreq[j] = (invFreq[j] / yarnFactor) * ramp + invFreq[j] * (1 - ramp);
    }
    mscale = 0.1 * Math.log(yarnFactor) + 1.0;
  }

  for (let pos = 0; pos < cfg.maxPositionEmbeddings; pos++) {
    const base = pos * halfHd;
    for (let j = 0; j < halfHd; j++) {
      const ang = pos * invFreq[j];
      ropeCos[base + j] = Math.fround(Math.cos(ang) * mscale);
      ropeSin[base + j] = Math.fround(Math.sin(ang) * mscale);
    }
  }
  return { ropeCos, ropeSin };
}

function ensureKlmCpuPrefillScratch(ctx: KlmCpuContext, neededTokens: number): void {
  if (neededTokens <= ctx.attnCap) return;
  const clamped = Math.min(ctx.cfg.maxPositionEmbeddings, neededTokens);
  // Above 2048 tokens, grow tightly to clamped instead of 2x doubling to conserve WASM linear memory.
  const nextCap =
    clamped <= 2048
      ? Math.min(ctx.cfg.maxPositionEmbeddings, Math.max(clamped, ctx.attnCap * 2))
      : clamped;
  const qd = ctx.cfg.numAttentionHeads * ctx.cfg.headDim;
  const kd = ctx.cfg.numKeyValueHeads * ctx.cfg.headDim;
  try {
    ctx.wasm.setHeapTop(ctx.attnScratchBasePtr);
    ctx.qMatPtr = ctx.wasm.allocBytes(nextCap * qd * 4, 16);
    ctx.kMatPtr = ctx.wasm.allocBytes(nextCap * kd * 4, 16);
    ctx.vMatPtr = ctx.wasm.allocBytes(nextCap * kd * 4, 16);
    ctx.attnMatPtr = ctx.wasm.allocBytes(nextCap * qd * 4, 16);
    ctx.scoresPtr = ctx.wasm.allocBytes(nextCap * 4, 16);
    ctx.decodeBasePtr = ctx.wasm.getHeapTop();
    ctx.decodeCap = 0;
    ctx.decodeCacheRef = null;
    ctx.decodeNextT = -1;
    if (ctx.scratch.scores.length < nextCap) {
      ctx.scratch.scores = new Float32Array(nextCap);
    }
    ctx.attnCap = nextCap;
  } catch (err) {
    ctx.wasm.setHeapTop(ctx.attnScratchBasePtr);
    ctx.decodeBasePtr = ctx.attnScratchBasePtr;
    ctx.attnCap = 0;
    ctx.decodeCap = 0;
    ctx.decodeCacheRef = null;
    ctx.decodeNextT = -1;
    const estMiB = Math.round((nextCap * (2 * qd + 2 * kd + 1) * 4) / (1024 * 1024));
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(
      `Insufficient browser memory for ${nextCap}-token WASM prefill scratch (~${estMiB} MiB). Shorten the prompt, disable Multi-turn history, or switch to WebGPU. (${detail})`
    );
  }
}

export async function loadKlmCpuContext(
  sf: SafetensorsFile,
  cfg: KlmArchitectureConfig = KLM_1_6_MANIFEST.architecture as KlmArchitectureConfig,
  onProgress?: (loaded: number, total: number, label: string) => void,
  signal?: AbortSignal
): Promise<KlmCpuContext> {
  if (signal?.aborted) throw new Error('Model loading aborted');
  const wasm = await createWasmGemvRuntime(440 * 1024 * 1024);

  try {
    const allocAndCopy = (arr: Float32Array): number => {
      const ptr = wasm.allocBytes(arr.byteLength, 16);
      wasm.f32View().set(arr, ptr >>> 2);
      return ptr;
    };

    const allocConcat2 = (a: Float32Array, b: Float32Array): number => {
      const ptr = wasm.allocBytes(a.byteLength + b.byteLength, 16);
      const f32 = wasm.f32View();
      const base = ptr >>> 2;
      f32.set(a, base);
      f32.set(b, base + a.length);
      return ptr;
    };

    const allocConcatList = (arrays: Float32Array[]): number => {
      let totalBytes = 0;
      for (const a of arrays) totalBytes += a.byteLength;
      const ptr = wasm.allocBytes(totalBytes, 16);
      const f32 = wasm.f32View();
      let off = ptr >>> 2;
      for (const a of arrays) {
        f32.set(a, off);
        off += a.length;
      }
      return ptr;
    };

    const totalSteps = cfg.numHiddenLayers + 3;
    let step = 0;
    const report = (label: string) => {
      step++;
      onProgress?.(step, totalSteps, label);
    };

    if (signal?.aborted) throw new Error('Model loading aborted');
    const embedTokens = await sf.readFloat32('model.embed.weight');
    const lmHeadPtr = allocAndCopy(embedTokens);
    const finalNorm = await sf.readFloat32('model.norm.weight');
    const finalNormPtr = allocAndCopy(finalNorm);
    const rawResQuery = await sf.readFloat32('model.attn_res_query');
    const rawResNorm = await sf.readFloat32('model.attn_res_norm');
    const attnResQueries = new Float32Array(rawResQuery.length);
    for (let i = 0; i < rawResQuery.length; i++) {
      attnResQueries[i] = rawResQuery[i] * rawResNorm[i];
    }
    const attnResQueriesPtr = allocAndCopy(attnResQueries);
    report('embeddings');

    if (signal?.aborted) throw new Error('Model loading aborted');
    const bigramKeys = await sf.readInt32('model.memory.bigram_keys');
    const bigram = await sf.readFloat32('model.memory.bigram.weight');
    const bigramProj = await sf.readFloat32('model.memory.bigram_proj.weight');
    const trigramKeys = await sf.readInt64AsBigInt('model.memory.trigram_keys');
    const trigram = await sf.readFloat32('model.memory.trigram.weight');
    const trigramProj = await sf.readFloat32('model.memory.trigram_proj.weight');
    report('ngram');

    const H = cfg.hiddenSize;
    const qd = cfg.numAttentionHeads * cfg.headDim;
    const kd = cfg.numKeyValueHeads * cfg.headDim;
    const inner = cfg.gdnHeads * cfg.gdnHeadDim;
    const inter = cfg.intermediateSize;
    const maxSources = cfg.numHiddenLayers + 2;

    const gdnStatePtrs: number[] = new Array(cfg.numHiddenLayers).fill(0);
    const decodeAttnKPtrs: number[] = new Array(cfg.numHiddenLayers).fill(0);
    const decodeAttnVPtrs: number[] = new Array(cfg.numHiddenLayers).fill(0);

    const blocks: KlmBlockWeights[] = [];
    for (let i = 0; i < cfg.numHiddenLayers; i++) {
      if (signal?.aborted) throw new Error('Model loading aborted');
      const p = `model.blocks.${i}`;
      const isAttn = i % cfg.attentionEvery === cfg.attentionEvery - 1;
      const mixerNorm = await sf.readFloat32(`${p}.mixer_norm.weight`);
      const ffnNorm = await sf.readFloat32(`${p}.ffn_norm.weight`);
      const mixerNormPtr = allocAndCopy(mixerNorm);
      const ffnNormPtr = allocAndCopy(ffnNorm);
      const ffnGateW = await sf.readFloat32(`${p}.ffn.gate.weight`);
      const ffnUpW = await sf.readFloat32(`${p}.ffn.up.weight`);
      const ffnGateUpPtr = allocConcat2(ffnGateW, ffnUpW);
      const ffnDownPtr = allocAndCopy(await sf.readFloat32(`${p}.ffn.down.weight`));

      if (isAttn) {
        const qW = await sf.readFloat32(`${p}.mixer.q_proj.weight`);
        const kW = await sf.readFloat32(`${p}.mixer.k_proj.weight`);
        const vW = await sf.readFloat32(`${p}.mixer.v_proj.weight`);
        const gateW = await sf.readFloat32(`${p}.mixer.gate_proj.weight`);
        const qkvGatePtr = allocConcatList([qW, kW, vW, gateW]);
        blocks.push({
          isAttention: true,
          mixerNorm,
          mixerNormPtr,
          ffnNorm,
          ffnNormPtr,
          qkvGatePtr,
          oPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.o_proj.weight`)),
          qNorm: await sf.readFloat32(`${p}.mixer.q_norm.weight`),
          kNorm: await sf.readFloat32(`${p}.mixer.k_norm.weight`),
          valueMix: await sf.readFloat32(`${p}.mixer.value_mix`),
          ffnGateUpPtr,
          ffnDownPtr,
        });
      } else {
        const qW = await sf.readFloat32(`${p}.mixer.q_proj.weight`);
        const kW = await sf.readFloat32(`${p}.mixer.k_proj.weight`);
        const vW = await sf.readFloat32(`${p}.mixer.v_proj.weight`);
        const bW = await sf.readFloat32(`${p}.mixer.b_proj.weight`);
        const wW = await sf.readFloat32(`${p}.mixer.w_proj.weight`);
        const f0W = await sf.readFloat32(`${p}.mixer.f_proj.0.weight`);
        const g0W = await sf.readFloat32(`${p}.mixer.g_proj.0.weight`);
        const gdnInputPtr = allocConcatList([qW, kW, vW, bW, wW, f0W, g0W]);
        const g1Bias = await sf.readFloat32(`${p}.mixer.g_proj.1.bias`);
        const oNorm = await sf.readFloat32(`${p}.mixer.o_norm.weight`);
        gdnStatePtrs[i] = wasm.allocBytes(cfg.gdnHeads * cfg.gdnHeadDim * cfg.gdnHeadDim * 4, 16);

        blocks.push({
          isAttention: false,
          mixerNorm,
          mixerNormPtr,
          ffnNorm,
          ffnNormPtr,
          gdnInputPtr,
          f1Ptr: allocAndCopy(await sf.readFloat32(`${p}.mixer.f_proj.1.weight`)),
          g1Ptr: allocAndCopy(await sf.readFloat32(`${p}.mixer.g_proj.1.weight`)),
          g1Bias,
          g1BiasPtr: allocAndCopy(g1Bias),
          qConv: await sf.readFloat32(`${p}.mixer.q_conv1d.weight`),
          kConv: await sf.readFloat32(`${p}.mixer.k_conv1d.weight`),
          vConv: await sf.readFloat32(`${p}.mixer.v_conv1d.weight`),
          aLog: await sf.readFloat32(`${p}.mixer.A_log`),
          dtBias: await sf.readFloat32(`${p}.mixer.dt_bias`),
          oNorm,
          oNormPtr: allocAndCopy(oNorm),
          oPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.o_proj.weight`)),
          ffnGateUpPtr,
          ffnDownPtr,
        });
      }
      report(`block ${i + 1}/${cfg.numHiddenLayers}`);
    }

    const maxProjOut = Math.max(
      2 * inter,
      qd + 2 * kd + H,
      5 * inner + 2 * cfg.gdnHeadDim
    );
    const xPtr = wasm.allocBytes(Math.max(inter, H, inner) * 4, 16);
    const yPtr = wasm.allocBytes(Math.max(cfg.vocabSize, maxProjOut) * 4, 16);
    const xMatPtr = wasm.allocBytes(PREFILL_CHUNK * Math.max(inter, H, inner) * 4, 16);
    const yMatBytes = Math.max(PREFILL_CHUNK * maxProjOut, LM_CHUNK * cfg.vocabSize) * 4;
    const yMatPtr = wasm.allocBytes(yMatBytes, 16);

    // Static WASM-resident single-step decode buffers
    const srcValuesPtr = wasm.allocBytes(maxSources * H * 4, 16);
    const srcNormedPtr = wasm.allocBytes(maxSources * H * 4, 16);
    const resScoresPtr = wasm.allocBytes((maxSources + 1) * 4, 16);
    const partialNormPtr = wasm.allocBytes(H * 4, 16);
    const mixedPtr = wasm.allocBytes(H * 4, 16);
    const normPtr = wasm.allocBytes(H * 4, 16);
    const mixerOutPtr = wasm.allocBytes(H * 4, 16);
    const blockSumPtr = wasm.allocBytes(H * 4, 16);
    const qkvGateOutPtr = wasm.allocBytes((qd + 2 * kd + H) * 4, 16);
    const vFirstPtr = wasm.allocBytes(kd * 4, 16);
    const attnOutPtr = wasm.allocBytes(qd * 4, 16);
    const gdnInputOutPtr = wasm.allocBytes((5 * inner + 2 * cfg.gdnHeadDim) * 4, 16);
    const gdnQConvPtr = wasm.allocBytes(inner * 4, 16);
    const gdnKConvPtr = wasm.allocBytes(inner * 4, 16);
    const gdnVConvPtr = wasm.allocBytes(inner * 4, 16);
    const gdnGPtr = wasm.allocBytes(inner * 4, 16);
    const gdnFPtr = wasm.allocBytes(inner * 4, 16);
    const gdnGatePtr = wasm.allocBytes(inner * 4, 16);
    const gdnErasePtr = wasm.allocBytes(cfg.gdnHeadDim * 4, 16);
    const gdnOPtr = wasm.allocBytes(inner * 4, 16);
    const ffnGateUpOutPtr = wasm.allocBytes(2 * inter * 4, 16);
    const ffnActPtr = wasm.allocBytes(inter * 4, 16);

    const initialAttnCap = Math.min(cfg.maxPositionEmbeddings, 2048);
    const attnScratchBasePtr = wasm.getHeapTop();
    const qMatPtr = wasm.allocBytes(initialAttnCap * qd * 4, 16);
    const kMatPtr = wasm.allocBytes(initialAttnCap * kd * 4, 16);
    const vMatPtr = wasm.allocBytes(initialAttnCap * kd * 4, 16);
    const attnMatPtr = wasm.allocBytes(initialAttnCap * qd * 4, 16);
    const scoresPtr = wasm.allocBytes(initialAttnCap * 4, 16);
    const decodeBasePtr = wasm.getHeapTop();

    const { ropeCos, ropeSin } = computeYarnRopeTables(cfg);

    await wasm.initThreadPool();
    report('ready');

    return {
      wasm,
      weights: {
        embedTokens,
        lmHeadPtr,
        finalNorm,
        finalNormPtr,
        attnResQueries,
        attnResQueriesPtr,
        memory: { bigramKeys, bigram, bigramProj, trigramKeys, trigram, trigramProj },
        blocks,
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
      attnScratchBasePtr,
      attnCap: initialAttnCap,
      srcValuesPtr,
      srcNormedPtr,
      resScoresPtr,
      partialNormPtr,
      mixedPtr,
      normPtr,
      mixerOutPtr,
      blockSumPtr,
      qkvGateOutPtr,
      vFirstPtr,
      attnOutPtr,
      gdnInputOutPtr,
      gdnQConvPtr,
      gdnKConvPtr,
      gdnVConvPtr,
      gdnGPtr,
      gdnFPtr,
      gdnGatePtr,
      gdnErasePtr,
      gdnOPtr,
      ffnGateUpOutPtr,
      ffnActPtr,
      gdnStatePtrs,
      decodeAttnKPtrs,
      decodeAttnVPtrs,
      decodeBasePtr,
      decodeCap: 0,
      decodeCacheRef: null,
      decodeDocStart: 0,
      decodeNextT: -1,
      ropeCos,
      ropeSin,
      maxSources,
      scratch: {
        srcValues: new Float32Array(maxSources * H),
        srcNormed: new Float32Array(maxSources * H),
        partialNorm: new Float32Array(H),
        resLogits: new Float32Array(maxSources + 1),
        resWeights: new Float32Array(maxSources + 1),
        mixed: new Float32Array(H),
        normBuf: new Float32Array(H),
        ngramBuf: new Float32Array(H),
        vFirst: new Float32Array(kd),
        hasVFirst: false,
        qAttn: new Float32Array(qd),
        kAttn: new Float32Array(kd),
        vAttn: new Float32Array(kd),
        attnOut: new Float32Array(qd),
        attnGate: new Float32Array(H),
        scores: new Float32Array(initialAttnCap),
        gdnQ: new Float32Array(inner),
        gdnK: new Float32Array(inner),
        gdnV: new Float32Array(inner),
        gdnQConv: new Float32Array(inner),
        gdnKConv: new Float32Array(inner),
        gdnVConv: new Float32Array(inner),
        gdnB: new Float32Array(inner),
        gdnW: new Float32Array(inner),
        gdnF: new Float32Array(inner),
        gdnG: new Float32Array(inner),
        gdnGate: new Float32Array(inner),
        gdnO: new Float32Array(inner),
        gdnErase: new Float32Array(cfg.gdnHeadDim),
        ffnGate: new Float32Array(inter),
        ffnUp: new Float32Array(inter),
        mixerOut: new Float32Array(H),
        blockSum: new Float32Array(H),
      },
      prefillScratch: {
        cap: 0,
        docStarts: new Int32Array(0),
        inDocPositions: new Int32Array(0),
        allSrcValues: new Float32Array(0),
        allSrcNormed: new Float32Array(0),
        mixedAll: new Float32Array(0),
        normAll: new Float32Array(0),
        mixerOutAll: new Float32Array(0),
        blockSumAll: new Float32Array(0),
        vFirstAll: new Float32Array(0),
        qAttnAll: new Float32Array(0),
        attnGateAll: new Float32Array(0),
        attnOutAll: new Float32Array(0),
        gdnQAll: new Float32Array(0),
        gdnKAll: new Float32Array(0),
        gdnVAll: new Float32Array(0),
        gdnBAll: new Float32Array(0),
        gdnWAll: new Float32Array(0),
        gdnF0All: new Float32Array(0),
        gdnFAll: new Float32Array(0),
        gdnG0All: new Float32Array(0),
        gdnG1All: new Float32Array(0),
        gdnOAll: new Float32Array(0),
        ffnActAll: new Float32Array(0),
        ffnDownAll: new Float32Array(0),
        lastLogits: new Float32Array(cfg.vocabSize),
      },
      swarmScratch: {
        cap: 0,
        tPos: new Int32Array(0),
        docStarts: new Int32Array(0),
        inDocPos: new Int32Array(0),
        isDocStartArr: new Uint8Array(0),
        allSrcValues: new Float32Array(0),
        allSrcNormed: new Float32Array(0),
        mixedBatch: new Float32Array(0),
        normBatch: new Float32Array(0),
        mixerOutBatch: new Float32Array(0),
        blockSumBatch: new Float32Array(0),
        vFirstBatch: new Float32Array(0),
        qkvGateBatch: new Float32Array(0),
        attnOutBatch: new Float32Array(0),
        gdnInputBatch: new Float32Array(0),
        gdnF0Batch: new Float32Array(0),
        gdnFBatch: new Float32Array(0),
        gdnG0Batch: new Float32Array(0),
        gdnG1Batch: new Float32Array(0),
        gdnOBatch: new Float32Array(0),
        ffnActBatch: new Float32Array(0),
        ffnDownBatch: new Float32Array(0),
      },
    };
  } catch (err) {
    await wasm.destroy().catch(() => {});
    throw err;
  }
}

function computeKlmNgram(
  ctx: KlmCpuContext,
  tok: number,
  prev1Raw: number,
  prev2Raw: number,
  out: Float32Array,
  outOff: number
): void {
  const { cfg, weights } = ctx;
  const eos = cfg.eosTokenId;
  const V = cfg.vocabSize;
  const reset1 = prev1Raw === eos;
  const p1 = reset1 ? 0 : prev1Raw;
  const p2 = reset1 || prev2Raw === eos ? 0 : prev2Raw;

  const biQuery = p1 * V + tok;
  const biRow = binarySearchInt32Row(weights.memory.bigramKeys, biQuery);
  const triQuery = (BigInt(p2) * BigInt(V) + BigInt(p1)) * BigInt(V) + BigInt(tok);
  const triRow = binarySearchInt64Row(weights.memory.trigramKeys, triQuery);

  const dim = cfg.ngramDim;
  const biOff = biRow * dim;
  const triOff = triRow * dim;
  const biW = weights.memory.bigram;
  const biP = weights.memory.bigramProj;
  const triW = weights.memory.trigram;
  const triP = weights.memory.trigramProj;

  for (let d = 0; d < cfg.hiddenSize; d++) {
    let sum = 0;
    const pOff = d * dim;
    for (let k = 0; k < dim; k++) {
      sum += biP[pOff + k] * biW[biOff + k] + triP[pOff + k] * triW[triOff + k];
    }
    out[outOff + d] = sum;
  }
}

function applyHeadNormAndRope(
  vec: Float32Array,
  vecOff: number,
  weight: Float32Array,
  nHeads: number,
  headDim: number,
  eps: number,
  cosTable: Float32Array,
  sinTable: Float32Array,
  absPos: number
): void {
  const halfHd = headDim >>> 1;
  const ropeBase = absPos * halfHd;
  for (let h = 0; h < nHeads; h++) {
    const hOff = vecOff + h * headDim;
    let ss = 0;
    for (let j = 0; j < headDim; j++) {
      const v = vec[hOff + j];
      ss += v * v;
    }
    const scale = 1.0 / Math.sqrt(ss / headDim + eps);
    for (let j = 0; j < halfHd; j++) {
      const a = vec[hOff + j] * scale * weight[j];
      const b = vec[hOff + j + halfHd] * scale * weight[j + halfHd];
      const c = cosTable[ropeBase + j];
      const s = sinTable[ropeBase + j];
      vec[hOff + j] = a * c - b * s;
      vec[hOff + j + halfHd] = a * s + b * c;
    }
  }
}

function shortConvStep(
  proj: Float32Array,
  projOff: number,
  window: Float32Array,
  convW: Float32Array,
  out: Float32Array,
  channels: number,
  inDocPos: number
): void {
  const m0 = inDocPos >= 3 ? 1 : 0;
  const m1 = inDocPos >= 2 ? 1 : 0;
  const m2 = inDocPos >= 1 ? 1 : 0;
  const ch2 = 2 * channels;

  for (let c = 0; c < channels; c++) {
    const w0 = window[c];
    const w1 = window[channels + c];
    const w2 = window[ch2 + c];
    const xCur = proj[projOff + c];
    const cwOff = c * 4;
    const conv =
      w0 * convW[cwOff] * m0 +
      w1 * convW[cwOff + 1] * m1 +
      w2 * convW[cwOff + 2] * m2 +
      xCur * convW[cwOff + 3];
    out[c] = conv / (1.0 + Math.exp(-conv));
    window[c] = w1;
    window[channels + c] = w2;
    window[ch2 + c] = xCur;
  }
}

function computeGdnLogDecayInto(
  fRaw: Float32Array,
  fOff: number,
  dtBias: Float32Array,
  aLog: Float32Array,
  decayFloor: number,
  heads: number,
  headDim: number,
  outG: Float32Array
): void {
  const ceiling = Math.log(-decayFloor);
  for (let h = 0; h < heads; h++) {
    const a = aLog[h];
    const base = h * headDim;
    for (let k = 0; k < headDim; k++) {
      const idx = base + k;
      const s = fRaw[fOff + idx] + dtBias[idx];
      let logAct: number;
      if (s < -20) {
        logAct = s;
      } else {
        const sp = s > 20 ? s + Math.log1p(Math.exp(-s)) : Math.log1p(Math.exp(s));
        logAct = Math.log(sp);
      }
      const logMag = a + logAct;
      outG[idx] = logMag >= ceiling ? decayFloor : -Math.exp(logMag);
    }
  }
}

function ensureKlmDecodeMirror(
  ctx: KlmCpuContext,
  cache: KlmCpuCache,
  t: number
): void {
  const { cfg, wasm, weights } = ctx;
  const kd = cfg.numKeyValueHeads * cfg.headDim;
  let reallocated = false;

  if (t + 1 > ctx.decodeCap) {
    const targetCap = Math.max(cache.maxLen, t + 1);
    const nextCap =
      targetCap <= 4096
        ? Math.min(targetCap, Math.max(t + 1, ctx.decodeCap * 2, 512))
        : targetCap;
    try {
      wasm.setHeapTop(ctx.decodeBasePtr);
      for (let li = 0; li < cfg.numHiddenLayers; li++) {
        if (weights.blocks[li].isAttention) {
          ctx.decodeAttnKPtrs[li] = wasm.allocBytes(nextCap * kd * 4, 16);
          ctx.decodeAttnVPtrs[li] = wasm.allocBytes(nextCap * kd * 4, 16);
        }
      }
      ctx.decodeCap = nextCap;
      reallocated = true;
    } catch (err) {
      wasm.setHeapTop(ctx.decodeBasePtr);
      ctx.decodeCap = 0;
      ctx.decodeCacheRef = null;
      ctx.decodeNextT = -1;
      const attnLayers = Math.floor(cfg.numHiddenLayers / cfg.attentionEvery);
      const estMiB = Math.round((attnLayers * 2 * nextCap * kd * 4) / (1024 * 1024));
      const detail = err instanceof Error ? err.message : String(err);
      throw new Error(
        `Insufficient browser memory to mirror ${nextCap}-token WASM KV cache (~${estMiB} MiB). Reduce Max Tokens or shorten the prompt. (${detail})`
      );
    }
  }

  const cacheChanged =
    ctx.decodeCacheRef !== cache ||
    ctx.decodeNextT !== t ||
    ctx.decodeDocStart !== cache.docStart;

  if (reallocated || cacheChanged) {
    const f32 = wasm.f32View();
    const copyLen = t * kd;
    for (let li = 0; li < cfg.numHiddenLayers; li++) {
      if (weights.blocks[li].isAttention) {
        if (copyLen > 0) {
          f32.set(cache.attnK[li]!.subarray(0, copyLen), ctx.decodeAttnKPtrs[li] >>> 2);
          f32.set(cache.attnV[li]!.subarray(0, copyLen), ctx.decodeAttnVPtrs[li] >>> 2);
        }
      } else if (cacheChanged) {
        f32.set(cache.gdnState[li]!, ctx.gdnStatePtrs[li] >>> 2);
      }
    }
    ctx.decodeCacheRef = cache;
    ctx.decodeDocStart = cache.docStart;
    ctx.decodeNextT = t;
  }
}

function forwardKlmStepCachedToWasm(
  ctx: KlmCpuContext,
  cache: KlmCpuCache,
  ids: ArrayLike<number>,
  t: number,
  computeLogits: boolean,
  syncJsGdnState: boolean
): void {
  const { cfg, weights, wasm } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const gdnHeadDim = cfg.gdnHeadDim;
  const inner = cfg.gdnHeads * gdnHeadDim;
  const inter = cfg.intermediateSize;
  const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;
  const attnScale = 1.0 / Math.sqrt(hd);
  const kStrideBytes = kd * 4;

  const tokenId = ids[t];
  if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= cfg.vocabSize) {
    throw new Error(`Token ID out of range (${tokenId}) for vocabSize ${cfg.vocabSize}`);
  }
  const isDocStart = t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId);
  if (isDocStart) {
    cache.docStart = t;
  }
  const inDocPos = t - cache.docStart;

  ensureKlmDecodeMirror(ctx, cache, t);
  const f32 = wasm.f32View();

  // Source 0: embedding directly in WASM srcValues + srcNormed
  const src0Idx = ctx.srcValuesPtr >>> 2;
  f32.set(weights.embedTokens.subarray(tokenId * H, (tokenId + 1) * H), src0Idx);
  wasm.rmsnorm(ctx.srcValuesPtr, 0, ctx.srcNormedPtr, H, cfg.rmsNormEps, false);

  // Source 1: N-gram memory directly in WASM srcValues + srcNormed
  const src1ByteOff = H * 4;
  computeKlmNgram(
    ctx,
    tokenId,
    t >= 1 ? ids[t - 1] : 0,
    t >= 2 ? ids[t - 2] : 0,
    f32,
    src0Idx + H
  );
  wasm.rmsnorm(
    ctx.srcValuesPtr + src1ByteOff,
    0,
    ctx.srcNormedPtr + src1ByteOff,
    H,
    cfg.rmsNormEps,
    false
  );

  let nSources = 2;
  let hasVFirst = false;
  const vFirstIdx = ctx.vFirstPtr >>> 2;
  const srcStrideBytes = H * 4;
  const qkvGateOutIdx = ctx.qkvGateOutPtr >>> 2;
  const qkvTotalRows = qd + 2 * kd + H;
  const gdnInIdx = ctx.gdnInputOutPtr >>> 2;
  const gdnTotalRows = 5 * inner + 2 * gdnHeadDim;
  const gdnQConvSub = f32.subarray(ctx.gdnQConvPtr >>> 2, (ctx.gdnQConvPtr >>> 2) + inner);
  const gdnKConvSub = f32.subarray(ctx.gdnKConvPtr >>> 2, (ctx.gdnKConvPtr >>> 2) + inner);
  const gdnVConvSub = f32.subarray(ctx.gdnVConvPtr >>> 2, (ctx.gdnVConvPtr >>> 2) + inner);
  const gdnGSub = f32.subarray(ctx.gdnGPtr >>> 2, (ctx.gdnGPtr >>> 2) + inner);
  const gdnFIdx = ctx.gdnFPtr >>> 2;
  const gdnStateLen = cfg.gdnHeads * gdnHeadDim * gdnHeadDim;
  const tKvFloatOff = t * kd;
  const dsByteOff = cache.docStart * kStrideBytes;
  const winLen = t - cache.docStart + 1;

  for (let li = 0; li < cfg.numHiddenLayers; li++) {
    const block = weights.blocks[li];

    wasm.attnResMix(
      ctx.srcValuesPtr,
      ctx.srcNormedPtr,
      weights.attnResQueriesPtr + 2 * li * H * 4,
      0,
      ctx.partialNormPtr,
      ctx.mixedPtr,
      ctx.resScoresPtr,
      nSources,
      H,
      srcStrideBytes,
      false,
      cfg.rmsNormEps
    );
    wasm.rmsnorm(ctx.mixedPtr, block.mixerNormPtr, ctx.normPtr, H, cfg.rmsNormEps, true);

    if (block.isAttention) {
      wasm.gemv(block.qkvGatePtr, ctx.normPtr, ctx.qkvGateOutPtr, qkvTotalRows, H);

      const qOff = qkvGateOutIdx;
      const kOff = qkvGateOutIdx + qd;
      const vOff = qkvGateOutIdx + qd + kd;

      if (!hasVFirst) {
        f32.copyWithin(vFirstIdx, vOff, vOff + kd);
        hasVFirst = true;
      }

      const mix0 = block.valueMix[0];
      const mix1 = block.valueMix[1];
      const vCache = cache.attnV[li]!;
      const kCache = cache.attnK[li]!;
      const decodeKPtr = ctx.decodeAttnKPtrs[li];
      const decodeVPtr = ctx.decodeAttnVPtrs[li];
      const decodeVIdx = (decodeVPtr >>> 2) + tKvFloatOff;

      for (let i = 0; i < kd; i++) {
        const val = mix0 * f32[vOff + i] + mix1 * f32[vFirstIdx + i];
        vCache[tKvFloatOff + i] = val;
        f32[decodeVIdx + i] = val;
      }

      applyHeadNormAndRope(
        f32,
        qOff,
        block.qNorm,
        cfg.numAttentionHeads,
        hd,
        cfg.rmsNormEps,
        ctx.ropeCos,
        ctx.ropeSin,
        inDocPos
      );
      applyHeadNormAndRope(
        f32,
        kOff,
        block.kNorm,
        cfg.numKeyValueHeads,
        hd,
        cfg.rmsNormEps,
        ctx.ropeCos,
        ctx.ropeSin,
        inDocPos
      );

      const kSub = f32.subarray(kOff, kOff + kd);
      kCache.set(kSub, tKvFloatOff);
      f32.set(kSub, (decodeKPtr >>> 2) + tKvFloatOff);

      for (let head = 0; head < cfg.numAttentionHeads; head++) {
        const hByteOff = head * hd * 4;
        const kvHead = Math.floor(head / kvRatio);
        const kvByteOff = dsByteOff + kvHead * hd * 4;

        const maxScore = wasm.attnQk(
          ctx.qkvGateOutPtr + hByteOff,
          decodeKPtr + kvByteOff,
          kStrideBytes,
          ctx.scoresPtr,
          winLen,
          hd,
          attnScale
        );
        wasm.softmax(ctx.scoresPtr, winLen, maxScore);
        wasm.attnVAcc(
          ctx.scoresPtr,
          decodeVPtr + kvByteOff,
          kStrideBytes,
          ctx.attnOutPtr + hByteOff,
          winLen,
          hd
        );
      }

      wasm.mulSigmoid(ctx.attnOutPtr, ctx.qkvGateOutPtr + (qd + 2 * kd) * 4, 0, false, H);
      wasm.gemv(block.oPtr, ctx.attnOutPtr, ctx.mixerOutPtr, H, H);
    } else {
      wasm.gemv(block.gdnInputPtr, ctx.normPtr, ctx.gdnInputOutPtr, gdnTotalRows, H);
      wasm.gemv(block.f1Ptr, ctx.gdnInputOutPtr + 5 * inner * 4, ctx.gdnFPtr, inner, gdnHeadDim);
      wasm.gemv(
        block.g1Ptr,
        ctx.gdnInputOutPtr + (5 * inner + gdnHeadDim) * 4,
        ctx.gdnGatePtr,
        inner,
        gdnHeadDim
      );

      shortConvStep(f32, gdnInIdx, cache.gdnWinQ[li]!, block.qConv, gdnQConvSub, inner, inDocPos);
      shortConvStep(
        f32,
        gdnInIdx + inner,
        cache.gdnWinK[li]!,
        block.kConv,
        gdnKConvSub,
        inner,
        inDocPos
      );
      shortConvStep(
        f32,
        gdnInIdx + 2 * inner,
        cache.gdnWinV[li]!,
        block.vConv,
        gdnVConvSub,
        inner,
        inDocPos
      );

      computeGdnLogDecayInto(
        f32,
        gdnFIdx,
        block.dtBias,
        block.aLog,
        cfg.decayFloor,
        cfg.gdnHeads,
        gdnHeadDim,
        gdnGSub
      );

      wasm.gdnRecurrence(
        ctx.gdnQConvPtr,
        ctx.gdnKConvPtr,
        ctx.gdnVConvPtr,
        ctx.gdnGPtr,
        ctx.gdnInputOutPtr + 3 * inner * 4,
        ctx.gdnInputOutPtr + 4 * inner * 4,
        ctx.gdnStatePtrs[li],
        ctx.gdnErasePtr,
        ctx.gdnOPtr,
        cfg.gdnHeads,
        gdnHeadDim,
        isDocStart
      );

      if (syncJsGdnState) {
        const sIdx = ctx.gdnStatePtrs[li] >>> 2;
        cache.gdnState[li]!.set(f32.subarray(sIdx, sIdx + gdnStateLen));
      }

      for (let h = 0; h < cfg.gdnHeads; h++) {
        const hPtr = ctx.gdnOPtr + h * gdnHeadDim * 4;
        wasm.rmsnorm(hPtr, block.oNormPtr, hPtr, gdnHeadDim, cfg.gdnNormEps, true);
      }
      wasm.mulSigmoid(ctx.gdnOPtr, ctx.gdnGatePtr, block.g1BiasPtr, true, inner);
      wasm.gemv(block.oPtr, ctx.gdnOPtr, ctx.mixerOutPtr, H, inner);
    }

    // FFN input via AttnRes including partial = mixerOut
    wasm.attnResMix(
      ctx.srcValuesPtr,
      ctx.srcNormedPtr,
      weights.attnResQueriesPtr + (2 * li + 1) * H * 4,
      ctx.mixerOutPtr,
      ctx.partialNormPtr,
      ctx.mixedPtr,
      ctx.resScoresPtr,
      nSources,
      H,
      srcStrideBytes,
      true,
      cfg.rmsNormEps
    );
    wasm.rmsnorm(ctx.mixedPtr, block.ffnNormPtr, ctx.normPtr, H, cfg.rmsNormEps, true);
    wasm.gemv(block.ffnGateUpPtr, ctx.normPtr, ctx.ffnGateUpOutPtr, 2 * inter, H);
    wasm.swiglu(ctx.ffnGateUpOutPtr, ctx.ffnGateUpOutPtr + inter * 4, ctx.ffnActPtr, inter);
    wasm.gemv(block.ffnDownPtr, ctx.ffnActPtr, ctx.normPtr, H, inter);

    const nextSrcByteOff = nSources * srcStrideBytes;
    wasm.vecAdd3(ctx.srcValuesPtr + nextSrcByteOff, ctx.mixerOutPtr, ctx.normPtr, H);
    wasm.rmsnorm(
      ctx.srcValuesPtr + nextSrcByteOff,
      0,
      ctx.srcNormedPtr + nextSrcByteOff,
      H,
      cfg.rmsNormEps,
      false
    );
    nSources++;
  }

  cache.length = t + 1;
  ctx.decodeDocStart = cache.docStart;
  ctx.decodeNextT = t + 1;

  if (!computeLogits) return;

  wasm.attnResMix(
    ctx.srcValuesPtr,
    ctx.srcNormedPtr,
    weights.attnResQueriesPtr + 2 * cfg.numHiddenLayers * H * 4,
    0,
    ctx.partialNormPtr,
    ctx.mixedPtr,
    ctx.resScoresPtr,
    nSources,
    H,
    srcStrideBytes,
    false,
    cfg.rmsNormEps
  );
  wasm.rmsnorm(ctx.mixedPtr, weights.finalNormPtr, ctx.normPtr, H, cfg.rmsNormEps, true);
  wasm.gemv(weights.lmHeadPtr, ctx.normPtr, ctx.yPtr, cfg.vocabSize, H);
}

export function forwardKlmStepCached(
  ctx: KlmCpuContext,
  cache: KlmCpuCache,
  ids: ArrayLike<number>,
  t: number,
  computeLogits: boolean,
  syncJsGdnState = true
): Float32Array {
  forwardKlmStepCachedToWasm(ctx, cache, ids, t, computeLogits, syncJsGdnState);
  if (!computeLogits) return new Float32Array(0);
  const yBase = ctx.yPtr >>> 2;
  const logits = new Float32Array(ctx.cfg.vocabSize);
  logits.set(ctx.wasm.f32View().subarray(yBase, yBase + ctx.cfg.vocabSize));
  return logits;
}

function forwardKlmStepCachedGreedy(
  ctx: KlmCpuContext,
  cache: KlmCpuCache,
  ids: ArrayLike<number>,
  t: number,
  suppressIds?: number[]
): number {
  forwardKlmStepCachedToWasm(ctx, cache, ids, t, true, false);
  if (suppressIds && suppressIds.length > 0) {
    const yBase = ctx.yPtr >>> 2;
    applySuppressedTokensInPlace(
      ctx.wasm.f32View().subarray(yBase, yBase + ctx.cfg.vocabSize),
      suppressIds
    );
  }
  return ctx.wasm.argmax(ctx.yPtr, ctx.cfg.vocabSize);
}

function clearKlmPrefillJsScratch(ctx: KlmCpuContext): void {
  const ps = ctx.prefillScratch;
  ps.cap = 0;
  ps.docStarts = new Int32Array(0);
  ps.inDocPositions = new Int32Array(0);
  ps.allSrcValues = new Float32Array(0);
  ps.allSrcNormed = new Float32Array(0);
  ps.mixedAll = new Float32Array(0);
  ps.normAll = new Float32Array(0);
  ps.mixerOutAll = new Float32Array(0);
  ps.blockSumAll = new Float32Array(0);
  ps.vFirstAll = new Float32Array(0);
  ps.qAttnAll = new Float32Array(0);
  ps.attnGateAll = new Float32Array(0);
  ps.attnOutAll = new Float32Array(0);
  ps.gdnQAll = new Float32Array(0);
  ps.gdnKAll = new Float32Array(0);
  ps.gdnVAll = new Float32Array(0);
  ps.gdnBAll = new Float32Array(0);
  ps.gdnWAll = new Float32Array(0);
  ps.gdnF0All = new Float32Array(0);
  ps.gdnFAll = new Float32Array(0);
  ps.gdnG0All = new Float32Array(0);
  ps.gdnG1All = new Float32Array(0);
  ps.gdnOAll = new Float32Array(0);
  ps.ffnActAll = new Float32Array(0);
  ps.ffnDownAll = new Float32Array(0);
}

function ensureKlmPrefillJsScratch(ctx: KlmCpuContext, nTokens: number) {
  const ps = ctx.prefillScratch;
  if (nTokens <= ps.cap) return ps;
  const { cfg, maxSources } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const gdnHeadDim = cfg.gdnHeadDim;
  const inner = cfg.gdnHeads * gdnHeadDim;
  const inter = cfg.intermediateSize;
  const clamped = Math.min(cfg.maxPositionEmbeddings, nTokens);
  // Above 2048 tokens, grow tightly and release old typed arrays first to avoid 2x heap spikes.
  const nextCap =
    clamped <= 2048
      ? Math.min(cfg.maxPositionEmbeddings, Math.max(clamped, ps.cap * 2, 128))
      : clamped;
  clearKlmPrefillJsScratch(ctx);
  try {
    ps.cap = nextCap;
    ps.docStarts = new Int32Array(nextCap);
    ps.inDocPositions = new Int32Array(nextCap);
    ps.allSrcValues = new Float32Array(maxSources * nextCap * H);
    ps.allSrcNormed = new Float32Array(maxSources * nextCap * H);
    ps.mixedAll = new Float32Array(nextCap * H);
    ps.normAll = new Float32Array(nextCap * H);
    ps.mixerOutAll = new Float32Array(nextCap * H);
    ps.blockSumAll = new Float32Array(nextCap * H);
    ps.vFirstAll = new Float32Array(nextCap * kd);
    ps.qAttnAll = new Float32Array(nextCap * qd);
    ps.attnGateAll = new Float32Array(nextCap * H);
    ps.attnOutAll = new Float32Array(nextCap * qd);
    ps.gdnQAll = new Float32Array(nextCap * inner);
    ps.gdnKAll = new Float32Array(nextCap * inner);
    ps.gdnVAll = new Float32Array(nextCap * inner);
    ps.gdnBAll = new Float32Array(nextCap * inner);
    ps.gdnWAll = new Float32Array(nextCap * inner);
    ps.gdnF0All = new Float32Array(nextCap * gdnHeadDim);
    ps.gdnFAll = new Float32Array(nextCap * inner);
    ps.gdnG0All = new Float32Array(nextCap * gdnHeadDim);
    ps.gdnG1All = new Float32Array(nextCap * inner);
    ps.gdnOAll = new Float32Array(nextCap * inner);
    ps.ffnActAll = new Float32Array(nextCap * inter);
    ps.ffnDownAll = new Float32Array(nextCap * H);
    return ps;
  } catch (err) {
    clearKlmPrefillJsScratch(ctx);
    const floatsPerTok = 2 * maxSources * H + 5 * H + qd + 2 * kd + 8 * inner + 2 * gdnHeadDim + inter;
    const estMiB = Math.round((nextCap * floatsPerTok * 4) / (1024 * 1024));
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(
      `Insufficient browser memory for ${nextCap}-token CPU prefill scratch (~${estMiB} MiB). Shorten the prompt, disable Multi-turn history, or switch to WebGPU. (${detail})`
    );
  }
}

function ensureKlmSwarmJsScratch(ctx: KlmCpuContext, B: number) {
  const ss = ctx.swarmScratch;
  if (B <= ss.cap) return ss;
  const { cfg, maxSources } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const gdnHeadDim = cfg.gdnHeadDim;
  const inner = cfg.gdnHeads * gdnHeadDim;
  const inter = cfg.intermediateSize;
  const qkvTotalRows = qd + 2 * kd + H;
  const gdnTotalRows = 5 * inner + 2 * gdnHeadDim;
  const nextCap = Math.max(B, ss.cap * 2, 8);
  ss.cap = nextCap;
  ss.tPos = new Int32Array(nextCap);
  ss.docStarts = new Int32Array(nextCap);
  ss.inDocPos = new Int32Array(nextCap);
  ss.isDocStartArr = new Uint8Array(nextCap);
  ss.allSrcValues = new Float32Array(maxSources * nextCap * H);
  ss.allSrcNormed = new Float32Array(maxSources * nextCap * H);
  ss.mixedBatch = new Float32Array(nextCap * H);
  ss.normBatch = new Float32Array(nextCap * H);
  ss.mixerOutBatch = new Float32Array(nextCap * H);
  ss.blockSumBatch = new Float32Array(nextCap * H);
  ss.vFirstBatch = new Float32Array(nextCap * kd);
  ss.qkvGateBatch = new Float32Array(nextCap * qkvTotalRows);
  ss.attnOutBatch = new Float32Array(nextCap * qd);
  ss.gdnInputBatch = new Float32Array(nextCap * gdnTotalRows);
  ss.gdnF0Batch = new Float32Array(nextCap * gdnHeadDim);
  ss.gdnFBatch = new Float32Array(nextCap * inner);
  ss.gdnG0Batch = new Float32Array(nextCap * gdnHeadDim);
  ss.gdnG1Batch = new Float32Array(nextCap * inner);
  ss.gdnOBatch = new Float32Array(nextCap * inner);
  ss.ffnActBatch = new Float32Array(nextCap * inter);
  ss.ffnDownBatch = new Float32Array(nextCap * H);
  return ss;
}

/**
 * Batched prefill forward pass for KLM-1.6 using L2-tiled WASM GEMM for linear
 * projections and exact per-token AttnRes + GDN-2 + GQA updates.
 */
export function forwardKlmPrefillBatch(
  ctx: KlmCpuContext,
  cache: KlmCpuCache,
  ids: ArrayLike<number>,
  nTokens: number,
  computeAllLogits: boolean
): { lastLogits: Float32Array; allLogits?: Float32Array[] } {
  const { cfg, weights, scratch, wasm } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const gdnHeadDim = cfg.gdnHeadDim;
  const inner = cfg.gdnHeads * gdnHeadDim;
  const inter = cfg.intermediateSize;
  const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;
  const attnScale = 1.0 / Math.sqrt(hd);
  ensureKlmCpuPrefillScratch(ctx, nTokens);

  const ps = ensureKlmPrefillJsScratch(ctx, nTokens);
  const {
    docStarts,
    inDocPositions,
    allSrcValues,
    allSrcNormed,
    mixedAll,
    normAll,
    mixerOutAll,
    blockSumAll,
    vFirstAll,
    qAttnAll,
    attnGateAll,
    attnOutAll,
    gdnQAll,
    gdnKAll,
    gdnVAll,
    gdnBAll,
    gdnWAll,
    gdnF0All,
    gdnFAll,
    gdnG0All,
    gdnG1All,
    gdnOAll,
    ffnActAll,
    ffnDownAll,
  } = ps;

  let curDocStart = 0;
  for (let t = 0; t < nTokens; t++) {
    if (t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId)) {
      curDocStart = t;
    }
    docStarts[t] = curDocStart;
    inDocPositions[t] = t - curDocStart;
  }
  cache.docStart = curDocStart;

  // Slot 0: embeddings
  for (let t = 0; t < nTokens; t++) {
    const tid = ids[t];
    if (!Number.isInteger(tid) || tid < 0 || tid >= cfg.vocabSize) {
      throw new Error(`Token ID out of range (${tid}) for vocabSize ${cfg.vocabSize}`);
    }
    allSrcValues.set(weights.embedTokens.subarray(tid * H, (tid + 1) * H), t * H);
    rmsnormUnweighted(allSrcValues, t * H, allSrcNormed, t * H, H, cfg.rmsNormEps);
  }

  // Slot 1: NgramMemory
  const s1Base = nTokens * H;
  for (let t = 0; t < nTokens; t++) {
    computeKlmNgram(
      ctx,
      ids[t],
      t >= 1 ? ids[t - 1] : 0,
      t >= 2 ? ids[t - 2] : 0,
      allSrcValues,
      s1Base + t * H
    );
    rmsnormUnweighted(allSrcValues, s1Base + t * H, allSrcNormed, s1Base + t * H, H, cfg.rmsNormEps);
  }

  let hasVFirst = false;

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

  const mixAllTokens = (nSrc: number, queryIdx: number, partialAll: Float32Array | null) => {
    const qOff = queryIdx * H;
    const q = weights.attnResQueries;
    const resL = scratch.resLogits;
    const resW = scratch.resWeights;

    for (let t = 0; t < nTokens; t++) {
      const tH = t * H;
      let maxL = -Infinity;
      for (let s = 0; s < nSrc; s++) {
        const sOff = s * nTokens * H + tH;
        let dot = 0;
        for (let d = 0; d < H; d++) dot += allSrcNormed[sOff + d] * q[qOff + d];
        resL[s] = dot;
        if (dot > maxL) maxL = dot;
      }
      let cnt = nSrc;
      if (partialAll) {
        rmsnormUnweighted(partialAll, tH, scratch.partialNorm, 0, H, cfg.rmsNormEps);
        let dot = 0;
        for (let d = 0; d < H; d++) dot += scratch.partialNorm[d] * q[qOff + d];
        resL[nSrc] = dot;
        if (dot > maxL) maxL = dot;
        cnt++;
      }
      let sumExp = 0;
      for (let s = 0; s < cnt; s++) {
        const e = Math.exp(resL[s] - maxL);
        resW[s] = e;
        sumExp += e;
      }
      const invSum = 1.0 / sumExp;
      mixedAll.fill(0, tH, tH + H);
      for (let s = 0; s < nSrc; s++) {
        const w = resW[s] * invSum;
        const vOff = s * nTokens * H + tH;
        for (let d = 0; d < H; d++) mixedAll[tH + d] += w * allSrcValues[vOff + d];
      }
      if (partialAll) {
        const w = resW[nSrc] * invSum;
        for (let d = 0; d < H; d++) mixedAll[tH + d] += w * partialAll[tH + d];
      }
    }
  };

  const f32 = wasm.f32View();
  const qkvTotalRows = qd + 2 * kd + H;
  const gdnTotalRows = 5 * inner + 2 * gdnHeadDim;
  const gdnQConvSub = f32.subarray(ctx.gdnQConvPtr >>> 2, (ctx.gdnQConvPtr >>> 2) + inner);
  const gdnKConvSub = f32.subarray(ctx.gdnKConvPtr >>> 2, (ctx.gdnKConvPtr >>> 2) + inner);
  const gdnVConvSub = f32.subarray(ctx.gdnVConvPtr >>> 2, (ctx.gdnVConvPtr >>> 2) + inner);
  const gdnGSub = f32.subarray(ctx.gdnGPtr >>> 2, (ctx.gdnGPtr >>> 2) + inner);
  const gdnBIdx = (ctx.gdnInputOutPtr >>> 2) + 3 * inner;
  const gdnWIdx = (ctx.gdnInputOutPtr >>> 2) + 4 * inner;
  const gdnOIdx = ctx.gdnOPtr >>> 2;
  const gdnStateLen = cfg.gdnHeads * gdnHeadDim * gdnHeadDim;
  const twoInter = 2 * inter;

  let nSources = 2;
  for (let li = 0; li < cfg.numHiddenLayers; li++) {
    const block = weights.blocks[li];

    mixAllTokens(nSources, 2 * li, null);
    for (let t = 0; t < nTokens; t++) {
      rmsnormWeighted(mixedAll, t * H, block.mixerNorm, normAll, t * H, H, cfg.rmsNormEps);
    }

    if (block.isAttention) {
      const kCache = cache.attnK[li]!;
      const vCache = cache.attnV[li]!;
      for (let offset = 0; offset < nTokens; offset += PREFILL_CHUNK) {
        const cnt = Math.min(PREFILL_CHUNK, nTokens - offset);
        const view = wasmGemmChunk(
          ctx,
          block.qkvGatePtr,
          normAll.subarray(offset * H, (offset + cnt) * H),
          H,
          qkvTotalRows,
          cnt
        );
        for (let t = 0; t < cnt; t++) {
          const base = t * qkvTotalRows;
          const absT = offset + t;
          qAttnAll.set(view.subarray(base, base + qd), absT * qd);
          kCache.set(view.subarray(base + qd, base + qd + kd), absT * kd);
          vCache.set(view.subarray(base + qd + kd, base + qd + 2 * kd), absT * kd);
          attnGateAll.set(view.subarray(base + qd + 2 * kd, base + qkvTotalRows), absT * H);
        }
      }

      if (!hasVFirst) {
        vFirstAll.set(vCache.subarray(0, nTokens * kd));
        hasVFirst = true;
      }

      const mix0 = block.valueMix[0];
      const mix1 = block.valueMix[1];
      for (let i = 0; i < nTokens * kd; i++) {
        vCache[i] = mix0 * vCache[i] + mix1 * vFirstAll[i];
      }

      for (let t = 0; t < nTokens; t++) {
        applyHeadNormAndRope(
          qAttnAll,
          t * qd,
          block.qNorm,
          cfg.numAttentionHeads,
          hd,
          cfg.rmsNormEps,
          ctx.ropeCos,
          ctx.ropeSin,
          inDocPositions[t]
        );
        applyHeadNormAndRope(
          kCache,
          t * kd,
          block.kNorm,
          cfg.numKeyValueHeads,
          hd,
          cfg.rmsNormEps,
          ctx.ropeCos,
          ctx.ropeSin,
          inDocPositions[t]
        );
      }

      f32.set(qAttnAll.subarray(0, nTokens * qd), ctx.qMatPtr >>> 2);
      f32.set(kCache.subarray(0, nTokens * kd), ctx.kMatPtr >>> 2);
      f32.set(vCache.subarray(0, nTokens * kd), ctx.vMatPtr >>> 2);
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

          const maxScore = wasm.attnQk(
            qTokByteOff + hByteOff,
            ctx.kMatPtr + kvByteOff,
            kStrideBytes,
            ctx.scoresPtr,
            winLen,
            hd,
            attnScale
          );
          wasm.softmax(ctx.scoresPtr, winLen, maxScore);
          wasm.attnVAcc(
            ctx.scoresPtr,
            ctx.vMatPtr + kvByteOff,
            kStrideBytes,
            aTokByteOff + hByteOff,
            winLen,
            hd
          );
        }
      }
      attnOutAll.set(f32.subarray(ctx.attnMatPtr >>> 2, (ctx.attnMatPtr >>> 2) + nTokens * qd));
      for (let i = 0; i < nTokens * H; i++) {
        attnOutAll[i] *= 1.0 / (1.0 + Math.exp(-attnGateAll[i]));
      }
      runChunkGemm(block.oPtr, attnOutAll, mixerOutAll, H, H);
    } else {
      for (let offset = 0; offset < nTokens; offset += PREFILL_CHUNK) {
        const cnt = Math.min(PREFILL_CHUNK, nTokens - offset);
        const view = wasmGemmChunk(
          ctx,
          block.gdnInputPtr,
          normAll.subarray(offset * H, (offset + cnt) * H),
          H,
          gdnTotalRows,
          cnt
        );
        for (let t = 0; t < cnt; t++) {
          const base = t * gdnTotalRows;
          const tIn = (offset + t) * inner;
          const tHd = (offset + t) * gdnHeadDim;
          gdnQAll.set(view.subarray(base, base + inner), tIn);
          gdnKAll.set(view.subarray(base + inner, base + 2 * inner), tIn);
          gdnVAll.set(view.subarray(base + 2 * inner, base + 3 * inner), tIn);
          gdnBAll.set(view.subarray(base + 3 * inner, base + 4 * inner), tIn);
          gdnWAll.set(view.subarray(base + 4 * inner, base + 5 * inner), tIn);
          gdnF0All.set(view.subarray(base + 5 * inner, base + 5 * inner + gdnHeadDim), tHd);
          gdnG0All.set(view.subarray(base + 5 * inner + gdnHeadDim, base + gdnTotalRows), tHd);
        }
      }
      runChunkGemm(block.f1Ptr, gdnF0All, gdnFAll, gdnHeadDim, inner);
      runChunkGemm(block.g1Ptr, gdnG0All, gdnG1All, gdnHeadDim, inner);

      const state = cache.gdnState[li]!;
      const winQ = cache.gdnWinQ[li]!;
      const winK = cache.gdnWinK[li]!;
      const winV = cache.gdnWinV[li]!;
      const statePtr = ctx.gdnStatePtrs[li];
      const stateIdx = statePtr >>> 2;
      f32.set(state, stateIdx);

      for (let t = 0; t < nTokens; t++) {
        const isStart = t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId);
        const pos = inDocPositions[t];
        const tInner = t * inner;

        shortConvStep(gdnQAll, tInner, winQ, block.qConv, gdnQConvSub, inner, pos);
        shortConvStep(gdnKAll, tInner, winK, block.kConv, gdnKConvSub, inner, pos);
        shortConvStep(gdnVAll, tInner, winV, block.vConv, gdnVConvSub, inner, pos);

        computeGdnLogDecayInto(
          gdnFAll,
          tInner,
          block.dtBias,
          block.aLog,
          cfg.decayFloor,
          cfg.gdnHeads,
          gdnHeadDim,
          gdnGSub
        );

        f32.set(gdnBAll.subarray(tInner, tInner + inner), gdnBIdx);
        f32.set(gdnWAll.subarray(tInner, tInner + inner), gdnWIdx);
        wasm.gdnRecurrence(
          ctx.gdnQConvPtr,
          ctx.gdnKConvPtr,
          ctx.gdnVConvPtr,
          ctx.gdnGPtr,
          ctx.gdnInputOutPtr + 3 * inner * 4,
          ctx.gdnInputOutPtr + 4 * inner * 4,
          statePtr,
          ctx.gdnErasePtr,
          ctx.gdnOPtr,
          cfg.gdnHeads,
          gdnHeadDim,
          isStart
        );

        for (let h = 0; h < cfg.gdnHeads; h++) {
          const hPtr = ctx.gdnOPtr + h * gdnHeadDim * 4;
          wasm.rmsnorm(hPtr, block.oNormPtr, hPtr, gdnHeadDim, cfg.gdnNormEps, true);
        }
        f32.set(gdnG1All.subarray(tInner, tInner + inner), ctx.gdnGatePtr >>> 2);
        wasm.mulSigmoid(ctx.gdnOPtr, ctx.gdnGatePtr, block.g1BiasPtr, true, inner);
        gdnOAll.set(f32.subarray(gdnOIdx, gdnOIdx + inner), tInner);
      }
      state.set(f32.subarray(stateIdx, stateIdx + gdnStateLen));
      runChunkGemm(block.oPtr, gdnOAll, mixerOutAll, inner, H);
    }

    // FFN
    mixAllTokens(nSources, 2 * li + 1, mixerOutAll);
    for (let t = 0; t < nTokens; t++) {
      rmsnormWeighted(mixedAll, t * H, block.ffnNorm, normAll, t * H, H, cfg.rmsNormEps);
    }
    for (let offset = 0; offset < nTokens; offset += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, nTokens - offset);
      const guView = wasmGemmChunk(
        ctx,
        block.ffnGateUpPtr,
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
          ffnActAll[mBase + j] = (g / (1.0 + Math.exp(-g))) * u;
        }
      }
    }
    runChunkGemm(block.ffnDownPtr, ffnActAll, ffnDownAll, inter, H);

    const slotBase = nSources * nTokens * H;
    for (let i = 0; i < nTokens * H; i++) {
      blockSumAll[i] = mixerOutAll[i] + ffnDownAll[i];
    }
    allSrcValues.set(blockSumAll.subarray(0, nTokens * H), slotBase);
    for (let t = 0; t < nTokens; t++) {
      rmsnormUnweighted(
        allSrcValues,
        slotBase + t * H,
        allSrcNormed,
        slotBase + t * H,
        H,
        cfg.rmsNormEps
      );
    }
    nSources++;
  }

  cache.length = nTokens;
  ctx.decodeCacheRef = null;
  ctx.decodeNextT = -1;
  mixAllTokens(nSources, 2 * cfg.numHiddenLayers, null);

  if (!computeAllLogits) {
    rmsnormWeighted(mixedAll, (nTokens - 1) * H, weights.finalNorm, scratch.normBuf, 0, H, cfg.rmsNormEps);
    f32.set(scratch.normBuf, ctx.normPtr >>> 2);
    wasm.gemv(weights.lmHeadPtr, ctx.normPtr, ctx.yPtr, cfg.vocabSize, H);
    const yBase = ctx.yPtr >>> 2;
    const lastLogits = new Float32Array(cfg.vocabSize);
    lastLogits.set(f32.subarray(yBase, yBase + cfg.vocabSize));
    return { lastLogits };
  }

  for (let t = 0; t < nTokens; t++) {
    rmsnormWeighted(mixedAll, t * H, weights.finalNorm, normAll, t * H, H, cfg.rmsNormEps);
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

export function forwardKlmUncachedLastLogits(
  ctx: KlmCpuContext,
  ids: ArrayLike<number>
): Float32Array {
  const cache = createKlmCpuCache(ctx.cfg, ids.length);
  return forwardKlmPrefillBatch(ctx, cache, ids, ids.length, false).lastLogits;
}

export function forwardKlmTeacherForcedAll(
  ctx: KlmCpuContext,
  ids: ArrayLike<number>
): Float32Array[] {
  const cache = createKlmCpuCache(ctx.cfg, ids.length);
  return forwardKlmPrefillBatch(ctx, cache, ids, ids.length, true).allLogits!;
}

export async function forwardKlmPrefillBatchAsync(
  ctx: KlmCpuContext,
  cache: KlmCpuCache,
  ids: ArrayLike<number>,
  nTokens: number,
  shouldAbort: () => boolean,
  reuseLogitsOut?: Float32Array
): Promise<{ lastLogits: Float32Array; aborted: boolean }> {
  const { cfg, weights, scratch, wasm } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const gdnHeadDim = cfg.gdnHeadDim;
  const inner = cfg.gdnHeads * gdnHeadDim;
  const inter = cfg.intermediateSize;
  const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;
  const attnScale = 1.0 / Math.sqrt(hd);
  ensureKlmCpuPrefillScratch(ctx, nTokens);

  const ps = ensureKlmPrefillJsScratch(ctx, nTokens);
  const {
    docStarts,
    inDocPositions,
    allSrcValues,
    allSrcNormed,
    mixedAll,
    normAll,
    mixerOutAll,
    blockSumAll,
    vFirstAll,
    qAttnAll,
    attnGateAll,
    attnOutAll,
    gdnQAll,
    gdnKAll,
    gdnVAll,
    gdnBAll,
    gdnWAll,
    gdnF0All,
    gdnFAll,
    gdnG0All,
    gdnG1All,
    gdnOAll,
    ffnActAll,
    ffnDownAll,
  } = ps;

  let curDocStart = 0;
  for (let t = 0; t < nTokens; t++) {
    if (t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId)) {
      curDocStart = t;
    }
    docStarts[t] = curDocStart;
    inDocPositions[t] = t - curDocStart;
  }
  cache.docStart = curDocStart;

  for (let t = 0; t < nTokens; t++) {
    const tid = ids[t];
    if (!Number.isInteger(tid) || tid < 0 || tid >= cfg.vocabSize) {
      throw new Error(`Token ID out of range (${tid}) for vocabSize ${cfg.vocabSize}`);
    }
    allSrcValues.set(weights.embedTokens.subarray(tid * H, (tid + 1) * H), t * H);
    rmsnormUnweighted(allSrcValues, t * H, allSrcNormed, t * H, H, cfg.rmsNormEps);
  }

  const s1Base = nTokens * H;
  for (let t = 0; t < nTokens; t++) {
    computeKlmNgram(
      ctx,
      ids[t],
      t >= 1 ? ids[t - 1] : 0,
      t >= 2 ? ids[t - 2] : 0,
      allSrcValues,
      s1Base + t * H
    );
    rmsnormUnweighted(allSrcValues, s1Base + t * H, allSrcNormed, s1Base + t * H, H, cfg.rmsNormEps);
  }

  let hasVFirst = false;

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

  const mixAllTokens = (nSrc: number, queryIdx: number, partialAll: Float32Array | null) => {
    const qOff = queryIdx * H;
    const q = weights.attnResQueries;
    const resL = scratch.resLogits;
    const resW = scratch.resWeights;

    for (let t = 0; t < nTokens; t++) {
      const tH = t * H;
      let maxL = -Infinity;
      for (let s = 0; s < nSrc; s++) {
        const sOff = s * nTokens * H + tH;
        let dot = 0;
        for (let d = 0; d < H; d++) dot += allSrcNormed[sOff + d] * q[qOff + d];
        resL[s] = dot;
        if (dot > maxL) maxL = dot;
      }
      let cnt = nSrc;
      if (partialAll) {
        rmsnormUnweighted(partialAll, tH, scratch.partialNorm, 0, H, cfg.rmsNormEps);
        let dot = 0;
        for (let d = 0; d < H; d++) dot += scratch.partialNorm[d] * q[qOff + d];
        resL[nSrc] = dot;
        if (dot > maxL) maxL = dot;
        cnt++;
      }
      let sumExp = 0;
      for (let s = 0; s < cnt; s++) {
        const e = Math.exp(resL[s] - maxL);
        resW[s] = e;
        sumExp += e;
      }
      const invSum = 1.0 / sumExp;
      mixedAll.fill(0, tH, tH + H);
      for (let s = 0; s < nSrc; s++) {
        const w = resW[s] * invSum;
        const vOff = s * nTokens * H + tH;
        for (let d = 0; d < H; d++) mixedAll[tH + d] += w * allSrcValues[vOff + d];
      }
      if (partialAll) {
        const w = resW[nSrc] * invSum;
        for (let d = 0; d < H; d++) mixedAll[tH + d] += w * partialAll[tH + d];
      }
    }
  };

  const f32 = wasm.f32View();
  const qkvTotalRows = qd + 2 * kd + H;
  const gdnTotalRows = 5 * inner + 2 * gdnHeadDim;
  const gdnQConvSub = f32.subarray(ctx.gdnQConvPtr >>> 2, (ctx.gdnQConvPtr >>> 2) + inner);
  const gdnKConvSub = f32.subarray(ctx.gdnKConvPtr >>> 2, (ctx.gdnKConvPtr >>> 2) + inner);
  const gdnVConvSub = f32.subarray(ctx.gdnVConvPtr >>> 2, (ctx.gdnVConvPtr >>> 2) + inner);
  const gdnGSub = f32.subarray(ctx.gdnGPtr >>> 2, (ctx.gdnGPtr >>> 2) + inner);
  const gdnBIdx = (ctx.gdnInputOutPtr >>> 2) + 3 * inner;
  const gdnWIdx = (ctx.gdnInputOutPtr >>> 2) + 4 * inner;
  const gdnOIdx = ctx.gdnOPtr >>> 2;
  const gdnStateLen = cfg.gdnHeads * gdnHeadDim * gdnHeadDim;
  const twoInter = 2 * inter;

  let nSources = 2;
  for (let li = 0; li < cfg.numHiddenLayers; li++) {
    if (shouldAbort()) {
      return { lastLogits: new Float32Array(0), aborted: true };
    }
    const block = weights.blocks[li];

    mixAllTokens(nSources, 2 * li, null);
    for (let t = 0; t < nTokens; t++) {
      rmsnormWeighted(mixedAll, t * H, block.mixerNorm, normAll, t * H, H, cfg.rmsNormEps);
    }

    if (block.isAttention) {
      const kCache = cache.attnK[li]!;
      const vCache = cache.attnV[li]!;
      for (let offset = 0; offset < nTokens; offset += PREFILL_CHUNK) {
        const cnt = Math.min(PREFILL_CHUNK, nTokens - offset);
        const view = wasmGemmChunk(
          ctx,
          block.qkvGatePtr,
          normAll.subarray(offset * H, (offset + cnt) * H),
          H,
          qkvTotalRows,
          cnt
        );
        for (let t = 0; t < cnt; t++) {
          const base = t * qkvTotalRows;
          const absT = offset + t;
          qAttnAll.set(view.subarray(base, base + qd), absT * qd);
          kCache.set(view.subarray(base + qd, base + qd + kd), absT * kd);
          vCache.set(view.subarray(base + qd + kd, base + qd + 2 * kd), absT * kd);
          attnGateAll.set(view.subarray(base + qd + 2 * kd, base + qkvTotalRows), absT * H);
        }
      }

      if (!hasVFirst) {
        vFirstAll.set(vCache.subarray(0, nTokens * kd));
        hasVFirst = true;
      }

      const mix0 = block.valueMix[0];
      const mix1 = block.valueMix[1];
      for (let i = 0; i < nTokens * kd; i++) {
        vCache[i] = mix0 * vCache[i] + mix1 * vFirstAll[i];
      }

      for (let t = 0; t < nTokens; t++) {
        applyHeadNormAndRope(
          qAttnAll,
          t * qd,
          block.qNorm,
          cfg.numAttentionHeads,
          hd,
          cfg.rmsNormEps,
          ctx.ropeCos,
          ctx.ropeSin,
          inDocPositions[t]
        );
        applyHeadNormAndRope(
          kCache,
          t * kd,
          block.kNorm,
          cfg.numKeyValueHeads,
          hd,
          cfg.rmsNormEps,
          ctx.ropeCos,
          ctx.ropeSin,
          inDocPositions[t]
        );
      }

      f32.set(qAttnAll.subarray(0, nTokens * qd), ctx.qMatPtr >>> 2);
      f32.set(kCache.subarray(0, nTokens * kd), ctx.kMatPtr >>> 2);
      f32.set(vCache.subarray(0, nTokens * kd), ctx.vMatPtr >>> 2);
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

          const maxScore = wasm.attnQk(
            qTokByteOff + hByteOff,
            ctx.kMatPtr + kvByteOff,
            kStrideBytes,
            ctx.scoresPtr,
            winLen,
            hd,
            attnScale
          );
          wasm.softmax(ctx.scoresPtr, winLen, maxScore);
          wasm.attnVAcc(
            ctx.scoresPtr,
            ctx.vMatPtr + kvByteOff,
            kStrideBytes,
            aTokByteOff + hByteOff,
            winLen,
            hd
          );
        }
      }
      attnOutAll.set(f32.subarray(ctx.attnMatPtr >>> 2, (ctx.attnMatPtr >>> 2) + nTokens * qd));
      for (let i = 0; i < nTokens * H; i++) {
        attnOutAll[i] *= 1.0 / (1.0 + Math.exp(-attnGateAll[i]));
      }
      runChunkGemm(block.oPtr, attnOutAll, mixerOutAll, H, H);
    } else {
      for (let offset = 0; offset < nTokens; offset += PREFILL_CHUNK) {
        const cnt = Math.min(PREFILL_CHUNK, nTokens - offset);
        const view = wasmGemmChunk(
          ctx,
          block.gdnInputPtr,
          normAll.subarray(offset * H, (offset + cnt) * H),
          H,
          gdnTotalRows,
          cnt
        );
        for (let t = 0; t < cnt; t++) {
          const base = t * gdnTotalRows;
          const tIn = (offset + t) * inner;
          const tHd = (offset + t) * gdnHeadDim;
          gdnQAll.set(view.subarray(base, base + inner), tIn);
          gdnKAll.set(view.subarray(base + inner, base + 2 * inner), tIn);
          gdnVAll.set(view.subarray(base + 2 * inner, base + 3 * inner), tIn);
          gdnBAll.set(view.subarray(base + 3 * inner, base + 4 * inner), tIn);
          gdnWAll.set(view.subarray(base + 4 * inner, base + 5 * inner), tIn);
          gdnF0All.set(view.subarray(base + 5 * inner, base + 5 * inner + gdnHeadDim), tHd);
          gdnG0All.set(view.subarray(base + 5 * inner + gdnHeadDim, base + gdnTotalRows), tHd);
        }
      }
      runChunkGemm(block.f1Ptr, gdnF0All, gdnFAll, gdnHeadDim, inner);
      runChunkGemm(block.g1Ptr, gdnG0All, gdnG1All, gdnHeadDim, inner);

      const state = cache.gdnState[li]!;
      const winQ = cache.gdnWinQ[li]!;
      const winK = cache.gdnWinK[li]!;
      const winV = cache.gdnWinV[li]!;
      const statePtr = ctx.gdnStatePtrs[li];
      const stateIdx = statePtr >>> 2;
      f32.set(state, stateIdx);

      for (let t = 0; t < nTokens; t++) {
        const isStart = t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId);
        const pos = inDocPositions[t];
        const tInner = t * inner;

        shortConvStep(gdnQAll, tInner, winQ, block.qConv, gdnQConvSub, inner, pos);
        shortConvStep(gdnKAll, tInner, winK, block.kConv, gdnKConvSub, inner, pos);
        shortConvStep(gdnVAll, tInner, winV, block.vConv, gdnVConvSub, inner, pos);

        computeGdnLogDecayInto(
          gdnFAll,
          tInner,
          block.dtBias,
          block.aLog,
          cfg.decayFloor,
          cfg.gdnHeads,
          gdnHeadDim,
          gdnGSub
        );

        f32.set(gdnBAll.subarray(tInner, tInner + inner), gdnBIdx);
        f32.set(gdnWAll.subarray(tInner, tInner + inner), gdnWIdx);
        wasm.gdnRecurrence(
          ctx.gdnQConvPtr,
          ctx.gdnKConvPtr,
          ctx.gdnVConvPtr,
          ctx.gdnGPtr,
          ctx.gdnInputOutPtr + 3 * inner * 4,
          ctx.gdnInputOutPtr + 4 * inner * 4,
          statePtr,
          ctx.gdnErasePtr,
          ctx.gdnOPtr,
          cfg.gdnHeads,
          gdnHeadDim,
          isStart
        );

        for (let h = 0; h < cfg.gdnHeads; h++) {
          const hPtr = ctx.gdnOPtr + h * gdnHeadDim * 4;
          wasm.rmsnorm(hPtr, block.oNormPtr, hPtr, gdnHeadDim, cfg.gdnNormEps, true);
        }
        f32.set(gdnG1All.subarray(tInner, tInner + inner), ctx.gdnGatePtr >>> 2);
        wasm.mulSigmoid(ctx.gdnOPtr, ctx.gdnGatePtr, block.g1BiasPtr, true, inner);
        gdnOAll.set(f32.subarray(gdnOIdx, gdnOIdx + inner), tInner);
      }
      state.set(f32.subarray(stateIdx, stateIdx + gdnStateLen));
      runChunkGemm(block.oPtr, gdnOAll, mixerOutAll, inner, H);
    }

    mixAllTokens(nSources, 2 * li + 1, mixerOutAll);
    for (let t = 0; t < nTokens; t++) {
      rmsnormWeighted(mixedAll, t * H, block.ffnNorm, normAll, t * H, H, cfg.rmsNormEps);
    }
    for (let offset = 0; offset < nTokens; offset += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, nTokens - offset);
      const guView = wasmGemmChunk(
        ctx,
        block.ffnGateUpPtr,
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
          ffnActAll[mBase + j] = (g / (1.0 + Math.exp(-g))) * u;
        }
      }
    }
    runChunkGemm(block.ffnDownPtr, ffnActAll, ffnDownAll, inter, H);

    const slotBase = nSources * nTokens * H;
    for (let i = 0; i < nTokens * H; i++) {
      blockSumAll[i] = mixerOutAll[i] + ffnDownAll[i];
    }
    allSrcValues.set(blockSumAll.subarray(0, nTokens * H), slotBase);
    for (let t = 0; t < nTokens; t++) {
      rmsnormUnweighted(
        allSrcValues,
        slotBase + t * H,
        allSrcNormed,
        slotBase + t * H,
        H,
        cfg.rmsNormEps
      );
    }
    nSources++;

    if (nTokens >= 48 && (li & 3) === 3) {
      await new Promise((r) => setTimeout(r, 0));
      if (shouldAbort()) {
        return { lastLogits: new Float32Array(0), aborted: true };
      }
    }
  }

  cache.length = nTokens;
  ctx.decodeCacheRef = null;
  ctx.decodeNextT = -1;
  mixAllTokens(nSources, 2 * cfg.numHiddenLayers, null);
  rmsnormWeighted(mixedAll, (nTokens - 1) * H, weights.finalNorm, scratch.normBuf, 0, H, cfg.rmsNormEps);
  f32.set(scratch.normBuf, ctx.normPtr >>> 2);
  wasm.gemv(weights.lmHeadPtr, ctx.normPtr, ctx.yPtr, cfg.vocabSize, H);
  const yBase = ctx.yPtr >>> 2;
  const lastLogits = reuseLogitsOut ?? new Float32Array(cfg.vocabSize);
  lastLogits.set(f32.subarray(yBase, yBase + cfg.vocabSize));
  return { lastLogits, aborted: false };
}

export class KlmCpuEngine implements InferenceEngine {
  private ctx: KlmCpuContext | null = null;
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
    private readonly manifest: ModelManifest = KLM_1_6_MANIFEST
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
      const cfg = this.manifest.architecture;
      if (cfg.modelType !== 'klm') {
        throw new Error(`Invalid architecture config for KlmCpuEngine: ${cfg.modelType}`);
      }
      this.ctx = await loadKlmCpuContext(
        sf,
        cfg,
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

  public getContext(): KlmCpuContext {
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
    const suppressIds =
      req.suppressTokenIds && req.suppressTokenIds.length > 0
        ? req.suppressTokenIds
        : this.manifest.suppressedTokenIds;
    const maxTotal = Math.min(cfg.maxPositionEmbeddings, req.promptIds.length + req.maxNewTokens);
    const maxNew = Math.max(0, maxTotal - req.promptIds.length);
    const ids = [...req.promptIds];
    const generatedIds: number[] = [];
    const matcher = new StopStringMatcher(req.stopStrings);
    const streamDec = this.tokenizer.createStreamingDecoder({ skipSpecialTokens: false });
    const cache = createKlmCpuCache(cfg, maxTotal);

    let finishReason: GenerationResult['finishReason'] = 'length';
    let stopReasonDetail: string | undefined;
    let rawText = '';
    let emittedClean = '';

    try {
      let lastLogits: Float32Array = new Float32Array(0);
      if (this.aborted) {
        finishReason = 'abort';
      } else {
        const prefillRes = await forwardKlmPrefillBatchAsync(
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
      const randomFn =
        req.seed != null && Number.isFinite(req.seed)
          ? createSeededRandom(req.seed)
          : Math.random;

      const hasRepPenalty = (req.repetitionPenalty ?? 1.0) > 1.0;
      const isGreedy =
        req.doSample === false || req.temperature <= 0 || !Number.isFinite(req.temperature);
      const fastGreedy = isGreedy && !hasRepPenalty;
      let precomputedGreedyId: number | null = null;

      for (let step = 0; step < maxNew && !this.aborted && finishReason !== 'abort'; step++) {
        let nextId: number;
        if (precomputedGreedyId !== null) {
          nextId = precomputedGreedyId;
          precomputedGreedyId = null;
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

        if (step === 0) ttftMs = performance.now() - tStart;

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
        if (delta) rawText += delta;

        const matchRes = matcher.push(delta);
        if (matchRes.emit) emittedClean += matchRes.emit;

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
          precomputedGreedyId = forwardKlmStepCachedGreedy(
            this.ctx,
            cache,
            ids,
            ids.length - 1,
            suppressIds
          );
        } else {
          lastLogits = forwardKlmStepCached(this.ctx, cache, ids, ids.length - 1, true, false);
        }
      }

      if (this.aborted) finishReason = 'abort';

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

      interface KlmSwarmSlot {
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
        cache: KlmCpuCache;
        fastGreedy: boolean;
        greedyNextId: number;
        lastLogits: Float32Array;
        randomFn: () => number;
      }

      const slots: KlmSwarmSlot[] = new Array(req.candidates.length);
      for (const grp of groups.values()) {
        if (this.aborted) break;
        const baseCache = createKlmCpuCache(cfg, grp.maxTotal);
        const prefill = await forwardKlmPrefillBatchAsync(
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
              : cloneKlmCpuCache(baseCache, cfg, grp.maxTotal);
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
      const decodeSlots: KlmSwarmSlot[] = [];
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
            onlySlot.greedyNextId = forwardKlmStepCachedGreedy(
              this.ctx,
              onlySlot.cache,
              onlySlot.ids,
              onlySlot.ids.length - 1,
              defaultSuppress
            );
          } else {
            onlySlot.lastLogits = forwardKlmStepCached(
              this.ctx,
              onlySlot.cache,
              onlySlot.ids,
              onlySlot.ids.length - 1,
              true,
              false
            );
          }
        } else if (decodeSlots.length > 1) {
          let anyGreedy = false;
          for (let i = 0; i < decodeSlots.length; i++) {
            const g = decodeSlots[i].fastGreedy ? 1 : 0;
            greedyMask[i] = g;
            if (g) anyGreedy = true;
          }
          forwardSwarmStepBatchKlm(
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
    const cache = createKlmCpuCache(cfg, clampedIds.length);
    const prefillRes = await forwardKlmPrefillBatchAsync(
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
    const { lastLogits } = prefillRes;
    const temp = Math.max(0.05, req.temperature ?? 1.0);
    const rawVals = req.optionTokenIds.map((id) => (lastLogits[id] ?? -1e9) / temp);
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

export interface KlmSwarmBatchSlot {
  ids: number[];
  cache: KlmCpuCache;
  lastLogits: Float32Array;
}

export interface KlmSwarmStepOptions {
  greedyMask?: Uint8Array;
  greedyOut?: Int32Array;
  suppressTokenIds?: number[];
}

export function forwardSwarmStepBatchKlm(
  ctx: KlmCpuContext,
  slots: KlmSwarmBatchSlot[],
  options?: KlmSwarmStepOptions
): void {
  const { cfg, weights, scratch, wasm } = ctx;
  const B = slots.length;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const gdnHeadDim = cfg.gdnHeadDim;
  const inner = cfg.gdnHeads * gdnHeadDim;
  const inter = cfg.intermediateSize;
  const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;
  const attnScale = 1.0 / Math.sqrt(hd);

  ctx.decodeCacheRef = null;
  ctx.decodeNextT = -1;

  const ss = ensureKlmSwarmJsScratch(ctx, B);
  const {
    tPos,
    docStarts,
    inDocPos,
    isDocStartArr,
    allSrcValues,
    allSrcNormed,
    mixedBatch,
    normBatch,
    mixerOutBatch,
    blockSumBatch,
    vFirstBatch,
    qkvGateBatch,
    attnOutBatch,
    gdnInputBatch,
    gdnF0Batch,
    gdnFBatch,
    gdnG0Batch,
    gdnG1Batch,
    gdnOBatch,
    ffnActBatch,
    ffnDownBatch,
  } = ss;
  let maxWinLen = 1;

  for (let b = 0; b < B; b++) {
    const slot = slots[b];
    const t = slot.ids.length - 1;
    const tokenId = slot.ids[t];
    if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= cfg.vocabSize) {
      throw new Error(`Token ID out of range (${tokenId}) for vocabSize ${cfg.vocabSize}`);
    }
    const isStart = t === 0 || (cfg.eosResetsContext && slot.ids[t - 1] === cfg.eosTokenId);
    if (isStart) {
      slot.cache.docStart = t;
    }
    tPos[b] = t;
    docStarts[b] = slot.cache.docStart;
    inDocPos[b] = t - slot.cache.docStart;
    isDocStartArr[b] = isStart ? 1 : 0;
    const wLen = t - slot.cache.docStart + 1;
    if (wLen > maxWinLen) maxWinLen = wLen;
  }

  ensureKlmCpuPrefillScratch(ctx, maxWinLen);

  for (let b = 0; b < B; b++) {
    const slot = slots[b];
    const t = tPos[b];
    const tid = slot.ids[t];
    allSrcValues.set(weights.embedTokens.subarray(tid * H, (tid + 1) * H), b * H);
    rmsnormUnweighted(allSrcValues, b * H, allSrcNormed, b * H, H, cfg.rmsNormEps);

    const s1Off = B * H + b * H;
    computeKlmNgram(
      ctx,
      tid,
      t >= 1 ? slot.ids[t - 1] : 0,
      t >= 2 ? slot.ids[t - 2] : 0,
      allSrcValues,
      s1Off
    );
    rmsnormUnweighted(allSrcValues, s1Off, allSrcNormed, s1Off, H, cfg.rmsNormEps);
  }

  let hasVFirst = false;
  const qkvTotalRows = qd + 2 * kd + H;
  const gdnTotalRows = 5 * inner + 2 * gdnHeadDim;

  const runChunkGemmB = (
    wPtr: number,
    src: Float32Array,
    dst: Float32Array,
    inDim: number,
    outDim: number
  ) => {
    for (let off = 0; off < B; off += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, B - off);
      const outView = wasmGemmChunk(
        ctx,
        wPtr,
        src.subarray(off * inDim, (off + cnt) * inDim),
        inDim,
        outDim,
        cnt
      );
      dst.set(outView, off * outDim);
    }
  };

  const mixAllBatch = (nSrc: number, queryIdx: number, partialBatch: Float32Array | null) => {
    const qOff = queryIdx * H;
    const q = weights.attnResQueries;
    const resL = scratch.resLogits;
    const resW = scratch.resWeights;

    for (let b = 0; b < B; b++) {
      const bH = b * H;
      let maxL = -Infinity;
      for (let s = 0; s < nSrc; s++) {
        const sOff = s * B * H + bH;
        let dot = 0;
        for (let d = 0; d < H; d++) dot += allSrcNormed[sOff + d] * q[qOff + d];
        resL[s] = dot;
        if (dot > maxL) maxL = dot;
      }
      let cnt = nSrc;
      if (partialBatch) {
        rmsnormUnweighted(partialBatch, bH, scratch.partialNorm, 0, H, cfg.rmsNormEps);
        let dot = 0;
        for (let d = 0; d < H; d++) dot += scratch.partialNorm[d] * q[qOff + d];
        resL[nSrc] = dot;
        if (dot > maxL) maxL = dot;
        cnt++;
      }
      let sumExp = 0;
      for (let s = 0; s < cnt; s++) {
        const e = Math.exp(resL[s] - maxL);
        resW[s] = e;
        sumExp += e;
      }
      const invSum = 1.0 / sumExp;
      mixedBatch.fill(0, bH, bH + H);
      for (let s = 0; s < nSrc; s++) {
        const w = resW[s] * invSum;
        const vOff = s * B * H + bH;
        for (let d = 0; d < H; d++) mixedBatch[bH + d] += w * allSrcValues[vOff + d];
      }
      if (partialBatch) {
        const w = resW[nSrc] * invSum;
        for (let d = 0; d < H; d++) mixedBatch[bH + d] += w * partialBatch[bH + d];
      }
    }
  };

  const f32 = wasm.f32View();
  const kMatIdx = ctx.kMatPtr >>> 2;
  const vMatIdx = ctx.vMatPtr >>> 2;
  const kStrideBytes = kd * 4;
  const qStepIdx = ctx.qkvGateOutPtr >>> 2;
  const aStepIdx = ctx.attnOutPtr >>> 2;
  const gdnQConvSub = f32.subarray(ctx.gdnQConvPtr >>> 2, (ctx.gdnQConvPtr >>> 2) + inner);
  const gdnKConvSub = f32.subarray(ctx.gdnKConvPtr >>> 2, (ctx.gdnKConvPtr >>> 2) + inner);
  const gdnVConvSub = f32.subarray(ctx.gdnVConvPtr >>> 2, (ctx.gdnVConvPtr >>> 2) + inner);
  const gdnGSub = f32.subarray(ctx.gdnGPtr >>> 2, (ctx.gdnGPtr >>> 2) + inner);
  const gdnBIdx = (ctx.gdnInputOutPtr >>> 2) + 3 * inner;
  const gdnWIdx = (ctx.gdnInputOutPtr >>> 2) + 4 * inner;
  const gdnOIdx = ctx.gdnOPtr >>> 2;
  const gdnStateLen = cfg.gdnHeads * gdnHeadDim * gdnHeadDim;
  const twoInter = 2 * inter;

  let nSources = 2;
  for (let li = 0; li < cfg.numHiddenLayers; li++) {
    const block = weights.blocks[li];

    mixAllBatch(nSources, 2 * li, null);
    for (let b = 0; b < B; b++) {
      rmsnormWeighted(mixedBatch, b * H, block.mixerNorm, normBatch, b * H, H, cfg.rmsNormEps);
    }

    if (block.isAttention) {
      runChunkGemmB(block.qkvGatePtr, normBatch, qkvGateBatch, H, qkvTotalRows);

      const mix0 = block.valueMix[0];
      const mix1 = block.valueMix[1];

      for (let b = 0; b < B; b++) {
        const base = b * qkvTotalRows;
        const kOff = base + qd;
        const vOff = base + qd + kd;
        const gOff = base + qd + 2 * kd;
        const vfOff = b * kd;
        if (!hasVFirst) {
          vFirstBatch.set(qkvGateBatch.subarray(vOff, vOff + kd), vfOff);
        }

        const slot = slots[b];
        const t = tPos[b];
        const ds = docStarts[b];
        const pos = inDocPos[b];
        const kCache = slot.cache.attnK[li]!;
        const vCache = slot.cache.attnV[li]!;
        const kvDst = t * kd;

        for (let i = 0; i < kd; i++) {
          vCache[kvDst + i] = mix0 * qkvGateBatch[vOff + i] + mix1 * vFirstBatch[vfOff + i];
        }

        applyHeadNormAndRope(
          qkvGateBatch,
          base,
          block.qNorm,
          cfg.numAttentionHeads,
          hd,
          cfg.rmsNormEps,
          ctx.ropeCos,
          ctx.ropeSin,
          pos
        );
        applyHeadNormAndRope(
          qkvGateBatch,
          kOff,
          block.kNorm,
          cfg.numKeyValueHeads,
          hd,
          cfg.rmsNormEps,
          ctx.ropeCos,
          ctx.ropeSin,
          pos
        );
        kCache.set(qkvGateBatch.subarray(kOff, kOff + kd), kvDst);

        f32.set(qkvGateBatch.subarray(base, base + qd), qStepIdx);
        const kvStart = ds * kd;
        const kvEnd = (t + 1) * kd;
        f32.set(kCache.subarray(kvStart, kvEnd), kMatIdx);
        f32.set(vCache.subarray(kvStart, kvEnd), vMatIdx);

        const winLen = t - ds + 1;
        for (let head = 0; head < cfg.numAttentionHeads; head++) {
          const hByteOff = head * hd * 4;
          const kvHead = Math.floor(head / kvRatio);
          const kvByteOff = kvHead * hd * 4;

          const maxScore = wasm.attnQk(
            ctx.qkvGateOutPtr + hByteOff,
            ctx.kMatPtr + kvByteOff,
            kStrideBytes,
            ctx.scoresPtr,
            winLen,
            hd,
            attnScale
          );
          wasm.softmax(ctx.scoresPtr, winLen, maxScore);
          wasm.attnVAcc(
            ctx.scoresPtr,
            ctx.vMatPtr + kvByteOff,
            kStrideBytes,
            ctx.attnOutPtr + hByteOff,
            winLen,
            hd
          );
        }

        const outBase = b * qd;
        for (let d = 0; d < H; d++) {
          const g = 1.0 / (1.0 + Math.exp(-qkvGateBatch[gOff + d]));
          attnOutBatch[outBase + d] = f32[aStepIdx + d] * g;
        }
      }
      hasVFirst = true;
      runChunkGemmB(block.oPtr, attnOutBatch, mixerOutBatch, H, H);
    } else {
      runChunkGemmB(block.gdnInputPtr, normBatch, gdnInputBatch, H, gdnTotalRows);
      for (let b = 0; b < B; b++) {
        const base = b * gdnTotalRows;
        gdnF0Batch.set(
          gdnInputBatch.subarray(base + 5 * inner, base + 5 * inner + gdnHeadDim),
          b * gdnHeadDim
        );
        gdnG0Batch.set(
          gdnInputBatch.subarray(base + 5 * inner + gdnHeadDim, base + gdnTotalRows),
          b * gdnHeadDim
        );
      }
      runChunkGemmB(block.f1Ptr, gdnF0Batch, gdnFBatch, gdnHeadDim, inner);
      runChunkGemmB(block.g1Ptr, gdnG0Batch, gdnG1Batch, gdnHeadDim, inner);

      const statePtr = ctx.gdnStatePtrs[li];
      const stateIdx = statePtr >>> 2;

      for (let b = 0; b < B; b++) {
        const slot = slots[b];
        const base = b * gdnTotalRows;
        const pos = inDocPos[b];
        const winQ = slot.cache.gdnWinQ[li]!;
        const winK = slot.cache.gdnWinK[li]!;
        const winV = slot.cache.gdnWinV[li]!;
        const state = slot.cache.gdnState[li]!;

        shortConvStep(gdnInputBatch, base, winQ, block.qConv, gdnQConvSub, inner, pos);
        shortConvStep(gdnInputBatch, base + inner, winK, block.kConv, gdnKConvSub, inner, pos);
        shortConvStep(gdnInputBatch, base + 2 * inner, winV, block.vConv, gdnVConvSub, inner, pos);

        computeGdnLogDecayInto(
          gdnFBatch,
          b * inner,
          block.dtBias,
          block.aLog,
          cfg.decayFloor,
          cfg.gdnHeads,
          gdnHeadDim,
          gdnGSub
        );

        f32.set(gdnInputBatch.subarray(base + 3 * inner, base + 4 * inner), gdnBIdx);
        f32.set(gdnInputBatch.subarray(base + 4 * inner, base + 5 * inner), gdnWIdx);
        f32.set(state, stateIdx);
        wasm.gdnRecurrence(
          ctx.gdnQConvPtr,
          ctx.gdnKConvPtr,
          ctx.gdnVConvPtr,
          ctx.gdnGPtr,
          ctx.gdnInputOutPtr + 3 * inner * 4,
          ctx.gdnInputOutPtr + 4 * inner * 4,
          statePtr,
          ctx.gdnErasePtr,
          ctx.gdnOPtr,
          cfg.gdnHeads,
          gdnHeadDim,
          isDocStartArr[b] === 1
        );
        state.set(f32.subarray(stateIdx, stateIdx + gdnStateLen));

        for (let h = 0; h < cfg.gdnHeads; h++) {
          const hPtr = ctx.gdnOPtr + h * gdnHeadDim * 4;
          wasm.rmsnorm(hPtr, block.oNormPtr, hPtr, gdnHeadDim, cfg.gdnNormEps, true);
        }
        f32.set(gdnG1Batch.subarray(b * inner, (b + 1) * inner), ctx.gdnGatePtr >>> 2);
        wasm.mulSigmoid(ctx.gdnOPtr, ctx.gdnGatePtr, block.g1BiasPtr, true, inner);
        gdnOBatch.set(f32.subarray(gdnOIdx, gdnOIdx + inner), b * inner);
      }
      runChunkGemmB(block.oPtr, gdnOBatch, mixerOutBatch, inner, H);
    }

    mixAllBatch(nSources, 2 * li + 1, mixerOutBatch);
    for (let b = 0; b < B; b++) {
      rmsnormWeighted(mixedBatch, b * H, block.ffnNorm, normBatch, b * H, H, cfg.rmsNormEps);
    }
    for (let off = 0; off < B; off += PREFILL_CHUNK) {
      const cnt = Math.min(PREFILL_CHUNK, B - off);
      const guView = wasmGemmChunk(
        ctx,
        block.ffnGateUpPtr,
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
          ffnActBatch[mBase + j] = (g / (1.0 + Math.exp(-g))) * u;
        }
      }
    }
    runChunkGemmB(block.ffnDownPtr, ffnActBatch, ffnDownBatch, inter, H);

    const slotBase = nSources * B * H;
    for (let i = 0; i < B * H; i++) {
      blockSumBatch[i] = mixerOutBatch[i] + ffnDownBatch[i];
    }
    allSrcValues.set(blockSumBatch.subarray(0, B * H), slotBase);
    for (let b = 0; b < B; b++) {
      rmsnormUnweighted(
        allSrcValues,
        slotBase + b * H,
        allSrcNormed,
        slotBase + b * H,
        H,
        cfg.rmsNormEps
      );
    }
    nSources++;
  }

  mixAllBatch(nSources, 2 * cfg.numHiddenLayers, null);
  for (let b = 0; b < B; b++) {
    slots[b].cache.length = tPos[b] + 1;
    rmsnormWeighted(mixedBatch, b * H, weights.finalNorm, normBatch, b * H, H, cfg.rmsNormEps);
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
