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
  ffnNorm: Float32Array;
  qPtr: number; // [qd, H]
  kPtr: number; // [kd, H]
  vPtr: number; // [kd, H]
  gatePtr: number; // [H, H]
  oPtr: number; // [H, H]
  qNorm: Float32Array; // [headDim]
  kNorm: Float32Array; // [headDim]
  valueMix: Float32Array; // [2]
  ffnGatePtr: number; // [inter, H]
  ffnUpPtr: number; // [inter, H]
  ffnDownPtr: number; // [H, inter]
}

interface KlmGdnBlockWeights {
  isAttention: false;
  mixerNorm: Float32Array;
  ffnNorm: Float32Array;
  qPtr: number; // [inner, H]
  kPtr: number; // [inner, H]
  vPtr: number; // [inner, H]
  bPtr: number; // [inner, H]
  wPtr: number; // [inner, H]
  f0Ptr: number; // [gdnHeadDim, H]
  f1Ptr: number; // [inner, gdnHeadDim]
  g0Ptr: number; // [gdnHeadDim, H]
  g1Ptr: number; // [inner, gdnHeadDim]
  g1Bias: Float32Array; // [inner]
  qConv: Float32Array; // [inner, 4]
  kConv: Float32Array; // [inner, 4]
  vConv: Float32Array; // [inner, 4]
  aLog: Float32Array; // [gdnHeads]
  dtBias: Float32Array; // [inner]
  oNorm: Float32Array; // [gdnHeadDim]
  oPtr: number; // [H, inner]
  ffnGatePtr: number; // [inter, H]
  ffnUpPtr: number; // [inter, H]
  ffnDownPtr: number; // [H, inter]
}

type KlmBlockWeights = KlmAttentionBlockWeights | KlmGdnBlockWeights;

interface KlmCpuWeights {
  embedTokens: Float32Array; // [vocabSize, H]
  lmHeadPtr: number; // WASM [vocabSize, H]
  finalNorm: Float32Array; // [H]
  attnResQueries: Float32Array; // [2 * L + 1, H] pre-multiplied query * norm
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

function wasmGemv(
  ctx: KlmCpuContext,
  wPtr: number,
  input: Float32Array,
  inOff: number,
  inDim: number,
  outDim: number
): Float32Array {
  const f32 = ctx.wasm.f32View();
  f32.set(input.subarray(inOff, inOff + inDim), ctx.xPtr >>> 2);
  ctx.wasm.gemv(wPtr, ctx.xPtr, ctx.yPtr, outDim, inDim);
  const yBase = ctx.yPtr >>> 2;
  return f32.subarray(yBase, yBase + outDim);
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
  const nextCap = Math.min(
    ctx.cfg.maxPositionEmbeddings,
    Math.max(neededTokens, ctx.attnCap * 2)
  );
  const qd = ctx.cfg.numAttentionHeads * ctx.cfg.headDim;
  const kd = ctx.cfg.numKeyValueHeads * ctx.cfg.headDim;
  ctx.wasm.setHeapTop(ctx.attnScratchBasePtr);
  ctx.qMatPtr = ctx.wasm.allocBytes(nextCap * qd * 4, 16);
  ctx.kMatPtr = ctx.wasm.allocBytes(nextCap * kd * 4, 16);
  ctx.vMatPtr = ctx.wasm.allocBytes(nextCap * kd * 4, 16);
  ctx.attnMatPtr = ctx.wasm.allocBytes(nextCap * qd * 4, 16);
  ctx.scoresPtr = ctx.wasm.allocBytes(nextCap * 4, 16);
  if (ctx.scratch.scores.length < nextCap) {
    ctx.scratch.scores = new Float32Array(nextCap);
  }
  ctx.attnCap = nextCap;
}

export async function loadKlmCpuContext(
  sf: SafetensorsFile,
  cfg: KlmArchitectureConfig = KLM_1_6_MANIFEST.architecture as KlmArchitectureConfig,
  onProgress?: (loaded: number, total: number, label: string) => void,
  signal?: AbortSignal
): Promise<KlmCpuContext> {
  if (signal?.aborted) throw new Error('Model loading aborted');
  const wasm = await createWasmGemvRuntime(440 * 1024 * 1024);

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
  const embedTokens = await sf.readFloat32('model.embed.weight');
  const lmHeadPtr = allocAndCopy(embedTokens);
  const finalNorm = await sf.readFloat32('model.norm.weight');
  const rawResQuery = await sf.readFloat32('model.attn_res_query');
  const rawResNorm = await sf.readFloat32('model.attn_res_norm');
  const attnResQueries = new Float32Array(rawResQuery.length);
  for (let i = 0; i < rawResQuery.length; i++) {
    attnResQueries[i] = rawResQuery[i] * rawResNorm[i];
  }
  report('embeddings');

  if (signal?.aborted) throw new Error('Model loading aborted');
  const bigramKeys = await sf.readInt32('model.memory.bigram_keys');
  const bigram = await sf.readFloat32('model.memory.bigram.weight');
  const bigramProj = await sf.readFloat32('model.memory.bigram_proj.weight');
  const trigramKeys = await sf.readInt64AsBigInt('model.memory.trigram_keys');
  const trigram = await sf.readFloat32('model.memory.trigram.weight');
  const trigramProj = await sf.readFloat32('model.memory.trigram_proj.weight');
  report('ngram');

  const blocks: KlmBlockWeights[] = [];
  for (let i = 0; i < cfg.numHiddenLayers; i++) {
    if (signal?.aborted) throw new Error('Model loading aborted');
    const p = `model.blocks.${i}`;
    const isAttn = i % cfg.attentionEvery === cfg.attentionEvery - 1;
    const mixerNorm = await sf.readFloat32(`${p}.mixer_norm.weight`);
    const ffnNorm = await sf.readFloat32(`${p}.ffn_norm.weight`);
    const ffnGatePtr = allocAndCopy(await sf.readFloat32(`${p}.ffn.gate.weight`));
    const ffnUpPtr = allocAndCopy(await sf.readFloat32(`${p}.ffn.up.weight`));
    const ffnDownPtr = allocAndCopy(await sf.readFloat32(`${p}.ffn.down.weight`));

    if (isAttn) {
      blocks.push({
        isAttention: true,
        mixerNorm,
        ffnNorm,
        qPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.q_proj.weight`)),
        kPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.k_proj.weight`)),
        vPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.v_proj.weight`)),
        gatePtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.gate_proj.weight`)),
        oPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.o_proj.weight`)),
        qNorm: await sf.readFloat32(`${p}.mixer.q_norm.weight`),
        kNorm: await sf.readFloat32(`${p}.mixer.k_norm.weight`),
        valueMix: await sf.readFloat32(`${p}.mixer.value_mix`),
        ffnGatePtr,
        ffnUpPtr,
        ffnDownPtr,
      });
    } else {
      blocks.push({
        isAttention: false,
        mixerNorm,
        ffnNorm,
        qPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.q_proj.weight`)),
        kPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.k_proj.weight`)),
        vPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.v_proj.weight`)),
        bPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.b_proj.weight`)),
        wPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.w_proj.weight`)),
        f0Ptr: allocAndCopy(await sf.readFloat32(`${p}.mixer.f_proj.0.weight`)),
        f1Ptr: allocAndCopy(await sf.readFloat32(`${p}.mixer.f_proj.1.weight`)),
        g0Ptr: allocAndCopy(await sf.readFloat32(`${p}.mixer.g_proj.0.weight`)),
        g1Ptr: allocAndCopy(await sf.readFloat32(`${p}.mixer.g_proj.1.weight`)),
        g1Bias: await sf.readFloat32(`${p}.mixer.g_proj.1.bias`),
        qConv: await sf.readFloat32(`${p}.mixer.q_conv1d.weight`),
        kConv: await sf.readFloat32(`${p}.mixer.k_conv1d.weight`),
        vConv: await sf.readFloat32(`${p}.mixer.v_conv1d.weight`),
        aLog: await sf.readFloat32(`${p}.mixer.A_log`),
        dtBias: await sf.readFloat32(`${p}.mixer.dt_bias`),
        oNorm: await sf.readFloat32(`${p}.mixer.o_norm.weight`),
        oPtr: allocAndCopy(await sf.readFloat32(`${p}.mixer.o_proj.weight`)),
        ffnGatePtr,
        ffnUpPtr,
        ffnDownPtr,
      });
    }
    report(`block ${i + 1}/${cfg.numHiddenLayers}`);
  }

  const qd = cfg.numAttentionHeads * cfg.headDim;
  const kd = cfg.numKeyValueHeads * cfg.headDim;
  const inner = cfg.gdnHeads * cfg.gdnHeadDim;
  const maxSources = cfg.numHiddenLayers + 2;

  const xPtr = wasm.allocBytes(Math.max(cfg.intermediateSize, cfg.hiddenSize, inner) * 4, 16);
  const yPtr = wasm.allocBytes(Math.max(cfg.vocabSize, cfg.intermediateSize, inner) * 4, 16);
  const xMatPtr = wasm.allocBytes(
    PREFILL_CHUNK * Math.max(cfg.intermediateSize, cfg.hiddenSize, inner) * 4,
    16
  );
  const yMatBytes =
    Math.max(PREFILL_CHUNK * Math.max(cfg.intermediateSize, inner), LM_CHUNK * cfg.vocabSize) * 4;
  const yMatPtr = wasm.allocBytes(yMatBytes, 16);
  const initialAttnCap = Math.min(cfg.maxPositionEmbeddings, 2048);
  const attnScratchBasePtr = wasm.getHeapTop();
  const qMatPtr = wasm.allocBytes(initialAttnCap * qd * 4, 16);
  const kMatPtr = wasm.allocBytes(initialAttnCap * kd * 4, 16);
  const vMatPtr = wasm.allocBytes(initialAttnCap * kd * 4, 16);
  const attnMatPtr = wasm.allocBytes(initialAttnCap * qd * 4, 16);
  const scoresPtr = wasm.allocBytes(initialAttnCap * 4, 16);

  // Precompute half-rotation RoPE tables (with YaRN scaling if configured)
  const { ropeCos, ropeSin } = computeYarnRopeTables(cfg);

  report('ready');

  return {
    wasm,
    weights: {
      embedTokens,
      lmHeadPtr,
      finalNorm,
      attnResQueries,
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
    ropeCos,
    ropeSin,
    maxSources,
    scratch: {
      srcValues: new Float32Array(maxSources * cfg.hiddenSize),
      srcNormed: new Float32Array(maxSources * cfg.hiddenSize),
      partialNorm: new Float32Array(cfg.hiddenSize),
      resLogits: new Float32Array(maxSources + 1),
      resWeights: new Float32Array(maxSources + 1),
      mixed: new Float32Array(cfg.hiddenSize),
      normBuf: new Float32Array(cfg.hiddenSize),
      ngramBuf: new Float32Array(cfg.hiddenSize),
      vFirst: new Float32Array(kd),
      hasVFirst: false,
      qAttn: new Float32Array(qd),
      kAttn: new Float32Array(kd),
      vAttn: new Float32Array(kd),
      attnOut: new Float32Array(qd),
      attnGate: new Float32Array(cfg.hiddenSize),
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
      ffnGate: new Float32Array(cfg.intermediateSize),
      ffnUp: new Float32Array(cfg.intermediateSize),
      mixerOut: new Float32Array(cfg.hiddenSize),
      blockSum: new Float32Array(cfg.hiddenSize),
    },
  };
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

function gdnRecurrenceStep(
  q: Float32Array,
  k: Float32Array,
  v: Float32Array,
  vOff: number,
  g: Float32Array,
  b: Float32Array,
  bOff: number,
  w: Float32Array,
  wOff: number,
  isDocStart: boolean,
  state: Float32Array,
  heads: number,
  headDim: number,
  eraseBuf: Float32Array,
  out: Float32Array
): void {
  const invSqrtD = 1.0 / Math.sqrt(headDim);
  const headStride = headDim * headDim;

  for (let h = 0; h < heads; h++) {
    const hOff = h * headDim;
    const sBase = h * headStride;

    // L2 normalize Q and K per head
    let qss = 0;
    let kss = 0;
    for (let d = 0; d < headDim; d++) {
      const qv = q[hOff + d];
      const kv = k[hOff + d];
      qss += qv * qv;
      kss += kv * kv;
    }
    const qScale = (1.0 / Math.sqrt(qss + 1e-6)) * invSqrtD;
    const kScale = 1.0 / Math.sqrt(kss + 1e-6);

    eraseBuf.fill(0);
    if (isDocStart) {
      state.fill(0, sBase, sBase + headStride);
    } else {
      for (let kk = 0; kk < headDim; kk++) {
        const kv = k[hOff + kk] * kScale;
        const bv = 1.0 / (1.0 + Math.exp(-b[bOff + hOff + kk]));
        const bk = bv * kv;
        const decay = Math.exp(g[hOff + kk]);
        const rowOff = sBase + kk * headDim;
        for (let vv = 0; vv < headDim; vv++) {
          const sDec = state[rowOff + vv] * decay;
          state[rowOff + vv] = sDec;
          eraseBuf[vv] += bk * sDec;
        }
      }
    }

    for (let vv = 0; vv < headDim; vv++) {
      const wv = 1.0 / (1.0 + Math.exp(-w[wOff + hOff + vv]));
      eraseBuf[vv] = wv * v[vOff + hOff + vv] - eraseBuf[vv];
    }

    out.fill(0, hOff, hOff + headDim);
    for (let kk = 0; kk < headDim; kk++) {
      const kv = k[hOff + kk] * kScale;
      const qv = q[hOff + kk] * qScale;
      const rowOff = sBase + kk * headDim;
      for (let vv = 0; vv < headDim; vv++) {
        const sNew = state[rowOff + vv] + kv * eraseBuf[vv];
        state[rowOff + vv] = sNew;
        out[hOff + vv] += qv * sNew;
      }
    }
  }
}

function addResSourceStep(
  ctx: KlmCpuContext,
  slot: number,
  vec: Float32Array,
  vecOff: number
): void {
  const { cfg, scratch } = ctx;
  const H = cfg.hiddenSize;
  const dstOff = slot * H;
  scratch.srcValues.set(vec.subarray(vecOff, vecOff + H), dstOff);
  rmsnormUnweighted(vec, vecOff, scratch.srcNormed, dstOff, H, cfg.rmsNormEps);
}

function mixResSourcesStep(
  ctx: KlmCpuContext,
  nSources: number,
  queryIdx: number,
  partial: Float32Array | null
): void {
  const { cfg, weights, scratch } = ctx;
  const H = cfg.hiddenSize;
  const qOff = queryIdx * H;
  const q = weights.attnResQueries;
  const resLogits = scratch.resLogits;
  const resWeights = scratch.resWeights;

  let maxL = -Infinity;
  for (let s = 0; s < nSources; s++) {
    const sOff = s * H;
    let dot = 0;
    for (let d = 0; d < H; d++) {
      dot += scratch.srcNormed[sOff + d] * q[qOff + d];
    }
    resLogits[s] = dot;
    if (dot > maxL) maxL = dot;
  }

  let totalCount = nSources;
  if (partial) {
    rmsnormUnweighted(partial, 0, scratch.partialNorm, 0, H, cfg.rmsNormEps);
    let dot = 0;
    for (let d = 0; d < H; d++) {
      dot += scratch.partialNorm[d] * q[qOff + d];
    }
    resLogits[nSources] = dot;
    if (dot > maxL) maxL = dot;
    totalCount++;
  }

  let sumExp = 0;
  for (let s = 0; s < totalCount; s++) {
    const e = Math.exp(resLogits[s] - maxL);
    resWeights[s] = e;
    sumExp += e;
  }
  const invSum = 1.0 / sumExp;

  const mixed = scratch.mixed;
  mixed.fill(0);
  for (let s = 0; s < nSources; s++) {
    const w = resWeights[s] * invSum;
    const vOff = s * H;
    for (let d = 0; d < H; d++) {
      mixed[d] += w * scratch.srcValues[vOff + d];
    }
  }
  if (partial) {
    const w = resWeights[nSources] * invSum;
    for (let d = 0; d < H; d++) {
      mixed[d] += w * partial[d];
    }
  }
}

export function forwardKlmStepCached(
  ctx: KlmCpuContext,
  cache: KlmCpuCache,
  ids: ArrayLike<number>,
  t: number,
  computeLogits: boolean
): Float32Array {
  const { cfg, weights, scratch } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const inner = cfg.gdnHeads * cfg.gdnHeadDim;
  const inter = cfg.intermediateSize;
  const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;
  const attnScale = 1.0 / Math.sqrt(hd);

  const tokenId = ids[t];
  if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= cfg.vocabSize) {
    throw new Error(`Token ID out of range (${tokenId}) for vocabSize ${cfg.vocabSize}`);
  }
  const isDocStart = t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId);
  if (isDocStart) {
    cache.docStart = t;
  }
  const inDocPos = t - cache.docStart;

  // Source 0: embedding
  addResSourceStep(ctx, 0, weights.embedTokens, tokenId * H);

  // Source 1: N-gram memory
  computeKlmNgram(
    ctx,
    tokenId,
    t >= 1 ? ids[t - 1] : 0,
    t >= 2 ? ids[t - 2] : 0,
    scratch.ngramBuf,
    0
  );
  addResSourceStep(ctx, 1, scratch.ngramBuf, 0);

  let nSources = 2;
  scratch.hasVFirst = false;

  for (let li = 0; li < cfg.numHiddenLayers; li++) {
    const block = weights.blocks[li];

    // Mixer input via AttnRes
    mixResSourcesStep(ctx, nSources, 2 * li, null);
    rmsnormWeighted(scratch.mixed, 0, block.mixerNorm, scratch.normBuf, 0, H, cfg.rmsNormEps);

    if (block.isAttention) {
      scratch.qAttn.set(wasmGemv(ctx, block.qPtr, scratch.normBuf, 0, H, qd));
      scratch.kAttn.set(wasmGemv(ctx, block.kPtr, scratch.normBuf, 0, H, kd));
      scratch.vAttn.set(wasmGemv(ctx, block.vPtr, scratch.normBuf, 0, H, kd));
      scratch.attnGate.set(wasmGemv(ctx, block.gatePtr, scratch.normBuf, 0, H, H));

      if (!scratch.hasVFirst) {
        scratch.vFirst.set(scratch.vAttn);
        scratch.hasVFirst = true;
      }

      const mix0 = block.valueMix[0];
      const mix1 = block.valueMix[1];
      const vCache = cache.attnV[li]!;
      const kCache = cache.attnK[li]!;
      const kvDst = t * kd;
      for (let i = 0; i < kd; i++) {
        vCache[kvDst + i] = mix0 * scratch.vAttn[i] + mix1 * scratch.vFirst[i];
      }

      applyHeadNormAndRope(
        scratch.qAttn,
        0,
        block.qNorm,
        cfg.numAttentionHeads,
        hd,
        cfg.rmsNormEps,
        ctx.ropeCos,
        ctx.ropeSin,
        inDocPos
      );
      applyHeadNormAndRope(
        scratch.kAttn,
        0,
        block.kNorm,
        cfg.numKeyValueHeads,
        hd,
        cfg.rmsNormEps,
        ctx.ropeCos,
        ctx.ropeSin,
        inDocPos
      );
      kCache.set(scratch.kAttn, kvDst);

      const winLen = t - cache.docStart + 1;
      if (ctx.scratch.scores.length < winLen) {
        ctx.scratch.scores = new Float32Array(winLen);
      }
      for (let head = 0; head < cfg.numAttentionHeads; head++) {
        const qOff = head * hd;
        const kvOff = Math.floor(head / kvRatio) * hd;

        let maxScore = -Infinity;
        for (let s = 0; s < winLen; s++) {
          const kBase = (cache.docStart + s) * kd + kvOff;
          let dot = 0;
          for (let j = 0; j < hd; j++) {
            dot += scratch.qAttn[qOff + j] * kCache[kBase + j];
          }
          const sc = dot * attnScale;
          scratch.scores[s] = sc;
          if (sc > maxScore) maxScore = sc;
        }
        let sumExp = 0;
        for (let s = 0; s < winLen; s++) {
          const e = Math.exp(scratch.scores[s] - maxScore);
          scratch.scores[s] = e;
          sumExp += e;
        }
        const invSum = 1.0 / sumExp;
        scratch.attnOut.fill(0, qOff, qOff + hd);
        for (let s = 0; s < winLen; s++) {
          const w = scratch.scores[s] * invSum;
          const vBase = (cache.docStart + s) * kd + kvOff;
          for (let j = 0; j < hd; j++) {
            scratch.attnOut[qOff + j] += w * vCache[vBase + j];
          }
        }
      }

      for (let d = 0; d < H; d++) {
        const g = 1.0 / (1.0 + Math.exp(-scratch.attnGate[d]));
        scratch.attnOut[d] *= g;
      }
      scratch.mixerOut.set(wasmGemv(ctx, block.oPtr, scratch.attnOut, 0, H, H));
    } else {
      scratch.gdnQ.set(wasmGemv(ctx, block.qPtr, scratch.normBuf, 0, H, inner));
      scratch.gdnK.set(wasmGemv(ctx, block.kPtr, scratch.normBuf, 0, H, inner));
      scratch.gdnV.set(wasmGemv(ctx, block.vPtr, scratch.normBuf, 0, H, inner));
      scratch.gdnB.set(wasmGemv(ctx, block.bPtr, scratch.normBuf, 0, H, inner));
      scratch.gdnW.set(wasmGemv(ctx, block.wPtr, scratch.normBuf, 0, H, inner));

      const f0 = wasmGemv(ctx, block.f0Ptr, scratch.normBuf, 0, H, cfg.gdnHeadDim);
      scratch.gdnF.set(wasmGemv(ctx, block.f1Ptr, f0, 0, cfg.gdnHeadDim, inner));

      const g0 = wasmGemv(ctx, block.g0Ptr, scratch.normBuf, 0, H, cfg.gdnHeadDim);
      scratch.gdnGate.set(wasmGemv(ctx, block.g1Ptr, g0, 0, cfg.gdnHeadDim, inner));

      shortConvStep(
        scratch.gdnQ,
        0,
        cache.gdnWinQ[li]!,
        block.qConv,
        scratch.gdnQConv,
        inner,
        inDocPos
      );
      shortConvStep(
        scratch.gdnK,
        0,
        cache.gdnWinK[li]!,
        block.kConv,
        scratch.gdnKConv,
        inner,
        inDocPos
      );
      shortConvStep(
        scratch.gdnV,
        0,
        cache.gdnWinV[li]!,
        block.vConv,
        scratch.gdnVConv,
        inner,
        inDocPos
      );

      computeGdnLogDecayInto(
        scratch.gdnF,
        0,
        block.dtBias,
        block.aLog,
        cfg.decayFloor,
        cfg.gdnHeads,
        cfg.gdnHeadDim,
        scratch.gdnG
      );

      gdnRecurrenceStep(
        scratch.gdnQConv,
        scratch.gdnKConv,
        scratch.gdnVConv,
        0,
        scratch.gdnG,
        scratch.gdnB,
        0,
        scratch.gdnW,
        0,
        isDocStart,
        cache.gdnState[li]!,
        cfg.gdnHeads,
        cfg.gdnHeadDim,
        scratch.gdnErase,
        scratch.gdnO
      );

      for (let h = 0; h < cfg.gdnHeads; h++) {
        const hOff = h * cfg.gdnHeadDim;
        rmsnormWeighted(
          scratch.gdnO,
          hOff,
          block.oNorm,
          scratch.gdnO,
          hOff,
          cfg.gdnHeadDim,
          cfg.gdnNormEps
        );
      }
      for (let d = 0; d < inner; d++) {
        const gVal = scratch.gdnGate[d] + block.g1Bias[d];
        scratch.gdnO[d] *= 1.0 / (1.0 + Math.exp(-gVal));
      }
      scratch.mixerOut.set(wasmGemv(ctx, block.oPtr, scratch.gdnO, 0, inner, H));
    }

    // FFN input via AttnRes including partial = mixerOut
    mixResSourcesStep(ctx, nSources, 2 * li + 1, scratch.mixerOut);
    rmsnormWeighted(scratch.mixed, 0, block.ffnNorm, scratch.normBuf, 0, H, cfg.rmsNormEps);

    scratch.ffnGate.set(wasmGemv(ctx, block.ffnGatePtr, scratch.normBuf, 0, H, inter));
    scratch.ffnUp.set(wasmGemv(ctx, block.ffnUpPtr, scratch.normBuf, 0, H, inter));
    for (let j = 0; j < inter; j++) {
      const g = scratch.ffnGate[j];
      scratch.ffnGate[j] = (g / (1.0 + Math.exp(-g))) * scratch.ffnUp[j];
    }
    const ffnOut = wasmGemv(ctx, block.ffnDownPtr, scratch.ffnGate, 0, inter, H);
    for (let d = 0; d < H; d++) {
      scratch.blockSum[d] = scratch.mixerOut[d] + ffnOut[d];
    }

    addResSourceStep(ctx, nSources, scratch.blockSum, 0);
    nSources++;
  }

  cache.length = t + 1;
  if (!computeLogits) return new Float32Array(0);

  mixResSourcesStep(ctx, nSources, 2 * cfg.numHiddenLayers, null);
  rmsnormWeighted(scratch.mixed, 0, weights.finalNorm, scratch.normBuf, 0, H, cfg.rmsNormEps);
  const logitsView = wasmGemv(ctx, weights.lmHeadPtr, scratch.normBuf, 0, H, cfg.vocabSize);
  const logits = new Float32Array(cfg.vocabSize);
  logits.set(logitsView);
  return logits;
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
  const { cfg, weights, scratch } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const inner = cfg.gdnHeads * cfg.gdnHeadDim;
  const inter = cfg.intermediateSize;
  const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;
  const attnScale = 1.0 / Math.sqrt(hd);
  ensureKlmCpuPrefillScratch(ctx, nTokens);

  const docStarts = new Int32Array(nTokens);
  const inDocPositions = new Int32Array(nTokens);
  let curDocStart = 0;
  for (let t = 0; t < nTokens; t++) {
    if (t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId)) {
      curDocStart = t;
    }
    docStarts[t] = curDocStart;
    inDocPositions[t] = t - curDocStart;
  }
  cache.docStart = curDocStart;

  const maxSrc = ctx.maxSources;
  const allSrcValues = new Float32Array(maxSrc * nTokens * H);
  const allSrcNormed = new Float32Array(maxSrc * nTokens * H);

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

  const mixedAll = new Float32Array(nTokens * H);
  const normAll = new Float32Array(nTokens * H);
  const mixerOutAll = new Float32Array(nTokens * H);
  const blockSumAll = new Float32Array(nTokens * H);

  // Reusable per-token attention/GDN buffers across blocks
  const vFirstAll = new Float32Array(nTokens * kd);
  let hasVFirst = false;
  const qAttnAll = new Float32Array(nTokens * qd);
  const attnGateAll = new Float32Array(nTokens * H);
  const attnOutAll = new Float32Array(nTokens * qd);

  const gdnQAll = new Float32Array(nTokens * inner);
  const gdnKAll = new Float32Array(nTokens * inner);
  const gdnVAll = new Float32Array(nTokens * inner);
  const gdnBAll = new Float32Array(nTokens * inner);
  const gdnWAll = new Float32Array(nTokens * inner);
  const gdnF0All = new Float32Array(nTokens * cfg.gdnHeadDim);
  const gdnFAll = new Float32Array(nTokens * inner);
  const gdnG0All = new Float32Array(nTokens * cfg.gdnHeadDim);
  const gdnG1All = new Float32Array(nTokens * inner);
  const gdnOAll = new Float32Array(nTokens * inner);

  const ffnGateAll = new Float32Array(nTokens * inter);
  const ffnUpAll = new Float32Array(nTokens * inter);
  const ffnDownAll = new Float32Array(nTokens * H);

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
      runChunkGemm(block.qPtr, normAll, qAttnAll, H, qd);
      runChunkGemm(block.kPtr, normAll, kCache, H, kd);
      runChunkGemm(block.vPtr, normAll, vCache, H, kd);
      runChunkGemm(block.gatePtr, normAll, attnGateAll, H, H);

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

      const f32 = ctx.wasm.f32View();
      f32.set(qAttnAll, ctx.qMatPtr >>> 2);
      f32.set(kCache.subarray(0, nTokens * kd), ctx.kMatPtr >>> 2);
      f32.set(vCache.subarray(0, nTokens * kd), ctx.vMatPtr >>> 2);
      const sBaseWasm = ctx.scoresPtr >>> 2;
      const scoresView = f32.subarray(sBaseWasm, sBaseWasm + nTokens);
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
            attnScale
          );
          let sumExp = 0;
          for (let s = 0; s < winLen; s++) {
            const e = Math.exp(scoresView[s] - maxScore);
            scoresView[s] = e;
            sumExp += e;
          }
          const invSum = 1.0 / sumExp;
          for (let s = 0; s < winLen; s++) scoresView[s] *= invSum;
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
      attnOutAll.set(f32.subarray(ctx.attnMatPtr >>> 2, (ctx.attnMatPtr >>> 2) + nTokens * qd));
      for (let i = 0; i < nTokens * H; i++) {
        attnOutAll[i] *= 1.0 / (1.0 + Math.exp(-attnGateAll[i]));
      }
      runChunkGemm(block.oPtr, attnOutAll, mixerOutAll, H, H);
    } else {
      runChunkGemm(block.qPtr, normAll, gdnQAll, H, inner);
      runChunkGemm(block.kPtr, normAll, gdnKAll, H, inner);
      runChunkGemm(block.vPtr, normAll, gdnVAll, H, inner);
      runChunkGemm(block.bPtr, normAll, gdnBAll, H, inner);
      runChunkGemm(block.wPtr, normAll, gdnWAll, H, inner);
      runChunkGemm(block.f0Ptr, normAll, gdnF0All, H, cfg.gdnHeadDim);
      runChunkGemm(block.f1Ptr, gdnF0All, gdnFAll, cfg.gdnHeadDim, inner);
      runChunkGemm(block.g0Ptr, normAll, gdnG0All, H, cfg.gdnHeadDim);
      runChunkGemm(block.g1Ptr, gdnG0All, gdnG1All, cfg.gdnHeadDim, inner);

      const state = cache.gdnState[li]!;
      const winQ = cache.gdnWinQ[li]!;
      const winK = cache.gdnWinK[li]!;
      const winV = cache.gdnWinV[li]!;

      for (let t = 0; t < nTokens; t++) {
        const isStart = t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId);
        const pos = inDocPositions[t];
        const tInner = t * inner;

        shortConvStep(gdnQAll, tInner, winQ, block.qConv, scratch.gdnQConv, inner, pos);
        shortConvStep(gdnKAll, tInner, winK, block.kConv, scratch.gdnKConv, inner, pos);
        shortConvStep(gdnVAll, tInner, winV, block.vConv, scratch.gdnVConv, inner, pos);

        computeGdnLogDecayInto(
          gdnFAll,
          tInner,
          block.dtBias,
          block.aLog,
          cfg.decayFloor,
          cfg.gdnHeads,
          cfg.gdnHeadDim,
          scratch.gdnG
        );

        gdnRecurrenceStep(
          scratch.gdnQConv,
          scratch.gdnKConv,
          scratch.gdnVConv,
          0,
          scratch.gdnG,
          gdnBAll,
          tInner,
          gdnWAll,
          tInner,
          isStart,
          state,
          cfg.gdnHeads,
          cfg.gdnHeadDim,
          scratch.gdnErase,
          scratch.gdnO
        );

        for (let h = 0; h < cfg.gdnHeads; h++) {
          const hOff = h * cfg.gdnHeadDim;
          rmsnormWeighted(
            scratch.gdnO,
            hOff,
            block.oNorm,
            scratch.gdnO,
            hOff,
            cfg.gdnHeadDim,
            cfg.gdnNormEps
          );
        }
        for (let d = 0; d < inner; d++) {
          const gVal = gdnG1All[tInner + d] + block.g1Bias[d];
          gdnOAll[tInner + d] = scratch.gdnO[d] * (1.0 / (1.0 + Math.exp(-gVal)));
        }
      }
      runChunkGemm(block.oPtr, gdnOAll, mixerOutAll, inner, H);
    }

    // FFN
    mixAllTokens(nSources, 2 * li + 1, mixerOutAll);
    for (let t = 0; t < nTokens; t++) {
      rmsnormWeighted(mixedAll, t * H, block.ffnNorm, normAll, t * H, H, cfg.rmsNormEps);
    }
    runChunkGemm(block.ffnGatePtr, normAll, ffnGateAll, H, inter);
    runChunkGemm(block.ffnUpPtr, normAll, ffnUpAll, H, inter);
    for (let i = 0; i < nTokens * inter; i++) {
      const g = ffnGateAll[i];
      ffnGateAll[i] = (g / (1.0 + Math.exp(-g))) * ffnUpAll[i];
    }
    runChunkGemm(block.ffnDownPtr, ffnGateAll, ffnDownAll, inter, H);

    const slotBase = nSources * nTokens * H;
    for (let i = 0; i < nTokens * H; i++) {
      blockSumAll[i] = mixerOutAll[i] + ffnDownAll[i];
    }
    allSrcValues.set(blockSumAll, slotBase);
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
  mixAllTokens(nSources, 2 * cfg.numHiddenLayers, null);

  if (!computeAllLogits) {
    rmsnormWeighted(mixedAll, (nTokens - 1) * H, weights.finalNorm, scratch.normBuf, 0, H, cfg.rmsNormEps);
    const lv = wasmGemv(ctx, weights.lmHeadPtr, scratch.normBuf, 0, H, cfg.vocabSize);
    const lastLogits = new Float32Array(cfg.vocabSize);
    lastLogits.set(lv);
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
  shouldAbort: () => boolean
): Promise<{ lastLogits: Float32Array; aborted: boolean }> {
  const { cfg, weights, scratch } = ctx;
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const qd = cfg.numAttentionHeads * hd;
  const kd = cfg.numKeyValueHeads * hd;
  const inner = cfg.gdnHeads * cfg.gdnHeadDim;
  const inter = cfg.intermediateSize;
  const kvRatio = cfg.numAttentionHeads / cfg.numKeyValueHeads;
  const attnScale = 1.0 / Math.sqrt(hd);
  ensureKlmCpuPrefillScratch(ctx, nTokens);

  const docStarts = new Int32Array(nTokens);
  const inDocPositions = new Int32Array(nTokens);
  let curDocStart = 0;
  for (let t = 0; t < nTokens; t++) {
    if (t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId)) {
      curDocStart = t;
    }
    docStarts[t] = curDocStart;
    inDocPositions[t] = t - curDocStart;
  }
  cache.docStart = curDocStart;

  const maxSrc = ctx.maxSources;
  const allSrcValues = new Float32Array(maxSrc * nTokens * H);
  const allSrcNormed = new Float32Array(maxSrc * nTokens * H);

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

  const mixedAll = new Float32Array(nTokens * H);
  const normAll = new Float32Array(nTokens * H);
  const mixerOutAll = new Float32Array(nTokens * H);
  const blockSumAll = new Float32Array(nTokens * H);

  const vFirstAll = new Float32Array(nTokens * kd);
  let hasVFirst = false;
  const qAttnAll = new Float32Array(nTokens * qd);
  const attnGateAll = new Float32Array(nTokens * H);
  const attnOutAll = new Float32Array(nTokens * qd);

  const gdnQAll = new Float32Array(nTokens * inner);
  const gdnKAll = new Float32Array(nTokens * inner);
  const gdnVAll = new Float32Array(nTokens * inner);
  const gdnBAll = new Float32Array(nTokens * inner);
  const gdnWAll = new Float32Array(nTokens * inner);
  const gdnF0All = new Float32Array(nTokens * cfg.gdnHeadDim);
  const gdnFAll = new Float32Array(nTokens * inner);
  const gdnG0All = new Float32Array(nTokens * cfg.gdnHeadDim);
  const gdnG1All = new Float32Array(nTokens * inner);
  const gdnOAll = new Float32Array(nTokens * inner);

  const ffnGateAll = new Float32Array(nTokens * inter);
  const ffnUpAll = new Float32Array(nTokens * inter);
  const ffnDownAll = new Float32Array(nTokens * H);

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
      runChunkGemm(block.qPtr, normAll, qAttnAll, H, qd);
      runChunkGemm(block.kPtr, normAll, kCache, H, kd);
      runChunkGemm(block.vPtr, normAll, vCache, H, kd);
      runChunkGemm(block.gatePtr, normAll, attnGateAll, H, H);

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

      const f32 = ctx.wasm.f32View();
      f32.set(qAttnAll, ctx.qMatPtr >>> 2);
      f32.set(kCache.subarray(0, nTokens * kd), ctx.kMatPtr >>> 2);
      f32.set(vCache.subarray(0, nTokens * kd), ctx.vMatPtr >>> 2);
      const sBaseWasm = ctx.scoresPtr >>> 2;
      const scoresView = f32.subarray(sBaseWasm, sBaseWasm + nTokens);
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
            attnScale
          );
          let sumExp = 0;
          for (let s = 0; s < winLen; s++) {
            const e = Math.exp(scoresView[s] - maxScore);
            scoresView[s] = e;
            sumExp += e;
          }
          const invSum = 1.0 / sumExp;
          for (let s = 0; s < winLen; s++) scoresView[s] *= invSum;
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
      attnOutAll.set(f32.subarray(ctx.attnMatPtr >>> 2, (ctx.attnMatPtr >>> 2) + nTokens * qd));
      for (let i = 0; i < nTokens * H; i++) {
        attnOutAll[i] *= 1.0 / (1.0 + Math.exp(-attnGateAll[i]));
      }
      runChunkGemm(block.oPtr, attnOutAll, mixerOutAll, H, H);
    } else {
      runChunkGemm(block.qPtr, normAll, gdnQAll, H, inner);
      runChunkGemm(block.kPtr, normAll, gdnKAll, H, inner);
      runChunkGemm(block.vPtr, normAll, gdnVAll, H, inner);
      runChunkGemm(block.bPtr, normAll, gdnBAll, H, inner);
      runChunkGemm(block.wPtr, normAll, gdnWAll, H, inner);
      runChunkGemm(block.f0Ptr, normAll, gdnF0All, H, cfg.gdnHeadDim);
      runChunkGemm(block.f1Ptr, gdnF0All, gdnFAll, cfg.gdnHeadDim, inner);
      runChunkGemm(block.g0Ptr, normAll, gdnG0All, H, cfg.gdnHeadDim);
      runChunkGemm(block.g1Ptr, gdnG0All, gdnG1All, cfg.gdnHeadDim, inner);

      const state = cache.gdnState[li]!;
      const winQ = cache.gdnWinQ[li]!;
      const winK = cache.gdnWinK[li]!;
      const winV = cache.gdnWinV[li]!;

      for (let t = 0; t < nTokens; t++) {
        const isStart = t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId);
        const pos = inDocPositions[t];
        const tInner = t * inner;

        shortConvStep(gdnQAll, tInner, winQ, block.qConv, scratch.gdnQConv, inner, pos);
        shortConvStep(gdnKAll, tInner, winK, block.kConv, scratch.gdnKConv, inner, pos);
        shortConvStep(gdnVAll, tInner, winV, block.vConv, scratch.gdnVConv, inner, pos);

        computeGdnLogDecayInto(
          gdnFAll,
          tInner,
          block.dtBias,
          block.aLog,
          cfg.decayFloor,
          cfg.gdnHeads,
          cfg.gdnHeadDim,
          scratch.gdnG
        );

        gdnRecurrenceStep(
          scratch.gdnQConv,
          scratch.gdnKConv,
          scratch.gdnVConv,
          0,
          scratch.gdnG,
          gdnBAll,
          tInner,
          gdnWAll,
          tInner,
          isStart,
          state,
          cfg.gdnHeads,
          cfg.gdnHeadDim,
          scratch.gdnErase,
          scratch.gdnO
        );

        for (let h = 0; h < cfg.gdnHeads; h++) {
          const hOff = h * cfg.gdnHeadDim;
          rmsnormWeighted(
            scratch.gdnO,
            hOff,
            block.oNorm,
            scratch.gdnO,
            hOff,
            cfg.gdnHeadDim,
            cfg.gdnNormEps
          );
        }
        for (let d = 0; d < inner; d++) {
          const gVal = gdnG1All[tInner + d] + block.g1Bias[d];
          gdnOAll[tInner + d] = scratch.gdnO[d] * (1.0 / (1.0 + Math.exp(-gVal)));
        }
      }
      runChunkGemm(block.oPtr, gdnOAll, mixerOutAll, inner, H);
    }

    mixAllTokens(nSources, 2 * li + 1, mixerOutAll);
    for (let t = 0; t < nTokens; t++) {
      rmsnormWeighted(mixedAll, t * H, block.ffnNorm, normAll, t * H, H, cfg.rmsNormEps);
    }
    runChunkGemm(block.ffnGatePtr, normAll, ffnGateAll, H, inter);
    runChunkGemm(block.ffnUpPtr, normAll, ffnUpAll, H, inter);
    for (let i = 0; i < nTokens * inter; i++) {
      const g = ffnGateAll[i];
      ffnGateAll[i] = (g / (1.0 + Math.exp(-g))) * ffnUpAll[i];
    }
    runChunkGemm(block.ffnDownPtr, ffnGateAll, ffnDownAll, inter, H);

    const slotBase = nSources * nTokens * H;
    for (let i = 0; i < nTokens * H; i++) {
      blockSumAll[i] = mixerOutAll[i] + ffnDownAll[i];
    }
    allSrcValues.set(blockSumAll, slotBase);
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
  mixAllTokens(nSources, 2 * cfg.numHiddenLayers, null);
  rmsnormWeighted(mixedAll, (nTokens - 1) * H, weights.finalNorm, scratch.normBuf, 0, H, cfg.rmsNormEps);
  const lv = wasmGemv(ctx, weights.lmHeadPtr, scratch.normBuf, 0, H, cfg.vocabSize);
  const lastLogits = new Float32Array(cfg.vocabSize);
  lastLogits.set(lv);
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

        lastLogits = forwardKlmStepCached(this.ctx, cache, ids, ids.length - 1, true);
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
              : cloneKlmCpuCache(baseCache, cfg, grp.maxTotal);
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
            slot.lastLogits = forwardKlmStepCached(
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
    const cache = createKlmCpuCache(cfg, clampedIds.length);
    const prefillRes = await forwardKlmPrefillBatchAsync(
      this.ctx,
      cache,
      clampedIds,
      clampedIds.length,
      () => this.aborted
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
