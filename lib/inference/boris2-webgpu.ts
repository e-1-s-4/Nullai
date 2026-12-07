/**
 * Boris-2-Think WebGPU (WGSL) F32 Inference Engine.
 *
 * Key design choices:
 * - Pure F32 accumulation and weights for exact parity with Python F32 reference.
 * - Every tensor is <= 64 MiB (embed_tokens is 64 MiB; layer weights <= 6.8 MiB),
 *   fitting inside WebGPU default 128 MiB maxStorageBufferBindingSize.
 * - Online softmax attention + KV cache + 2-slot canon qkv_raw history per layer.
 * - Greedy decoding performs argmax on GPU and reads back only 4 bytes (1 u32 token ID).
 * - Handles device.lost, allocation failure, and shader compilation errors cleanly.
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
  argmaxLogits,
  createSeededRandom,
  sampleFromLogits,
} from './sampling';
import type {
  AdapterDetails,
  EngineStatus,
  GenerateRequest,
  GenerationResult,
  InferenceEngine,
  LoadProgress,
  ScoreOptionsRequest,
  TokenEvent,
} from './types';

const WGSL_SHADERS = /* wgsl */ `
struct Uniforms {
  dim0: u32,
  dim1: u32,
  dim2: u32,
  dim3: u32,
  f0: f32,
  f1: f32,
  f2: f32,
  f3: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> wg_f32: array<f32, 256>;
var<workgroup> wg_u32: array<u32, 256>;

// 1. RMSNorm: dim0 = hiddenSize (512), f0 = eps (1e-5)
// a = x [512], b = weight [512], out = y [512]
@compute @workgroup_size(256)
fn rmsnorm(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let dim = u.dim0;
  var ss: f32 = 0.0;
  var i = tid;
  loop {
    if (i >= dim) { break; }
    let v = a[i];
    ss = ss + v * v;
    i = i + 256u;
  }
  wg_f32[tid] = ss;
  workgroupBarrier();

  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      wg_f32[tid] = wg_f32[tid] + wg_f32[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let scale = inverseSqrt(wg_f32[0] / f32(dim) + u.f0);
  i = tid;
  loop {
    if (i >= dim) { break; }
    out[i] = a[i] * scale * b[i];
    i = i + 256u;
  }
}

// 2. MatVec: dim0 = rows, dim1 = cols (multiple of 64)
// 1 workgroup of 64 threads per output row.
// a = W [rows * cols], b = x [cols], out = y [rows]
@compute @workgroup_size(64)
fn matvec(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= u.dim0) { return; }
  let tid = lid.x;
  let cols = u.dim1;
  let rowOff = row * cols;

  var sum: f32 = 0.0;
  var c = tid;
  loop {
    if (c >= cols) { break; }
    sum = sum + a[rowOff + c] * b[c];
    c = c + 64u;
  }
  wg_f32[tid] = sum;
  workgroupBarrier();

  var stride = 32u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      wg_f32[tid] = wg_f32[tid] + wg_f32[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (tid == 0u) {
    out[row] = wg_f32[0];
  }
}

// 3. SwiGLU: dim0 = intermediateSize (1664)
// a = gate_up [2 * 1664], out = act [1664]
@compute @workgroup_size(256)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  let inter = u.dim0;
  if (j >= inter) { return; }
  let g = a[j];
  let up = a[inter + j];
  let silu = g / (1.0 + exp(-g));
  out[j] = silu * up;
}

// 4. Residual add: out[i] = out[i] + a[i], dim0 = len
@compute @workgroup_size(256)
fn add_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.dim0) { return; }
  out[i] = out[i] + a[i];
}

// 5. Argmax stage 1: reduce [vocabSize] -> 256 pairs of (val, idx)
// a = logits [dim0], out = pairs [512] (0..255 vals, 256..511 bitcast u32 indices)
@compute @workgroup_size(256)
fn argmax_stage1(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let wg = wid.x;
  let tid = lid.x;
  let len = u.dim0;
  let gid = wg * 256u + tid;

  var bestVal: f32 = -3.402823e+38;
  var bestIdx: u32 = 0u;
  var i = gid;
  let step = 256u * 128u;
  loop {
    if (i >= len) { break; }
    let v = a[i];
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i;
    }
    i = i + step;
  }

  wg_f32[tid] = bestVal;
  wg_u32[tid] = bestIdx;
  workgroupBarrier();

  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      let rv = wg_f32[tid + stride];
      let ri = wg_u32[tid + stride];
      if (rv > wg_f32[tid] || (rv == wg_f32[tid] && ri < wg_u32[tid])) {
        wg_f32[tid] = rv;
        wg_u32[tid] = ri;
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (tid == 0u) {
    out[wg] = wg_f32[0];
    out[128u + wg] = bitcast<f32>(wg_u32[0]);
  }
}

// 6. Argmax stage 2: reduce 128 candidates -> single u32 tokenId in out_u32[0]
@group(0) @binding(1) var<storage, read> cand: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_u32: array<u32>;

@compute @workgroup_size(128)
fn argmax_stage2(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  wg_f32[tid] = cand[tid];
  wg_u32[tid] = bitcast<u32>(cand[128u + tid]);
  workgroupBarrier();

  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      let rv = wg_f32[tid + stride];
      let ri = wg_u32[tid + stride];
      if (rv > wg_f32[tid] || (rv == wg_f32[tid] && ri < wg_u32[tid])) {
        wg_f32[tid] = rv;
        wg_u32[tid] = ri;
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (tid == 0u) {
    out_u32[0] = wg_u32[0];
  }
}
`;

const WGSL_CANON_ATTN = /* wgsl */ `
struct StepUniforms {
  t: u32,          // current token index in sequence
  docStart: u32,   // start index of current document
  pos: u32,        // t - docStart
  qkvDim: u32,     // 1536
  qd: u32,         // 512
  kd: u32,         // 512
  nHead: u32,      // 8
  headDim: u32,    // 64
  m1: f32,         // 1.0 if pos >= 1 else 0.0
  m2: f32,         // 1.0 if pos >= 2 else 0.0
  ropeTheta: f32,  // 10000.0
  attnScale: f32,  // 0.125
};

@group(0) @binding(0) var<uniform> su: StepUniforms;
@group(0) @binding(1) var<storage, read> qkvRaw: array<f32>;
@group(0) @binding(2) var<storage, read> canon: array<f32>;
@group(0) @binding(3) var<storage, read_write> qkvHist: array<f32>; // [2 * qkvDim] (slot0=t-1, slot1=t-2)
@group(0) @binding(4) var<storage, read_write> qVec: array<f32>;    // [qd]
@group(0) @binding(5) var<storage, read_write> kCache: array<f32>;  // [maxLen * kd]
@group(0) @binding(6) var<storage, read_write> vCache: array<f32>;  // [maxLen * kd]
@group(0) @binding(7) var<storage, read_write> qkvConv: array<f32>; // [qkvDim]

// Pass A: compute qkvConv = qkvRaw + qkvRaw*w0 + prev1*w1*m1 + prev2*w2*m2
@compute @workgroup_size(256)
fn canon_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= su.qkvDim) { return; }
  let r0 = qkvRaw[c];
  let p1 = qkvHist[c] * su.m1;
  let p2 = qkvHist[su.qkvDim + c] * su.m2;
  let w0 = canon[c * 3u];
  let w1 = canon[c * 3u + 1u];
  let w2 = canon[c * 3u + 2u];
  qkvConv[c] = r0 + r0 * w0 + p1 * w1 + p2 * w2;
}

// Pass B: apply RoPE to Q & K, write qVec, kCache[t], vCache[t], and shift qkvHist
@compute @workgroup_size(256)
fn rope_kv_update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= su.qkvDim) { return; }

  // Shift history safely (only after canon_conv barrier)
  qkvHist[su.qkvDim + c] = qkvHist[c];
  qkvHist[c] = qkvRaw[c];

  let halfHd = su.headDim >> 1u;
  if (c < su.qd) {
    // Q
    let head = c / su.headDim;
    let d = c % su.headDim;
    let pairIdx = d % halfHd;
    let inv = 1.0 / pow(su.ropeTheta, f32(2u * pairIdx) / f32(su.headDim));
    let ang = f32(su.pos) * inv;
    let cs = cos(ang);
    let sn = sin(ang);
    let base = head * su.headDim + pairIdx;
    let a = qkvConv[base];
    let b = qkvConv[base + halfHd];
    qVec[c] = select(a * sn + b * cs, a * cs - b * sn, d < halfHd);
  } else if (c < su.qd + su.kd) {
    // K -> write to kCache[t * kd + local]
    let lc = c - su.qd;
    let head = lc / su.headDim;
    let d = lc % su.headDim;
    let pairIdx = d % halfHd;
    let inv = 1.0 / pow(su.ropeTheta, f32(2u * pairIdx) / f32(su.headDim));
    let ang = f32(su.pos) * inv;
    let cs = cos(ang);
    let sn = sin(ang);
    let base = su.qd + head * su.headDim + pairIdx;
    let a = qkvConv[base];
    let b = qkvConv[base + halfHd];
    kCache[su.t * su.kd + lc] = select(a * sn + b * cs, a * cs - b * sn, d < halfHd);
  } else {
    // V -> write to vCache[t * kd + local]
    let lc = c - su.qd - su.kd;
    vCache[su.t * su.kd + lc] = qkvConv[c];
  }
}

// Pass C: Online-softmax causal attention across [docStart .. t]
// 8 workgroups (1 per head), 64 threads per workgroup (1 per headDim element).
@group(0) @binding(8) var<storage, read_write> attnOut: array<f32>;
var<workgroup> dot_wg: array<f32, 64>;

@compute @workgroup_size(64)
fn attention_step(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let head = wid.x;
  let j = lid.x;
  let qOff = head * su.headDim;
  let qVal = qVec[qOff + j];

  var maxScore: f32 = -3.402823e+38;
  var sumExp: f32 = 0.0;
  var acc: f32 = 0.0;

  var s = su.docStart;
  loop {
    if (s > su.t) { break; }
    let kvBase = s * su.kd + qOff;
    let prod = qVal * kCache[kvBase + j];
    dot_wg[j] = prod;
    workgroupBarrier();

    // Parallel sum over 64 elements
    var stride = 32u;
    loop {
      if (stride == 0u) { break; }
      if (j < stride) {
        dot_wg[j] = dot_wg[j] + dot_wg[j + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }

    let score = dot_wg[0] * su.attnScale;
    let newMax = max(maxScore, score);
    let alpha = exp(maxScore - newMax);
    let beta = exp(score - newMax);

    acc = acc * alpha + beta * vCache[kvBase + j];
    sumExp = sumExp * alpha + beta;
    maxScore = newMax;

    s = s + 1u;
  }

  attnOut[qOff + j] = acc / sumExp;
}
`;

interface GpuLayerWeights {
  inputNorm: GPUBuffer;
  postAttnNorm: GPUBuffer;
  canon: GPUBuffer;
  qkvProj: GPUBuffer;
  oProj: GPUBuffer;
  gateUpProj: GPUBuffer;
  downProj: GPUBuffer;
  kCache: GPUBuffer;
  vCache: GPUBuffer;
  qkvHist: GPUBuffer;
  // Pre-baked bind groups for zero per-token allocation
  bgInputRms: GPUBindGroup;
  bgQkv: GPUBindGroup;
  bgCanon: GPUBindGroup;
  bgRope: GPUBindGroup;
  bgAttn: GPUBindGroup;
  bgOProj: GPUBindGroup;
  bgAddOProj: GPUBindGroup;
  bgPostRms: GPUBindGroup;
  bgGateUp: GPUBindGroup;
  bgSwiglu: GPUBindGroup;
  bgDown: GPUBindGroup;
  bgAddDown: GPUBindGroup;
}

function binarySearchKey(keys: BigInt64Array, rows: Uint32Array, q: bigint, oov: number): number {
  if (keys.length === 0) return oov;
  let lo = 0;
  let hi = keys.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (keys[mid] < q) lo = mid + 1;
    else hi = mid;
  }
  return keys[lo] === q ? rows[lo] : oov;
}

export class Boris2WebGpuEngine implements InferenceEngine {
  private device: GPUDevice | null = null;
  private adapterDetails: AdapterDetails | null = null;
  private tokenizer: Boris2Tokenizer | null = null;
  private cfg: Boris2ArchitectureConfig = BORIS2_THINK_MANIFEST.architecture as Boris2ArchitectureConfig;

  private embedTokensCpu: Float32Array | null = null;
  private lmHeadGpu: GPUBuffer | null = null;
  private finalNormGpu: GPUBuffer | null = null;
  private ngramData: {
    bigramKeys: BigInt64Array;
    bigramRows: Uint32Array;
    trigramKeys: BigInt64Array;
    trigramRows: Uint32Array;
    table: Float32Array;
    proj: Float32Array;
  } | null = null;
  private layers: GpuLayerWeights[] = [];

  // Scratch GPU buffers
  private hBuf: GPUBuffer | null = null;
  private normBuf: GPUBuffer | null = null;
  private qkvRawBuf: GPUBuffer | null = null;
  private qkvConvBuf: GPUBuffer | null = null;
  private qVecBuf: GPUBuffer | null = null;
  private attnOutBuf: GPUBuffer | null = null;
  private oProjOutBuf: GPUBuffer | null = null;
  private gateUpBuf: GPUBuffer | null = null;
  private mlpActBuf: GPUBuffer | null = null;
  private downOutBuf: GPUBuffer | null = null;
  private ngramAddBuf: GPUBuffer | null = null;
  private logitsBuf: GPUBuffer | null = null;
  private argmaxCandBuf: GPUBuffer | null = null;
  private argmaxOutBuf: GPUBuffer | null = null;
  private argmaxReadBuf: GPUBuffer | null = null;
  private logitsReadBuf: GPUBuffer | null = null;
  private stepUniformBuf: GPUBuffer | null = null;

  // Immutable parameter uniform buffers & pre-baked global bind groups
  private paramUniforms: GPUBuffer[] = [];
  private bgNgramAdd: GPUBindGroup | null = null;
  private bgFinalRms: GPUBindGroup | null = null;
  private bgLmHead: GPUBindGroup | null = null;
  private bgArgmax1: GPUBindGroup | null = null;
  private bgArgmax2: GPUBindGroup | null = null;

  // Pipelines
  private pRmsnorm!: GPUComputePipeline;
  private pMatvec!: GPUComputePipeline;
  private pSwiglu!: GPUComputePipeline;
  private pAddInplace!: GPUComputePipeline;
  private pArgmax1!: GPUComputePipeline;
  private pArgmax2!: GPUComputePipeline;
  private pCanon!: GPUComputePipeline;
  private pRopeKv!: GPUComputePipeline;
  private pAttn!: GPUComputePipeline;

  private aborted = false;
  private unloading = false;
  private deviceLostCallback?: (reason: string) => void;
  private status: EngineStatus = {
    state: 'uninitialized',
    backend: 'webgpu',
    precision: 'float32',
    kvCacheEnabled: true,
    adapterInfo: null,
  };

  constructor(
    private readonly openSafetensors: () => Promise<{
      sf: SafetensorsFile;
      tokenizer: Boris2Tokenizer;
    }>,
    onDeviceLost?: (reason: string) => void,
    private readonly manifest: ModelManifest = BORIS2_THINK_MANIFEST
  ) {
    this.deviceLostCallback = onDeviceLost;
    if (manifest.architecture.modelType !== 'boris2') {
      throw new Error(`Invalid architecture for Boris2WebGpuEngine: ${manifest.architecture.modelType}`);
    }
    this.cfg = manifest.architecture;
    this.status.modelId = manifest.id;
  }

  private createBufferFromF32(data: Float32Array, usage: GPUBufferUsageFlags): GPUBuffer {
    if (!this.device) throw new Error('No GPUDevice');
    const alignedSize = Math.max(4, (data.byteLength + 3) & ~3);
    const buf = this.device.createBuffer({
      size: alignedSize,
      usage: usage | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    new Float32Array(buf.getMappedRange()).set(data);
    buf.unmap();
    return buf;
  }

  private createEmptyBuffer(byteSize: number, usage: GPUBufferUsageFlags): GPUBuffer {
    if (!this.device) throw new Error('No GPUDevice');
    return this.device.createBuffer({
      size: Math.max(16, (byteSize + 3) & ~3),
      usage,
    });
  }

  private async compilePipelines(): Promise<void> {
    if (!this.device) throw new Error('No GPUDevice');
    const mod1 = this.device.createShaderModule({ code: WGSL_SHADERS });
    const info1 = await mod1.getCompilationInfo();
    const errs1 = info1.messages.filter((m) => m.type === 'error');
    if (errs1.length > 0) {
      throw new Error(`WGSL shader error: ${errs1.map((e) => e.message).join('; ')}`);
    }

    const mod2 = this.device.createShaderModule({ code: WGSL_CANON_ATTN });
    const info2 = await mod2.getCompilationInfo();
    const errs2 = info2.messages.filter((m) => m.type === 'error');
    if (errs2.length > 0) {
      throw new Error(`WGSL attention shader error: ${errs2.map((e) => e.message).join('; ')}`);
    }

    this.pRmsnorm = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mod1, entryPoint: 'rmsnorm' },
    });
    this.pMatvec = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mod1, entryPoint: 'matvec' },
    });
    this.pSwiglu = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mod1, entryPoint: 'swiglu' },
    });
    this.pAddInplace = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mod1, entryPoint: 'add_inplace' },
    });
    this.pArgmax1 = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mod1, entryPoint: 'argmax_stage1' },
    });
    this.pArgmax2 = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mod1, entryPoint: 'argmax_stage2' },
    });
    this.pCanon = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mod2, entryPoint: 'canon_conv' },
    });
    this.pRopeKv = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mod2, entryPoint: 'rope_kv_update' },
    });
    this.pAttn = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mod2, entryPoint: 'attention_step' },
    });
  }

  public async load(onProgress: (p: LoadProgress) => void, signal?: AbortSignal): Promise<void> {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      throw new Error('WebGPU is not available in this browser environment.');
    }

    this.unloading = false;
    this.status = { ...this.status, modelId: this.manifest.id, state: 'loading', error: undefined };

    try {
      if (signal?.aborted) throw new Error('Model loading aborted');
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) {
        throw new Error('No WebGPU adapter found.');
      }

      const minStorage = 67_108_864; // 64 MiB required for embed_tokens.weight
      if (
        adapter.limits.maxStorageBufferBindingSize < minStorage ||
        adapter.limits.maxBufferSize < minStorage ||
        adapter.limits.maxComputeInvocationsPerWorkgroup < 256
      ) {
        throw new Error(
          `WebGPU adapter limits too low (maxStorage=${adapter.limits.maxStorageBufferBindingSize}, maxBuffer=${adapter.limits.maxBufferSize}, maxInvocations=${adapter.limits.maxComputeInvocationsPerWorkgroup}).`
        );
      }

      const info = adapter.info;
      this.adapterDetails = {
        vendor: info?.vendor,
        architecture: info?.architecture,
        device: info?.device,
        description: info?.description,
        isFallbackAdapter: (adapter as unknown as { isFallbackAdapter?: boolean }).isFallbackAdapter,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      };

      // Every Boris-2-Think tensor is <= 64 MiB (embed_tokens is 67,108,864 bytes),
      // so 128 MiB default limits already suffice, and we request up to 256 MiB if supported.
      const maxStorage = Math.min(
        adapter.limits.maxStorageBufferBindingSize,
        256 * 1024 * 1024
      );
      const maxBuf = Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024);

      this.device = await adapter.requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: maxStorage,
          maxBufferSize: maxBuf,
        },
      });

      const createdDevice = this.device;
      createdDevice.lost.then((lostInfo) => {
        if (this.unloading || this.device !== createdDevice || lostInfo.reason === 'destroyed') {
          return;
        }
        const msg = `WebGPU device lost (${lostInfo.reason}): ${lostInfo.message}`;
        this.status = { ...this.status, state: 'error', error: msg };
        this.deviceLostCallback?.(msg);
      });

      if (signal?.aborted) throw new Error('Model loading aborted');
      await this.compilePipelines();
      if (signal?.aborted) throw new Error('Model loading aborted');

      const { sf, tokenizer } = await this.openSafetensors();
      this.tokenizer = tokenizer;
      const cfg = this.cfg;
      const totalSteps = cfg.numHiddenLayers + 3;
      let step = 0;
      const report = (label: string) => {
        step++;
        onProgress({
          stage: 'loading',
          loadedBytes: step,
          totalBytes: totalSteps,
          message: `Uploading weights to WebGPU (${label})`,
        });
      };

      if (signal?.aborted) throw new Error('Model loading aborted');
      const embed = await sf.readFloat32('model.embed_tokens.weight');
      this.embedTokensCpu = embed;
      this.lmHeadGpu = this.createBufferFromF32(embed, GPUBufferUsage.STORAGE);
      const finalNorm = await sf.readFloat32('model.norm.weight');
      this.finalNormGpu = this.createBufferFromF32(finalNorm, GPUBufferUsage.STORAGE);
      report('embeddings');

      if (signal?.aborted) throw new Error('Model loading aborted');
      this.ngramData = {
        bigramKeys: await sf.readInt64AsBigInt('model.ngram.bigram_keys'),
        bigramRows: await sf.readInt64AsUint32('model.ngram.bigram_rows'),
        trigramKeys: await sf.readInt64AsBigInt('model.ngram.trigram_keys'),
        trigramRows: await sf.readInt64AsUint32('model.ngram.trigram_rows'),
        table: await sf.readFloat32('model.ngram.table'),
        proj: await sf.readFloat32('model.ngram.proj'),
      };
      report('ngram');

      const kd = cfg.numKeyValueHeads * cfg.headDim;
      const qd = cfg.numAttentionHeads * cfg.headDim;
      const qkvDim = qd + 2 * kd;
      const H = cfg.hiddenSize;
      const inter = cfg.intermediateSize;
      const kvCacheBytes = cfg.maxPositionEmbeddings * kd * 4;

      // Scratch buffers (allocated before layer bind groups)
      const S = GPUBufferUsage.STORAGE;
      const CD = GPUBufferUsage.COPY_DST;
      const CS = GPUBufferUsage.COPY_SRC;

      this.hBuf = this.createEmptyBuffer(H * 4, S | CD);
      this.normBuf = this.createEmptyBuffer(H * 4, S);
      this.qkvRawBuf = this.createEmptyBuffer(qkvDim * 4, S);
      this.qkvConvBuf = this.createEmptyBuffer(qkvDim * 4, S);
      this.qVecBuf = this.createEmptyBuffer(qd * 4, S);
      this.attnOutBuf = this.createEmptyBuffer(qd * 4, S);
      this.oProjOutBuf = this.createEmptyBuffer(H * 4, S);
      this.gateUpBuf = this.createEmptyBuffer(2 * inter * 4, S);
      this.mlpActBuf = this.createEmptyBuffer(inter * 4, S);
      this.downOutBuf = this.createEmptyBuffer(H * 4, S);
      this.ngramAddBuf = this.createEmptyBuffer(H * 4, S | CD);
      this.logitsBuf = this.createEmptyBuffer(cfg.vocabSize * 4, S | CS);
      this.argmaxCandBuf = this.createEmptyBuffer(256 * 4, S);
      this.argmaxOutBuf = this.createEmptyBuffer(4, S | CS);
      this.argmaxReadBuf = this.createEmptyBuffer(4, GPUBufferUsage.MAP_READ | CD);
      this.logitsReadBuf = this.createEmptyBuffer(cfg.vocabSize * 4, GPUBufferUsage.MAP_READ | CD);
      this.stepUniformBuf = this.createEmptyBuffer(48, GPUBufferUsage.UNIFORM | CD);

      const makeConstUniform = (d0: number, d1: number, f0 = 0): GPUBuffer => {
        const ab = new ArrayBuffer(32);
        const u32 = new Uint32Array(ab);
        const f32 = new Float32Array(ab);
        u32[0] = d0;
        u32[1] = d1;
        f32[4] = f0;
        const buf = this.device!.createBuffer({
          size: 32,
          usage: GPUBufferUsage.UNIFORM,
          mappedAtCreation: true,
        });
        new Uint8Array(buf.getMappedRange()).set(new Uint8Array(ab));
        buf.unmap();
        this.paramUniforms.push(buf);
        return buf;
      };

      const uRmsnorm = makeConstUniform(H, 0, cfg.rmsNormEps);
      const uQkvMatvec = makeConstUniform(qkvDim, H);
      const uOProjMatvec = makeConstUniform(H, qd);
      const uAddHidden = makeConstUniform(H, 0);
      const uGateUpMatvec = makeConstUniform(2 * inter, H);
      const uSwiglu = makeConstUniform(inter, 0);
      const uDownMatvec = makeConstUniform(H, inter);
      const uLmHeadMatvec = makeConstUniform(cfg.vocabSize, H);
      const uArgmax1 = makeConstUniform(cfg.vocabSize, 0);

      const dev = this.device!;
      this.bgNgramAdd = dev.createBindGroup({
        layout: this.pAddInplace.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uAddHidden } },
          { binding: 1, resource: { buffer: this.ngramAddBuf } },
          { binding: 2, resource: { buffer: this.ngramAddBuf } },
          { binding: 3, resource: { buffer: this.hBuf } },
        ],
      });
      this.bgFinalRms = dev.createBindGroup({
        layout: this.pRmsnorm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uRmsnorm } },
          { binding: 1, resource: { buffer: this.hBuf } },
          { binding: 2, resource: { buffer: this.finalNormGpu } },
          { binding: 3, resource: { buffer: this.normBuf } },
        ],
      });
      this.bgLmHead = dev.createBindGroup({
        layout: this.pMatvec.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uLmHeadMatvec } },
          { binding: 1, resource: { buffer: this.lmHeadGpu } },
          { binding: 2, resource: { buffer: this.normBuf } },
          { binding: 3, resource: { buffer: this.logitsBuf } },
        ],
      });
      this.bgArgmax1 = dev.createBindGroup({
        layout: this.pArgmax1.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uArgmax1 } },
          { binding: 1, resource: { buffer: this.logitsBuf } },
          { binding: 3, resource: { buffer: this.argmaxCandBuf } },
        ],
      });
      this.bgArgmax2 = dev.createBindGroup({
        layout: this.pArgmax2.getBindGroupLayout(0),
        entries: [
          { binding: 1, resource: { buffer: this.argmaxCandBuf } },
          { binding: 3, resource: { buffer: this.argmaxOutBuf } },
        ],
      });

      this.layers = [];
      for (let i = 0; i < cfg.numHiddenLayers; i++) {
        if (signal?.aborted) throw new Error('Model loading aborted');
        const p = `model.layers.${i}`;
        const inputNorm = this.createBufferFromF32(
          await sf.readFloat32(`${p}.input_layernorm.weight`),
          GPUBufferUsage.STORAGE
        );
        const postAttnNorm = this.createBufferFromF32(
          await sf.readFloat32(`${p}.post_attention_layernorm.weight`),
          GPUBufferUsage.STORAGE
        );
        const canon = this.createBufferFromF32(
          await sf.readFloat32(`${p}.self_attn.canon`),
          GPUBufferUsage.STORAGE
        );
        const qkvProj = this.createBufferFromF32(
          await sf.readFloat32(`${p}.self_attn.qkv_proj.weight`),
          GPUBufferUsage.STORAGE
        );
        const oProj = this.createBufferFromF32(
          await sf.readFloat32(`${p}.self_attn.o_proj.weight`),
          GPUBufferUsage.STORAGE
        );
        const gateUpProj = this.createBufferFromF32(
          await sf.readFloat32(`${p}.mlp.gate_up_proj.weight`),
          GPUBufferUsage.STORAGE
        );
        const downProj = this.createBufferFromF32(
          await sf.readFloat32(`${p}.mlp.down_proj.weight`),
          GPUBufferUsage.STORAGE
        );
        const kCache = this.createEmptyBuffer(kvCacheBytes, GPUBufferUsage.STORAGE);
        const vCache = this.createEmptyBuffer(kvCacheBytes, GPUBufferUsage.STORAGE);
        const qkvHist = this.createEmptyBuffer(
          2 * qkvDim * 4,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        );

        this.layers.push({
          inputNorm,
          postAttnNorm,
          canon,
          qkvProj,
          oProj,
          gateUpProj,
          downProj,
          kCache,
          vCache,
          qkvHist,
          bgInputRms: dev.createBindGroup({
            layout: this.pRmsnorm.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uRmsnorm } },
              { binding: 1, resource: { buffer: this.hBuf } },
              { binding: 2, resource: { buffer: inputNorm } },
              { binding: 3, resource: { buffer: this.normBuf } },
            ],
          }),
          bgQkv: dev.createBindGroup({
            layout: this.pMatvec.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uQkvMatvec } },
              { binding: 1, resource: { buffer: qkvProj } },
              { binding: 2, resource: { buffer: this.normBuf } },
              { binding: 3, resource: { buffer: this.qkvRawBuf } },
            ],
          }),
          bgCanon: dev.createBindGroup({
            layout: this.pCanon.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.stepUniformBuf } },
              { binding: 1, resource: { buffer: this.qkvRawBuf } },
              { binding: 2, resource: { buffer: canon } },
              { binding: 3, resource: { buffer: qkvHist } },
              { binding: 7, resource: { buffer: this.qkvConvBuf } },
            ],
          }),
          bgRope: dev.createBindGroup({
            layout: this.pRopeKv.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.stepUniformBuf } },
              { binding: 1, resource: { buffer: this.qkvRawBuf } },
              { binding: 3, resource: { buffer: qkvHist } },
              { binding: 4, resource: { buffer: this.qVecBuf } },
              { binding: 5, resource: { buffer: kCache } },
              { binding: 6, resource: { buffer: vCache } },
              { binding: 7, resource: { buffer: this.qkvConvBuf } },
            ],
          }),
          bgAttn: dev.createBindGroup({
            layout: this.pAttn.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.stepUniformBuf } },
              { binding: 4, resource: { buffer: this.qVecBuf } },
              { binding: 5, resource: { buffer: kCache } },
              { binding: 6, resource: { buffer: vCache } },
              { binding: 8, resource: { buffer: this.attnOutBuf } },
            ],
          }),
          bgOProj: dev.createBindGroup({
            layout: this.pMatvec.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uOProjMatvec } },
              { binding: 1, resource: { buffer: oProj } },
              { binding: 2, resource: { buffer: this.attnOutBuf } },
              { binding: 3, resource: { buffer: this.oProjOutBuf } },
            ],
          }),
          bgAddOProj: dev.createBindGroup({
            layout: this.pAddInplace.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uAddHidden } },
              { binding: 1, resource: { buffer: this.oProjOutBuf } },
              { binding: 2, resource: { buffer: this.oProjOutBuf } },
              { binding: 3, resource: { buffer: this.hBuf } },
            ],
          }),
          bgPostRms: dev.createBindGroup({
            layout: this.pRmsnorm.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uRmsnorm } },
              { binding: 1, resource: { buffer: this.hBuf } },
              { binding: 2, resource: { buffer: postAttnNorm } },
              { binding: 3, resource: { buffer: this.normBuf } },
            ],
          }),
          bgGateUp: dev.createBindGroup({
            layout: this.pMatvec.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uGateUpMatvec } },
              { binding: 1, resource: { buffer: gateUpProj } },
              { binding: 2, resource: { buffer: this.normBuf } },
              { binding: 3, resource: { buffer: this.gateUpBuf } },
            ],
          }),
          bgSwiglu: dev.createBindGroup({
            layout: this.pSwiglu.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uSwiglu } },
              { binding: 1, resource: { buffer: this.gateUpBuf } },
              { binding: 3, resource: { buffer: this.mlpActBuf } },
            ],
          }),
          bgDown: dev.createBindGroup({
            layout: this.pMatvec.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uDownMatvec } },
              { binding: 1, resource: { buffer: downProj } },
              { binding: 2, resource: { buffer: this.mlpActBuf } },
              { binding: 3, resource: { buffer: this.downOutBuf } },
            ],
          }),
          bgAddDown: dev.createBindGroup({
            layout: this.pAddInplace.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uAddHidden } },
              { binding: 1, resource: { buffer: this.downOutBuf } },
              { binding: 2, resource: { buffer: this.downOutBuf } },
              { binding: 3, resource: { buffer: this.hBuf } },
            ],
          }),
        });
        report(`layer ${i + 1}/${cfg.numHiddenLayers}`);
      }

      this.status = {
        state: 'ready',
        modelId: this.manifest.id,
        backend: 'webgpu',
        precision: 'float32',
        kvCacheEnabled: true,
        adapterInfo: this.adapterDetails,
        memoryBytesEstimate: 580 * 1024 * 1024 + cfg.numHiddenLayers * kvCacheBytes * 2,
      };
      onProgress({
        stage: 'ready',
        loadedBytes: 1,
        totalBytes: 1,
        message: `${this.manifest.displayName} WebGPU runtime ready`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      await this.unload();
      this.status = { ...this.status, state: 'error', error: msg };
      throw err;
    }
  }

  private writeStepUniform(t: number, docStart: number): void {
    const cfg = this.cfg;
    const pos = t - docStart;
    const ab = new ArrayBuffer(48);
    const u32 = new Uint32Array(ab);
    const f32 = new Float32Array(ab);
    u32[0] = t;
    u32[1] = docStart;
    u32[2] = pos;
    u32[3] = (cfg.numAttentionHeads + 2 * cfg.numKeyValueHeads) * cfg.headDim;
    u32[4] = cfg.numAttentionHeads * cfg.headDim;
    u32[5] = cfg.numKeyValueHeads * cfg.headDim;
    u32[6] = cfg.numAttentionHeads;
    u32[7] = cfg.headDim;
    f32[8] = pos >= 1 ? 1.0 : 0.0;
    f32[9] = pos >= 2 ? 1.0 : 0.0;
    f32[10] = cfg.ropeTheta;
    f32[11] = 1.0 / Math.sqrt(cfg.headDim);
    this.device!.queue.writeBuffer(this.stepUniformBuf!, 0, ab);
  }

  private computeNgramVector(i0: number, i1: number, i2: number, m1: boolean, m2: boolean): Float32Array {
    const ng = this.ngramData!;
    const cfg = this.cfg;
    const V = BigInt(cfg.vocabSize);
    const biRow = m1
      ? binarySearchKey(ng.bigramKeys, ng.bigramRows, BigInt(i1) * V + BigInt(i0), cfg.ngramOovRow)
      : cfg.ngramOovRow;
    const triRow = m2
      ? binarySearchKey(
          ng.trigramKeys,
          ng.trigramRows,
          (BigInt(i2) * V + BigInt(i1)) * V + BigInt(i0),
          cfg.ngramOovRow
        )
      : cfg.ngramOovRow;
    const row = triRow !== cfg.ngramOovRow ? triRow : biRow;
    const out = new Float32Array(cfg.hiddenSize);
    const rank = cfg.ngramRank;
    const tOff = row * rank;
    for (let d = 0; d < cfg.hiddenSize; d++) {
      let s = 0;
      const pOff = d * rank;
      for (let k = 0; k < rank; k++) s += ng.proj[pOff + k] * ng.table[tOff + k];
      out[d] = s;
    }
    return out;
  }

  private encodeOp(
    enc: GPUCommandEncoder,
    pipeline: GPUComputePipeline,
    bg: GPUBindGroup,
    wx: number
  ): void {
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(wx);
    pass.end();
  }

  public async stepForward(
    ids: ArrayLike<number>,
    t: number,
    docStart: number,
    computeLogits: boolean
  ): Promise<void> {
    const dev = this.device;
    if (!dev || !this.hBuf || !this.embedTokensCpu) {
      throw new Error('WebGPU engine not loaded');
    }
    const cfg = this.cfg;
    const H = cfg.hiddenSize;
    const qd = cfg.numAttentionHeads * cfg.headDim;
    const kd = cfg.numKeyValueHeads * cfg.headDim;
    const qkvDim = qd + 2 * kd;
    const inter = cfg.intermediateSize;
    const tokenId = ids[t];
    if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= cfg.vocabSize) {
      throw new Error(`Token ID out of range (${tokenId}) for vocabSize ${cfg.vocabSize}`);
    }
    const pos = t - docStart;

    // Upload embedding vector (2 KB), step uniforms (48 B), and optional N-gram residual (2 KB)
    const embSlice = this.embedTokensCpu.subarray(tokenId * H, (tokenId + 1) * H);
    dev.queue.writeBuffer(this.hBuf, 0, embSlice.buffer, embSlice.byteOffset, embSlice.byteLength);
    this.writeStepUniform(t, docStart);

    if (cfg.ngramInsertAfter < cfg.numHiddenLayers) {
      const ngVec = this.computeNgramVector(
        tokenId,
        t >= 1 ? ids[t - 1] : 0,
        t >= 2 ? ids[t - 2] : 0,
        pos >= 1,
        pos >= 2
      );
      dev.queue.writeBuffer(this.ngramAddBuf!, 0, ngVec.buffer, ngVec.byteOffset, ngVec.byteLength);
    }

    const qkvWg = Math.ceil(qkvDim / 256);
    const addWg = Math.ceil(H / 256);
    const swigluWg = Math.ceil(inter / 256);

    // Encode all 31 layers (+ optional final head) into ONE CommandEncoder and ONE queue.submit
    const enc = dev.createCommandEncoder();

    for (let li = 0; li < cfg.numHiddenLayers; li++) {
      if (li === cfg.ngramInsertAfter && this.bgNgramAdd) {
        this.encodeOp(enc, this.pAddInplace, this.bgNgramAdd, addWg);
      }

      const layer = this.layers[li];

      this.encodeOp(enc, this.pRmsnorm, layer.bgInputRms, 1);
      this.encodeOp(enc, this.pMatvec, layer.bgQkv, qkvDim);
      this.encodeOp(enc, this.pCanon, layer.bgCanon, qkvWg);
      this.encodeOp(enc, this.pRopeKv, layer.bgRope, qkvWg);
      this.encodeOp(enc, this.pAttn, layer.bgAttn, cfg.numAttentionHeads);
      this.encodeOp(enc, this.pMatvec, layer.bgOProj, H);
      this.encodeOp(enc, this.pAddInplace, layer.bgAddOProj, addWg);
      this.encodeOp(enc, this.pRmsnorm, layer.bgPostRms, 1);
      this.encodeOp(enc, this.pMatvec, layer.bgGateUp, 2 * inter);
      this.encodeOp(enc, this.pSwiglu, layer.bgSwiglu, swigluWg);
      this.encodeOp(enc, this.pMatvec, layer.bgDown, H);
      this.encodeOp(enc, this.pAddInplace, layer.bgAddDown, addWg);
    }

    if (computeLogits && this.bgFinalRms && this.bgLmHead) {
      this.encodeOp(enc, this.pRmsnorm, this.bgFinalRms, 1);
      this.encodeOp(enc, this.pMatvec, this.bgLmHead, cfg.vocabSize);
    }

    dev.queue.submit([enc.finish()]);
  }

  public async readArgmaxTokenId(): Promise<number> {
    const dev = this.device;
    const readBuf = this.argmaxReadBuf;
    if (this.unloading || !dev || !this.bgArgmax1 || !this.bgArgmax2 || !this.argmaxOutBuf || !readBuf) {
      throw new Error('WebGPU engine not loaded');
    }
    const enc = dev.createCommandEncoder();
    this.encodeOp(enc, this.pArgmax1, this.bgArgmax1, 128);
    this.encodeOp(enc, this.pArgmax2, this.bgArgmax2, 1);
    enc.copyBufferToBuffer(this.argmaxOutBuf, 0, readBuf, 0, 4);
    dev.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    try {
      if (this.unloading || this.argmaxReadBuf !== readBuf) {
        throw new Error('WebGPU engine unloaded during readback');
      }
      const val = new Uint32Array(readBuf.getMappedRange())[0];
      return val;
    } finally {
      try {
        readBuf.unmap();
      } catch {
        // Buffer may have been destroyed during unload
      }
    }
  }

  public async readLastLogits(): Promise<Float32Array> {
    const dev = this.device;
    const readBuf = this.logitsReadBuf;
    if (this.unloading || !dev || !this.logitsBuf || !readBuf) {
      throw new Error('WebGPU engine not loaded');
    }
    const bytes = this.cfg.vocabSize * 4;
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.logitsBuf, 0, readBuf, 0, bytes);
    dev.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    try {
      if (this.unloading || this.logitsReadBuf !== readBuf) {
        throw new Error('WebGPU engine unloaded during readback');
      }
      const out = new Float32Array(this.cfg.vocabSize);
      out.set(new Float32Array(readBuf.getMappedRange()));
      return out;
    } finally {
      try {
        readBuf.unmap();
      } catch {
        // Buffer may have been destroyed during unload
      }
    }
  }

  public async generate(
    req: GenerateRequest,
    onToken: (t: TokenEvent) => void
  ): Promise<GenerationResult> {
    if (!this.device || !this.tokenizer) {
      throw new Error('WebGPU engine not loaded');
    }
    if (req.promptIds.length === 0) {
      throw new Error('Cannot generate from an empty prompt.');
    }

    this.aborted = false;
    this.status = { ...this.status, state: 'generating', error: undefined };

    const tStart = performance.now();
    let ttftMs = 0;

    const cfg = this.cfg;
    const maxTotal = Math.min(cfg.maxPositionEmbeddings, req.promptIds.length + req.maxNewTokens);
    const maxNew = Math.max(0, maxTotal - req.promptIds.length);
    const ids = [...req.promptIds];
    const generatedIds: number[] = [];
    const matcher = new StopStringMatcher(req.stopStrings);

    let finishReason: GenerationResult['finishReason'] = 'length';
    let rawText = '';
    let emittedRaw = '';
    let emittedClean = '';
    let docStart = 0;

    try {
      for (let t = 0; t < req.promptIds.length; t++) {
        if (this.aborted) {
          finishReason = 'abort';
          break;
        }
        if (t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId)) {
          docStart = t;
        }
        await this.stepForward(ids, t, docStart, t === req.promptIds.length - 1);
        if ((t & 31) === 31 && this.device) {
          await this.device.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 0));
        } else if ((t & 15) === 15) {
          await new Promise((r) => setTimeout(r, 0));
        }
      }

      const decodeStart = performance.now();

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
        if (isGreedy && !hasRepPenalty && (!suppressIds || suppressIds.length === 0)) {
          nextId = await this.readArgmaxTokenId();
        } else if (isGreedy && !hasRepPenalty) {
          const logits = await this.readLastLogits();
          applySuppressedTokensInPlace(logits, suppressIds);
          nextId = argmaxLogits(logits);
        } else {
          const logits = await this.readLastLogits();
          nextId = sampleFromLogits(
            logits,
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
          rawText = this.tokenizer.decode(generatedIds, { skipSpecialTokens: false });
          finishReason = 'stop';
          break;
        }

        rawText = this.tokenizer.decode(generatedIds, { skipSpecialTokens: false });
        // Hold back incomplete multi-byte UTF-8 replacement characters until completed
        const safeText = rawText.endsWith('\uFFFD') ? rawText.replace(/\uFFFD+$/, '') : rawText;
        const delta = safeText.length > emittedRaw.length ? safeText.slice(emittedRaw.length) : '';
        if (delta) emittedRaw = safeText;

        const matchRes = matcher.push(delta);
        if (matchRes.emit) emittedClean += matchRes.emit;

        const elapsedSec = Math.max(0.001, (performance.now() - decodeStart) / 1000);
        const tps = generatedIds.length / elapsedSec;

        if (matchRes.emit || matchRes.matched) {
          onToken({
            tokenId: nextId,
            textDelta: matchRes.emit,
            generatedCount: generatedIds.length,
            tokensPerSec: tps,
          });
        }

        if (matchRes.matched) {
          finishReason = 'stop';
          break;
        }
        if (step + 1 >= maxNew) {
          finishReason = 'length';
          break;
        }
        if (this.aborted) {
          finishReason = 'abort';
          break;
        }

        const t = ids.length - 1;
        if (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId) {
          docStart = t;
        }
        await this.stepForward(ids, t, docStart, true);
      }

      if (this.aborted) finishReason = 'abort';

      if (rawText.length > emittedRaw.length && finishReason !== 'stop') {
        const tailMatch = matcher.push(rawText.slice(emittedRaw.length));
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

      const totalMs = performance.now() - tStart;
      const tps =
        generatedIds.length / Math.max(0.001, (totalMs - Math.max(0, ttftMs)) / 1000 || totalMs / 1000);

      this.status = { ...this.status, state: 'ready', error: undefined };

      return {
        generatedIds,
        rawText,
        cleanText: emittedClean,
        finishReason,
        promptTokens: req.promptIds.length,
        generatedTokens: generatedIds.length,
        ttftMs,
        totalMs,
        tokensPerSec: tps,
        backend: 'webgpu',
        precision: 'float32',
        modelId: this.manifest.id,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (this.status.state !== 'error' && this.device && this.tokenizer) {
        this.status = { ...this.status, state: 'ready', error: undefined };
      } else {
        this.status = {
          ...this.status,
          state: 'error',
          error: msg,
        };
      }
      throw err;
    }
  }

  public async scoreOptions(req: ScoreOptionsRequest): Promise<number[]> {
    if (!this.device || !this.tokenizer) {
      throw new Error('WebGPU engine not loaded');
    }
    if (req.promptIds.length === 0 || req.optionTokenIds.length === 0) {
      return req.optionTokenIds.map(() => 1 / Math.max(1, req.optionTokenIds.length));
    }
    this.aborted = false;
    const cfg = this.cfg;
    const clampedIds =
      req.promptIds.length > cfg.maxPositionEmbeddings
        ? req.promptIds.slice(req.promptIds.length - cfg.maxPositionEmbeddings)
        : req.promptIds;
    let docStart = 0;
    for (let t = 0; t < clampedIds.length; t++) {
      if (this.aborted) {
        return req.optionTokenIds.map(() => 1 / req.optionTokenIds.length);
      }
      if (t === 0 || (cfg.eosResetsContext && clampedIds[t - 1] === cfg.eosTokenId)) {
        docStart = t;
      }
      await this.stepForward(clampedIds, t, docStart, t === clampedIds.length - 1);
      if ((t & 31) === 31 && this.device) {
        await this.device.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 0));
      } else if ((t & 15) === 15) {
        await new Promise((r) => setTimeout(r, 0));
      }
    }
    const logits = await this.readLastLogits();
    const temp = Math.max(0.05, req.temperature ?? 1.0);
    const rawVals = req.optionTokenIds.map((id) => (logits[id] ?? -1e9) / temp);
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
    this.unloading = true;
    this.aborted = false;
    for (const l of this.layers) {
      l.inputNorm.destroy();
      l.postAttnNorm.destroy();
      l.canon.destroy();
      l.qkvProj.destroy();
      l.oProj.destroy();
      l.gateUpProj.destroy();
      l.downProj.destroy();
      l.kCache.destroy();
      l.vCache.destroy();
      l.qkvHist.destroy();
    }
    this.layers = [];

    for (const u of this.paramUniforms) u.destroy();
    this.paramUniforms = [];

    this.bgNgramAdd = null;
    this.bgFinalRms = null;
    this.bgLmHead = null;
    this.bgArgmax1 = null;
    this.bgArgmax2 = null;

    const scratch = [
      this.hBuf,
      this.normBuf,
      this.qkvRawBuf,
      this.qkvConvBuf,
      this.qVecBuf,
      this.attnOutBuf,
      this.oProjOutBuf,
      this.gateUpBuf,
      this.mlpActBuf,
      this.downOutBuf,
      this.ngramAddBuf,
      this.logitsBuf,
      this.argmaxCandBuf,
      this.argmaxOutBuf,
      this.argmaxReadBuf,
      this.logitsReadBuf,
      this.stepUniformBuf,
    ];
    for (const b of scratch) b?.destroy();
    this.hBuf = null;
    this.normBuf = null;
    this.qkvRawBuf = null;
    this.qkvConvBuf = null;
    this.qVecBuf = null;
    this.attnOutBuf = null;
    this.oProjOutBuf = null;
    this.gateUpBuf = null;
    this.mlpActBuf = null;
    this.downOutBuf = null;
    this.ngramAddBuf = null;
    this.logitsBuf = null;
    this.argmaxCandBuf = null;
    this.argmaxOutBuf = null;
    this.argmaxReadBuf = null;
    this.logitsReadBuf = null;
    this.stepUniformBuf = null;

    this.lmHeadGpu?.destroy();
    this.lmHeadGpu = null;
    this.finalNormGpu?.destroy();
    this.finalNormGpu = null;
    this.device?.destroy();
    this.device = null;
    this.tokenizer = null;
    this.embedTokensCpu = null;
    this.ngramData = null;
    this.status = {
      state: 'uninitialized',
      modelId: this.manifest.id,
      backend: 'webgpu',
      precision: 'float32',
      kvCacheEnabled: true,
      adapterInfo: null,
    };
  }

  public getStatus(): EngineStatus {
    return { ...this.status };
  }
}
