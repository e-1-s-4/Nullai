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

import { BORIS2_THINK_MANIFEST, type Boris2ArchitectureConfig } from '../model/manifest';
import type { SafetensorsFile } from './safetensors';
import { Boris2Tokenizer } from './tokenizer';
import { StopStringMatcher } from './stop-matcher';
import type {
  AdapterDetails,
  EngineStatus,
  GenerateRequest,
  GenerationResult,
  InferenceEngine,
  LoadProgress,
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
  private cfg: Boris2ArchitectureConfig = BORIS2_THINK_MANIFEST.architecture;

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
  private hBuf!: GPUBuffer;
  private normBuf!: GPUBuffer;
  private qkvRawBuf!: GPUBuffer;
  private qkvConvBuf!: GPUBuffer;
  private qVecBuf!: GPUBuffer;
  private attnOutBuf!: GPUBuffer;
  private oProjOutBuf!: GPUBuffer;
  private gateUpBuf!: GPUBuffer;
  private mlpActBuf!: GPUBuffer;
  private downOutBuf!: GPUBuffer;
  private ngramAddBuf!: GPUBuffer;
  private logitsBuf!: GPUBuffer;
  private argmaxCandBuf!: GPUBuffer;
  private argmaxOutBuf!: GPUBuffer;
  private argmaxReadBuf!: GPUBuffer;
  private logitsReadBuf!: GPUBuffer;
  private uniformBuf!: GPUBuffer;
  private stepUniformBuf!: GPUBuffer;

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
    onDeviceLost?: (reason: string) => void
  ) {
    this.deviceLostCallback = onDeviceLost;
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

  public async load(onProgress: (p: LoadProgress) => void): Promise<void> {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      throw new Error('WebGPU is not available in this browser environment.');
    }

    this.unloading = false;
    this.status = { ...this.status, state: 'loading', error: undefined };

    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) {
        throw new Error('No WebGPU adapter found.');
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

      this.device.lost.then((lostInfo) => {
        if (this.unloading || lostInfo.reason === 'destroyed') {
          return;
        }
        const msg = `WebGPU device lost (${lostInfo.reason}): ${lostInfo.message}`;
        this.status = { ...this.status, state: 'error', error: msg };
        this.deviceLostCallback?.(msg);
      });

      await this.compilePipelines();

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

      const embed = await sf.readFloat32('model.embed_tokens.weight');
      this.embedTokensCpu = embed;
      this.lmHeadGpu = this.createBufferFromF32(embed, GPUBufferUsage.STORAGE);
      const finalNorm = await sf.readFloat32('model.norm.weight');
      this.finalNormGpu = this.createBufferFromF32(finalNorm, GPUBufferUsage.STORAGE);
      report('embeddings');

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
      const qkvDim = (cfg.numAttentionHeads + 2 * cfg.numKeyValueHeads) * cfg.headDim;
      const kvCacheBytes = cfg.maxPositionEmbeddings * kd * 4;

      this.layers = [];
      for (let i = 0; i < cfg.numHiddenLayers; i++) {
        const p = `model.layers.${i}`;
        this.layers.push({
          inputNorm: this.createBufferFromF32(
            await sf.readFloat32(`${p}.input_layernorm.weight`),
            GPUBufferUsage.STORAGE
          ),
          postAttnNorm: this.createBufferFromF32(
            await sf.readFloat32(`${p}.post_attention_layernorm.weight`),
            GPUBufferUsage.STORAGE
          ),
          canon: this.createBufferFromF32(
            await sf.readFloat32(`${p}.self_attn.canon`),
            GPUBufferUsage.STORAGE
          ),
          qkvProj: this.createBufferFromF32(
            await sf.readFloat32(`${p}.self_attn.qkv_proj.weight`),
            GPUBufferUsage.STORAGE
          ),
          oProj: this.createBufferFromF32(
            await sf.readFloat32(`${p}.self_attn.o_proj.weight`),
            GPUBufferUsage.STORAGE
          ),
          gateUpProj: this.createBufferFromF32(
            await sf.readFloat32(`${p}.mlp.gate_up_proj.weight`),
            GPUBufferUsage.STORAGE
          ),
          downProj: this.createBufferFromF32(
            await sf.readFloat32(`${p}.mlp.down_proj.weight`),
            GPUBufferUsage.STORAGE
          ),
          kCache: this.createEmptyBuffer(kvCacheBytes, GPUBufferUsage.STORAGE),
          vCache: this.createEmptyBuffer(kvCacheBytes, GPUBufferUsage.STORAGE),
          qkvHist: this.createEmptyBuffer(2 * qkvDim * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
        });
        report(`layer ${i + 1}/${cfg.numHiddenLayers}`);
      }

      // Scratch buffers
      const H = cfg.hiddenSize;
      const qd = cfg.numAttentionHeads * cfg.headDim;
      const inter = cfg.intermediateSize;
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
      this.uniformBuf = this.createEmptyBuffer(32, GPUBufferUsage.UNIFORM | CD);
      this.stepUniformBuf = this.createEmptyBuffer(48, GPUBufferUsage.UNIFORM | CD);

      this.status = {
        state: 'ready',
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
        message: 'WebGPU runtime ready',
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.status = { ...this.status, state: 'error', error: msg };
      throw err;
    }
  }

  private writeUniform(d0: number, d1: number, f0 = 0): void {
    const ab = new ArrayBuffer(32);
    const u32 = new Uint32Array(ab);
    const f32 = new Float32Array(ab);
    u32[0] = d0;
    u32[1] = d1;
    f32[4] = f0;
    this.device!.queue.writeBuffer(this.uniformBuf, 0, ab);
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
    this.device!.queue.writeBuffer(this.stepUniformBuf, 0, ab);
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

  private dispatchMatvec(
    wBuf: GPUBuffer,
    xBuf: GPUBuffer,
    yBuf: GPUBuffer,
    rows: number,
    cols: number
  ): void {
    this.writeUniform(rows, cols);
    const enc = this.device!.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pMatvec);
    pass.setBindGroup(
      0,
      this.device!.createBindGroup({
        layout: this.pMatvec.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: wBuf } },
          { binding: 2, resource: { buffer: xBuf } },
          { binding: 3, resource: { buffer: yBuf } },
        ],
      })
    );
    pass.dispatchWorkgroups(rows);
    pass.end();
    this.device!.queue.submit([enc.finish()]);
  }

  private dispatchRmsnorm(xBuf: GPUBuffer, wBuf: GPUBuffer, outBuf: GPUBuffer): void {
    this.writeUniform(this.cfg.hiddenSize, 0, this.cfg.rmsNormEps);
    const enc = this.device!.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pRmsnorm);
    pass.setBindGroup(
      0,
      this.device!.createBindGroup({
        layout: this.pRmsnorm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: xBuf } },
          { binding: 2, resource: { buffer: wBuf } },
          { binding: 3, resource: { buffer: outBuf } },
        ],
      })
    );
    pass.dispatchWorkgroups(1);
    pass.end();
    this.device!.queue.submit([enc.finish()]);
  }

  private dispatchAddInplace(srcBuf: GPUBuffer, targetBuf: GPUBuffer, len: number): void {
    this.writeUniform(len, 0);
    const enc = this.device!.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pAddInplace);
    pass.setBindGroup(
      0,
      this.device!.createBindGroup({
        layout: this.pAddInplace.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: srcBuf } },
          { binding: 2, resource: { buffer: srcBuf } },
          { binding: 3, resource: { buffer: targetBuf } },
        ],
      })
    );
    pass.dispatchWorkgroups(Math.ceil(len / 256));
    pass.end();
    this.device!.queue.submit([enc.finish()]);
  }

  public async stepForward(
    ids: ArrayLike<number>,
    t: number,
    docStart: number,
    computeLogits: boolean
  ): Promise<void> {
    const dev = this.device!;
    const cfg = this.cfg;
    const H = cfg.hiddenSize;
    const qd = cfg.numAttentionHeads * cfg.headDim;
    const kd = cfg.numKeyValueHeads * cfg.headDim;
    const qkvDim = qd + 2 * kd;
    const inter = cfg.intermediateSize;
    const tokenId = ids[t];
    const pos = t - docStart;

    // Upload embedding vector (2 KB)
    const embSlice = this.embedTokensCpu!.subarray(tokenId * H, (tokenId + 1) * H);
    dev.queue.writeBuffer(this.hBuf, 0, embSlice.buffer, embSlice.byteOffset, embSlice.byteLength);

    this.writeStepUniform(t, docStart);

    for (let li = 0; li < cfg.numHiddenLayers; li++) {
      if (li === cfg.ngramInsertAfter) {
        const ngVec = this.computeNgramVector(
          tokenId,
          t >= 1 ? ids[t - 1] : 0,
          t >= 2 ? ids[t - 2] : 0,
          pos >= 1,
          pos >= 2
        );
        dev.queue.writeBuffer(this.ngramAddBuf, 0, ngVec.buffer, ngVec.byteOffset, ngVec.byteLength);
        this.dispatchAddInplace(this.ngramAddBuf, this.hBuf, H);
      }

      const layer = this.layers[li];

      // 1. Input norm + qkv_proj
      this.dispatchRmsnorm(this.hBuf, layer.inputNorm, this.normBuf);
      this.dispatchMatvec(layer.qkvProj, this.normBuf, this.qkvRawBuf, qkvDim, H);

      // 2. Canon + RoPE + KV write + Attention
      const bgCanon = dev.createBindGroup({
        layout: this.pCanon.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.stepUniformBuf } },
          { binding: 1, resource: { buffer: this.qkvRawBuf } },
          { binding: 2, resource: { buffer: layer.canon } },
          { binding: 3, resource: { buffer: layer.qkvHist } },
          { binding: 7, resource: { buffer: this.qkvConvBuf } },
        ],
      });
      const bgRope = dev.createBindGroup({
        layout: this.pRopeKv.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.stepUniformBuf } },
          { binding: 1, resource: { buffer: this.qkvRawBuf } },
          { binding: 3, resource: { buffer: layer.qkvHist } },
          { binding: 4, resource: { buffer: this.qVecBuf } },
          { binding: 5, resource: { buffer: layer.kCache } },
          { binding: 6, resource: { buffer: layer.vCache } },
          { binding: 7, resource: { buffer: this.qkvConvBuf } },
        ],
      });
      const bgAttn = dev.createBindGroup({
        layout: this.pAttn.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.stepUniformBuf } },
          { binding: 4, resource: { buffer: this.qVecBuf } },
          { binding: 5, resource: { buffer: layer.kCache } },
          { binding: 6, resource: { buffer: layer.vCache } },
          { binding: 8, resource: { buffer: this.attnOutBuf } },
        ],
      });

      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pCanon);
      pass.setBindGroup(0, bgCanon);
      pass.dispatchWorkgroups(Math.ceil(qkvDim / 256));

      pass.setPipeline(this.pRopeKv);
      pass.setBindGroup(0, bgRope);
      pass.dispatchWorkgroups(Math.ceil(qkvDim / 256));

      pass.setPipeline(this.pAttn);
      pass.setBindGroup(0, bgAttn);
      pass.dispatchWorkgroups(cfg.numAttentionHeads);
      pass.end();
      dev.queue.submit([enc.finish()]);

      // 3. o_proj + residual
      this.dispatchMatvec(layer.oProj, this.attnOutBuf, this.oProjOutBuf, H, qd);
      this.dispatchAddInplace(this.oProjOutBuf, this.hBuf, H);

      // 4. MLP
      this.dispatchRmsnorm(this.hBuf, layer.postAttnNorm, this.normBuf);
      this.dispatchMatvec(layer.gateUpProj, this.normBuf, this.gateUpBuf, 2 * inter, H);

      this.writeUniform(inter, 0);
      const encMlp = dev.createCommandEncoder();
      const pMlp = encMlp.beginComputePass();
      pMlp.setPipeline(this.pSwiglu);
      pMlp.setBindGroup(
        0,
        dev.createBindGroup({
          layout: this.pSwiglu.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.uniformBuf } },
            { binding: 1, resource: { buffer: this.gateUpBuf } },
            { binding: 3, resource: { buffer: this.mlpActBuf } },
          ],
        })
      );
      pMlp.dispatchWorkgroups(Math.ceil(inter / 256));
      pMlp.end();
      dev.queue.submit([encMlp.finish()]);

      this.dispatchMatvec(layer.downProj, this.mlpActBuf, this.downOutBuf, H, inter);
      this.dispatchAddInplace(this.downOutBuf, this.hBuf, H);
    }

    if (computeLogits) {
      this.dispatchRmsnorm(this.hBuf, this.finalNormGpu!, this.normBuf);
      this.dispatchMatvec(this.lmHeadGpu!, this.normBuf, this.logitsBuf, cfg.vocabSize, H);
    }
  }

  public async readArgmaxTokenId(): Promise<number> {
    const dev = this.device!;
    this.writeUniform(this.cfg.vocabSize, 0);
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pArgmax1);
    pass.setBindGroup(
      0,
      dev.createBindGroup({
        layout: this.pArgmax1.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.logitsBuf } },
          { binding: 3, resource: { buffer: this.argmaxCandBuf } },
        ],
      })
    );
    pass.dispatchWorkgroups(128);

    pass.setPipeline(this.pArgmax2);
    pass.setBindGroup(
      0,
      dev.createBindGroup({
        layout: this.pArgmax2.getBindGroupLayout(0),
        entries: [
          { binding: 1, resource: { buffer: this.argmaxCandBuf } },
          { binding: 3, resource: { buffer: this.argmaxOutBuf } },
        ],
      })
    );
    pass.dispatchWorkgroups(1);
    pass.end();
    enc.copyBufferToBuffer(this.argmaxOutBuf, 0, this.argmaxReadBuf, 0, 4);
    dev.queue.submit([enc.finish()]);

    await this.argmaxReadBuf.mapAsync(GPUMapMode.READ);
    const val = new Uint32Array(this.argmaxReadBuf.getMappedRange())[0];
    this.argmaxReadBuf.unmap();
    return val;
  }

  public async readLastLogits(): Promise<Float32Array> {
    const dev = this.device!;
    const bytes = this.cfg.vocabSize * 4;
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.logitsBuf, 0, this.logitsReadBuf, 0, bytes);
    dev.queue.submit([enc.finish()]);

    await this.logitsReadBuf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(this.cfg.vocabSize);
    out.set(new Float32Array(this.logitsReadBuf.getMappedRange()));
    this.logitsReadBuf.unmap();
    return out;
  }

  public async generate(
    req: GenerateRequest,
    onToken: (t: TokenEvent) => void
  ): Promise<GenerationResult> {
    if (!this.device || !this.tokenizer) {
      throw new Error('WebGPU engine not loaded');
    }

    this.aborted = false;
    this.status = { ...this.status, state: 'generating' };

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
      }

      const decodeStart = performance.now();

      for (let step = 0; step < maxNew && !this.aborted; step++) {
        let nextId: number;
        if (req.temperature <= 0) {
          nextId = await this.readArgmaxTokenId();
        } else {
          const logits = await this.readLastLogits();
          // Top-p sampling on CPU from last position logits only
          let maxL = -Infinity;
          const scaled = new Float32Array(logits.length);
          for (let i = 0; i < logits.length; i++) {
            const v = logits[i] / req.temperature;
            scaled[i] = v;
            if (v > maxL) maxL = v;
          }
          const indexed: Array<{ id: number; p: number }> = [];
          let sum = 0;
          for (let i = 0; i < scaled.length; i++) {
            const p = Math.exp(scaled[i] - maxL);
            sum += p;
            if (p > 1e-7) indexed.push({ id: i, p });
          }
          for (let i = 0; i < indexed.length; i++) indexed[i].p /= sum;
          indexed.sort((a, b) => b.p - a.p);
          let cum = 0;
          let cutoff = indexed.length;
          for (let i = 0; i < indexed.length; i++) {
            cum += indexed[i].p;
            if (cum >= req.topP) {
              cutoff = i + 1;
              break;
            }
          }
          let keptSum = 0;
          for (let i = 0; i < cutoff; i++) keptSum += indexed[i].p;
          let r = Math.random() * keptSum;
          nextId = indexed[0].id;
          for (let i = 0; i < cutoff; i++) {
            r -= indexed[i].p;
            if (r <= 0) {
              nextId = indexed[i].id;
              break;
            }
          }
        }

        if (step === 0) ttftMs = performance.now() - tStart;

        generatedIds.push(nextId);
        ids.push(nextId);

        const prevDecoded = rawText;
        rawText = this.tokenizer.decode(generatedIds, { skipSpecialTokens: false });
        const delta = rawText.slice(prevDecoded.length);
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

        if (nextId === req.eosTokenId || matchRes.matched) {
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

      this.status = { ...this.status, state: 'ready' };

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
      };
    } catch (err) {
      this.status = {
        ...this.status,
        state: 'error',
        error: err instanceof Error ? err.message : String(err),
      };
      throw err;
    }
  }

  public abort(): void {
    this.aborted = true;
  }

  public async unload(): Promise<void> {
    this.unloading = true;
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
    this.lmHeadGpu?.destroy();
    this.finalNormGpu?.destroy();
    this.device?.destroy();
    this.device = null;
    this.embedTokensCpu = null;
    this.ngramData = null;
    this.status = {
      state: 'uninitialized',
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
