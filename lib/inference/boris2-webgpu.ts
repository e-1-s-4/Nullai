/**
 * Boris-2-Think WebGPU (WGSL) F32 Inference Engine.
 *
 * Key design choices:
 * - Pure F32 accumulation and weights for exact parity with Python F32 reference.
 * - vec4<f32> vectorized matvec & batched multi-trajectory matmul_batch for parallel swarm decode.
 * - Every tensor is <= 64 MiB (embed_tokens is 64 MiB; layer weights <= 6.8 MiB),
 *   fitting inside WebGPU default 128 MiB maxStorageBufferBindingSize.
 * - Online softmax attention + KV cache + 2-slot canon qkv_raw history per layer.
 * - Greedy decoding performs argmax on GPU and reads back only 4 bytes (1 u32 token ID).
 * - Validates shader compilation, bind groups, and first dispatch via WebGPU error scopes.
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
  createSeededRandom,
  hasRepetitionDoomLoop,
  isLoopedTokenSequence,
  sampleFromLogits,
} from './sampling';
import type {
  AdapterDetails,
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

const MAX_SWARM_BATCH_SLOTS = 20;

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

// 2. SwiGLU: dim0 = intermediateSize (1664)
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

// 3. Residual add: out[i] = out[i] + a[i], dim0 = len
@compute @workgroup_size(256)
fn add_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.dim0) { return; }
  out[i] = out[i] + a[i];
}

// 4. Argmax stage 1: reduce [vocabSize] -> 128 pairs of (val, idx)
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

// 5. Argmax stage 2: reduce 128 candidates -> single u32 tokenId in out_u32[0]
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

const WGSL_MATVEC = /* wgsl */ `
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
@group(0) @binding(1) var<storage, read> w4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> wg_f32: array<vec4<f32>, 64>;

// Vectorized vec4<f32> multi-row MatVec (4 rows/WG): dim0 = rows, dim1 = cols (multiple of 4)
@compute @workgroup_size(64)
fn matvec(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r0 = wid.x * 4u;
  let rows = u.dim0;
  if (r0 >= rows) { return; }
  let tid = lid.x;
  let cols4 = u.dim1 >> 2u;
  let rowOff0 = r0 * cols4;
  let r1Valid = (r0 + 1u) < rows;
  let r2Valid = (r0 + 2u) < rows;
  let r3Valid = (r0 + 3u) < rows;

  var s0: f32 = 0.0;
  var s1: f32 = 0.0;
  var s2: f32 = 0.0;
  var s3: f32 = 0.0;
  var c = tid;
  loop {
    if (c >= cols4) { break; }
    let xv = x4[c];
    s0 = s0 + dot(w4[rowOff0 + c], xv);
    if (r1Valid) { s1 = s1 + dot(w4[rowOff0 + cols4 + c], xv); }
    if (r2Valid) { s2 = s2 + dot(w4[rowOff0 + 2u * cols4 + c], xv); }
    if (r3Valid) { s3 = s3 + dot(w4[rowOff0 + 3u * cols4 + c], xv); }
    c = c + 64u;
  }
  wg_f32[tid] = vec4<f32>(s0, s1, s2, s3);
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
    let res = wg_f32[0];
    out[r0] = res.x;
    if (r1Valid) { out[r0 + 1u] = res.y; }
    if (r2Valid) { out[r0 + 2u] = res.z; }
    if (r3Valid) { out[r0 + 3u] = res.w; }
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

// Pass A: compute qkvConv = qkvRaw + qkvRaw*w0 + prev1*w1 + prev2*w2 (guarded against NaN*0)
@compute @workgroup_size(256)
fn canon_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= su.qkvDim) { return; }
  let r0 = qkvRaw[c];
  let p1 = select(0.0, qkvHist[c], su.pos >= 1u);
  let p2 = select(0.0, qkvHist[su.qkvDim + c], su.pos >= 2u);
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
    let lc = c - su.qd - su.kd;
    vCache[su.t * su.kd + lc] = qkvConv[c];
  }
}

// Pass C: Online-softmax causal attention across [docStart .. t] (4-step unrolled dot reduction)
@group(0) @binding(8) var<storage, read_write> attnOut: array<f32>;
var<workgroup> dot_wg: array<f32, 64>;
var<workgroup> dot4_wg: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn attention_step(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let head = wid.x;
  let j = lid.x;
  let nKvHead = max(1u, su.kd / su.headDim);
  let kvRatio = max(1u, su.nHead / nKvHead);
  let kvHead = head / kvRatio;
  let qOff = head * su.headDim;
  let kvOff = kvHead * su.headDim;
  let qVal = qVec[qOff + j];

  var maxScore: f32 = 0.0;
  var sumExp: f32 = 0.0;
  var acc: f32 = 0.0;

  var s = su.docStart;
  loop {
    if (s + 3u > su.t) { break; }
    let b0 = s * su.kd + kvOff + j;
    let b1 = (s + 1u) * su.kd + kvOff + j;
    let b2 = (s + 2u) * su.kd + kvOff + j;
    let b3 = (s + 3u) * su.kd + kvOff + j;
    dot4_wg[j] = vec4<f32>(
      qVal * kCache[b0],
      qVal * kCache[b1],
      qVal * kCache[b2],
      qVal * kCache[b3]
    );
    workgroupBarrier();

    var stride = 32u;
    loop {
      if (stride == 0u) { break; }
      if (j < stride) {
        dot4_wg[j] = dot4_wg[j] + dot4_wg[j + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }

    let scores = dot4_wg[0] * su.attnScale;
    let v0 = vCache[b0];
    let v1 = vCache[b1];
    let v2 = vCache[b2];
    let v3 = vCache[b3];
    workgroupBarrier();

    if (s == su.docStart) {
      maxScore = scores.x;
      sumExp = 1.0;
      acc = v0;
    } else {
      let newMax = max(maxScore, scores.x);
      let alpha = exp(maxScore - newMax);
      let beta = exp(scores.x - newMax);
      acc = acc * alpha + beta * v0;
      sumExp = sumExp * alpha + beta;
      maxScore = newMax;
    }
    {
      let newMax = max(maxScore, scores.y);
      let alpha = exp(maxScore - newMax);
      let beta = exp(scores.y - newMax);
      acc = acc * alpha + beta * v1;
      sumExp = sumExp * alpha + beta;
      maxScore = newMax;
    }
    {
      let newMax = max(maxScore, scores.z);
      let alpha = exp(maxScore - newMax);
      let beta = exp(scores.z - newMax);
      acc = acc * alpha + beta * v2;
      sumExp = sumExp * alpha + beta;
      maxScore = newMax;
    }
    {
      let newMax = max(maxScore, scores.w);
      let alpha = exp(maxScore - newMax);
      let beta = exp(scores.w - newMax);
      acc = acc * alpha + beta * v3;
      sumExp = sumExp * alpha + beta;
      maxScore = newMax;
    }

    s = s + 4u;
  }

  loop {
    if (s > su.t) { break; }
    let kvBase = s * su.kd + kvOff;
    dot_wg[j] = qVal * kCache[kvBase + j];
    workgroupBarrier();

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
    let vVal = vCache[kvBase + j];
    if (s == su.docStart) {
      maxScore = score;
      sumExp = 1.0;
      acc = vVal;
    } else {
      let newMax = max(maxScore, score);
      let alpha = exp(maxScore - newMax);
      let beta = exp(score - newMax);
      acc = acc * alpha + beta * vVal;
      sumExp = sumExp * alpha + beta;
      maxScore = newMax;
    }

    workgroupBarrier();
    s = s + 1u;
  }

  attnOut[qOff + j] = acc / sumExp;
}
`;

const WGSL_MATMUL_BATCH = /* wgsl */ `
struct OpUniforms {
  rows: u32,
  cols: u32,
  pad0: u32,
  pad1: u32,
};

struct BatchCtrl {
  batchSize: u32,
  activeMask: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> op: OpUniforms;
@group(0) @binding(1) var<storage, read> w4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> ctrl: BatchCtrl;

var<workgroup> wg_batch: array<f32, 1280>; // 20 * 64 floats = 5120 bytes

@compute @workgroup_size(64)
fn matmul_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= op.rows) { return; }
  let tid = lid.x;
  let cols4 = op.cols >> 2u;
  let rowOff4 = row * cols4;
  let B = min(ctrl.batchSize, 20u);

  var acc: array<f32, 20>;
  for (var b: u32 = 0u; b < B; b = b + 1u) {
    acc[b] = 0.0;
  }

  var c = tid;
  loop {
    if (c >= cols4) { break; }
    let wv = w4[rowOff4 + c];
    for (var b: u32 = 0u; b < B; b = b + 1u) {
      if (((ctrl.activeMask >> b) & 1u) != 0u) {
        acc[b] = acc[b] + dot(wv, x4[b * cols4 + c]);
      }
    }
    c = c + 64u;
  }

  for (var b: u32 = 0u; b < B; b = b + 1u) {
    wg_batch[b * 64u + tid] = acc[b];
  }
  workgroupBarrier();

  var stride = 32u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      for (var b: u32 = 0u; b < B; b = b + 1u) {
        if (((ctrl.activeMask >> b) & 1u) != 0u) {
          let base = b * 64u;
          wg_batch[base + tid] = wg_batch[base + tid] + wg_batch[base + tid + stride];
        }
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (tid < B) {
    if (((ctrl.activeMask >> tid) & 1u) != 0u) {
      out[tid * op.rows + row] = wg_batch[tid * 64u];
    }
  }
}
`;

const WGSL_BORIS_BATCH_HDR = /* wgsl */ `
struct BatchSlotInfo {
  t: u32,
  docStart: u32,
  pos: u32,
  isActive: u32,
};

struct BatchStepUniforms {
  qkvDim: u32,
  qd: u32,
  kd: u32,
  nHead: u32,
  headDim: u32,
  hiddenSize: u32,
  interSize: u32,
  kvCap: u32,
  batchSize: u32,
  activeMask: u32,
  pad0: u32,
  pad1: u32,
  ropeTheta: f32,
  attnScale: f32,
  eps: f32,
  pad2: f32,
  slots: array<BatchSlotInfo, 20>,
};
`;

const WGSL_BORIS_ELEM_BATCH = WGSL_BORIS_BATCH_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> bsu: BatchStepUniforms;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> bVec: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> wg_f32: array<f32, 256>;

@compute @workgroup_size(256)
fn rmsnorm_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b = wid.y;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u) { return; }
  let tid = lid.x;
  let dim = bsu.hiddenSize;
  let off = b * dim;

  var ss: f32 = 0.0;
  var i = tid;
  loop {
    if (i >= dim) { break; }
    let v = a[off + i];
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

  let scale = inverseSqrt(wg_f32[0] / f32(dim) + bsu.eps);
  i = tid;
  loop {
    if (i >= dim) { break; }
    out[off + i] = a[off + i] * scale * bVec[i];
    i = i + 256u;
  }
}

@compute @workgroup_size(256)
fn swiglu_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  let b = gid.y;
  let inter = bsu.interSize;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u || j >= inter) { return; }
  let inBase = b * (2u * inter);
  let outBase = b * inter;
  let g = a[inBase + j];
  let up = a[inBase + inter + j];
  out[outBase + j] = (g / (1.0 + exp(-g))) * up;
}

@compute @workgroup_size(256)
fn add_inplace_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let b = gid.y;
  let dim = bsu.hiddenSize;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u || i >= dim) { return; }
  let off = b * dim + i;
  out[off] = out[off] + a[off];
}
`;

const WGSL_BORIS_CANON_ATTN_BATCH = WGSL_BORIS_BATCH_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> bsu: BatchStepUniforms;
@group(0) @binding(1) var<storage, read> qkvRaw: array<f32>;
@group(0) @binding(2) var<storage, read> canon: array<f32>;
@group(0) @binding(3) var<storage, read_write> qkvHist: array<f32>;
@group(0) @binding(4) var<storage, read_write> qVec: array<f32>;
@group(0) @binding(5) var<storage, read_write> kCache: array<f32>;
@group(0) @binding(6) var<storage, read_write> vCache: array<f32>;
@group(0) @binding(7) var<storage, read_write> qkvConv: array<f32>;
@group(0) @binding(8) var<storage, read_write> attnOut: array<f32>;

var<workgroup> dot_wg: array<f32, 64>;
var<workgroup> dot4_wg: array<vec4<f32>, 64>;

@compute @workgroup_size(256)
fn canon_conv_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let b = gid.y;
  let qkvDim = bsu.qkvDim;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u || c >= qkvDim) { return; }

  let pos = bsu.slots[b].pos;
  let qOff = b * qkvDim;
  let histOff = b * (2u * qkvDim);
  let r0 = qkvRaw[qOff + c];
  let p1 = select(0.0, qkvHist[histOff + c], pos >= 1u);
  let p2 = select(0.0, qkvHist[histOff + qkvDim + c], pos >= 2u);
  let w0 = canon[c * 3u];
  let w1 = canon[c * 3u + 1u];
  let w2 = canon[c * 3u + 2u];
  qkvConv[qOff + c] = r0 + r0 * w0 + p1 * w1 + p2 * w2;
}

@compute @workgroup_size(256)
fn rope_kv_update_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let b = gid.y;
  let qkvDim = bsu.qkvDim;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u || c >= qkvDim) { return; }

  let qOff = b * qkvDim;
  let histOff = b * (2u * qkvDim);
  qkvHist[histOff + qkvDim + c] = qkvHist[histOff + c];
  qkvHist[histOff + c] = qkvRaw[qOff + c];

  let slotT = bsu.slots[b].t;
  let pos = bsu.slots[b].pos;
  let halfHd = bsu.headDim >> 1u;
  let kvSlotOff = b * bsu.kvCap * bsu.kd;

  if (c < bsu.qd) {
    let head = c / bsu.headDim;
    let d = c % bsu.headDim;
    let pairIdx = d % halfHd;
    let inv = 1.0 / pow(bsu.ropeTheta, f32(2u * pairIdx) / f32(bsu.headDim));
    let ang = f32(pos) * inv;
    let cs = cos(ang);
    let sn = sin(ang);
    let base = qOff + head * bsu.headDim + pairIdx;
    let av = qkvConv[base];
    let bv = qkvConv[base + halfHd];
    qVec[b * bsu.qd + c] = select(av * sn + bv * cs, av * cs - bv * sn, d < halfHd);
  } else if (c < bsu.qd + bsu.kd) {
    let lc = c - bsu.qd;
    let head = lc / bsu.headDim;
    let d = lc % bsu.headDim;
    let pairIdx = d % halfHd;
    let inv = 1.0 / pow(bsu.ropeTheta, f32(2u * pairIdx) / f32(bsu.headDim));
    let ang = f32(pos) * inv;
    let cs = cos(ang);
    let sn = sin(ang);
    let base = qOff + bsu.qd + head * bsu.headDim + pairIdx;
    let av = qkvConv[base];
    let bv = qkvConv[base + halfHd];
    kCache[kvSlotOff + slotT * bsu.kd + lc] = select(av * sn + bv * cs, av * cs - bv * sn, d < halfHd);
  } else {
    let lc = c - bsu.qd - bsu.kd;
    vCache[kvSlotOff + slotT * bsu.kd + lc] = qkvConv[qOff + c];
  }
}

@compute @workgroup_size(64)
fn attention_step_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let head = wid.x;
  let b = wid.y;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u) { return; }
  let j = lid.x;

  let nKvHead = max(1u, bsu.kd / bsu.headDim);
  let kvRatio = max(1u, bsu.nHead / nKvHead);
  let kvHead = head / kvRatio;
  let qOff = head * bsu.headDim;
  let kvOff = kvHead * bsu.headDim;
  let qVal = qVec[b * bsu.qd + qOff + j];

  let slotT = bsu.slots[b].t;
  let docStart = bsu.slots[b].docStart;
  let kvSlotOff = b * bsu.kvCap * bsu.kd;

  var maxScore: f32 = 0.0;
  var sumExp: f32 = 0.0;
  var acc: f32 = 0.0;

  var s = docStart;
  loop {
    if (s + 3u > slotT) { break; }
    let b0 = kvSlotOff + s * bsu.kd + kvOff + j;
    let b1 = b0 + bsu.kd;
    let b2 = b1 + bsu.kd;
    let b3 = b2 + bsu.kd;
    dot4_wg[j] = vec4<f32>(
      qVal * kCache[b0],
      qVal * kCache[b1],
      qVal * kCache[b2],
      qVal * kCache[b3]
    );
    workgroupBarrier();

    var stride = 32u;
    loop {
      if (stride == 0u) { break; }
      if (j < stride) {
        dot4_wg[j] = dot4_wg[j] + dot4_wg[j + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }

    let scores = dot4_wg[0] * bsu.attnScale;
    let v0 = vCache[b0];
    let v1 = vCache[b1];
    let v2 = vCache[b2];
    let v3 = vCache[b3];
    workgroupBarrier();

    if (s == docStart) {
      maxScore = scores.x;
      sumExp = 1.0;
      acc = v0;
    } else {
      let newMax = max(maxScore, scores.x);
      let alpha = exp(maxScore - newMax);
      let beta = exp(scores.x - newMax);
      acc = acc * alpha + beta * v0;
      sumExp = sumExp * alpha + beta;
      maxScore = newMax;
    }
    {
      let newMax = max(maxScore, scores.y);
      let alpha = exp(maxScore - newMax);
      let beta = exp(scores.y - newMax);
      acc = acc * alpha + beta * v1;
      sumExp = sumExp * alpha + beta;
      maxScore = newMax;
    }
    {
      let newMax = max(maxScore, scores.z);
      let alpha = exp(maxScore - newMax);
      let beta = exp(scores.z - newMax);
      acc = acc * alpha + beta * v2;
      sumExp = sumExp * alpha + beta;
      maxScore = newMax;
    }
    {
      let newMax = max(maxScore, scores.w);
      let alpha = exp(maxScore - newMax);
      let beta = exp(scores.w - newMax);
      acc = acc * alpha + beta * v3;
      sumExp = sumExp * alpha + beta;
      maxScore = newMax;
    }

    s = s + 4u;
  }

  loop {
    if (s > slotT) { break; }
    let kvBase = kvSlotOff + s * bsu.kd + kvOff;
    dot_wg[j] = qVal * kCache[kvBase + j];
    workgroupBarrier();

    var stride = 32u;
    loop {
      if (stride == 0u) { break; }
      if (j < stride) {
        dot_wg[j] = dot_wg[j] + dot_wg[j + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }

    let score = dot_wg[0] * bsu.attnScale;
    let vVal = vCache[kvBase + j];
    if (s == docStart) {
      maxScore = score;
      sumExp = 1.0;
      acc = vVal;
    } else {
      let newMax = max(maxScore, score);
      let alpha = exp(maxScore - newMax);
      let beta = exp(score - newMax);
      acc = acc * alpha + beta * vVal;
      sumExp = sumExp * alpha + beta;
      maxScore = newMax;
    }

    workgroupBarrier();
    s = s + 1u;
  }

  attnOut[b * bsu.qd + qOff + j] = acc / sumExp;
}
`;

const WGSL_SUPPRESS = /* wgsl */ `
struct SuppressUniforms {
  count: u32,
  vocabSize: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> su: SuppressUniforms;
@group(0) @binding(1) var<storage, read> suppress_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> logits: array<f32>;

@compute @workgroup_size(64)
fn suppress_logits(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= su.count) { return; }
  let tok = suppress_ids[idx];
  if (tok < su.vocabSize) {
    logits[tok] = -3.402823e+38;
  }
}
`;

const WGSL_ARGMAX_BATCH = /* wgsl */ `
struct ArgmaxBatchUniforms {
  vocabSize: u32,
  batchSize: u32,
  activeMask: u32,
  count: u32,
};

@group(0) @binding(0) var<uniform> abu: ArgmaxBatchUniforms;
@group(0) @binding(1) var<storage, read> suppress_ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> logits: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_u32: array<u32>;

var<workgroup> wg_f32: array<f32, 256>;
var<workgroup> wg_u32: array<u32, 256>;

@compute @workgroup_size(64)
fn suppress_logits_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let b = gid.y;
  if (b >= abu.batchSize || ((abu.activeMask >> b) & 1u) == 0u || idx >= abu.count) { return; }
  let tok = suppress_ids[idx];
  if (tok < abu.vocabSize) {
    logits[b * abu.vocabSize + tok] = -3.402823e+38;
  }
}

@compute @workgroup_size(256)
fn argmax_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b = wid.x;
  if (b >= abu.batchSize || ((abu.activeMask >> b) & 1u) == 0u) { return; }
  let tid = lid.x;
  let len = abu.vocabSize;
  let base = b * len;

  var bestVal: f32 = -3.402823e+38;
  var bestIdx: u32 = 0u;
  var i = tid;
  loop {
    if (i >= len) { break; }
    let v = logits[base + i];
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i;
    }
    i = i + 256u;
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
    out_u32[b] = wg_u32[0];
  }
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
  private suppressUniformBuf: GPUBuffer | null = null;
  private suppressIdsBuf: GPUBuffer | null = null;
  private suppressIdsCapacity = 0;
  private cachedSuppressKey = '';
  private cachedSuppressCount = 0;
  private bgSuppress: GPUBindGroup | null = null;

  // Reusable Swarm GPU workspace across waves & multi-round tool calls
  private swarmWorkspace: {
    capB: number;
    capKv: number;
    ownedBufs: GPUBuffer[];
    batchCtrlBuf: GPUBuffer;
    batchStepUniformBuf: GPUBuffer;
    argmaxBatchUniformBuf: GPUBuffer;
    hBatchBuf: GPUBuffer;
    normBatchBuf: GPUBuffer;
    qkvRawBatchBuf: GPUBuffer;
    qkvConvBatchBuf: GPUBuffer;
    qVecBatchBuf: GPUBuffer;
    attnOutBatchBuf: GPUBuffer;
    oProjOutBatchBuf: GPUBuffer;
    gateUpBatchBuf: GPUBuffer;
    mlpActBatchBuf: GPUBuffer;
    downOutBatchBuf: GPUBuffer;
    ngramBatchBuf: GPUBuffer;
    logitsBatchBuf: GPUBuffer;
    logitsBatchReadBuf: GPUBuffer;
    argmaxBatchOutBuf: GPUBuffer;
    argmaxBatchReadBuf: GPUBuffer;
    batchSuppressIdsBuf: GPUBuffer | null;
    batchSuppressCap: number;
    cachedBatchSuppressKey: string;
    bgSuppressBatch: GPUBindGroup | null;
    bgArgmaxBatch: GPUBindGroup;
    bgNgramAddBatch: GPUBindGroup;
    bgFinalRmsBatch: GPUBindGroup;
    bgLmHeadBatch: GPUBindGroup;
    batchLayers: Array<{
      kCacheBatch: GPUBuffer;
      vCacheBatch: GPUBuffer;
      qkvHistBatch: GPUBuffer;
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
    }>;
    hHost: Float32Array;
    ngHost: Float32Array;
    ctrlAb: ArrayBuffer;
    ctrlU32: Uint32Array;
    stepAb: ArrayBuffer;
    stepU32: Uint32Array;
    stepF32: Float32Array;
    argmaxAb: ArrayBuffer;
    argmaxU32: Uint32Array;
  } | null = null;

  // Single-stream Pipelines
  private pRmsnorm!: GPUComputePipeline;
  private pMatvec!: GPUComputePipeline;
  private pSwiglu!: GPUComputePipeline;
  private pAddInplace!: GPUComputePipeline;
  private pArgmax1!: GPUComputePipeline;
  private pArgmax2!: GPUComputePipeline;
  private pSuppress!: GPUComputePipeline;
  private pCanon!: GPUComputePipeline;
  private pRopeKv!: GPUComputePipeline;
  private pAttn!: GPUComputePipeline;

  // Batched Swarm Pipelines
  private pMatmulBatch!: GPUComputePipeline;
  private pRmsnormBatch!: GPUComputePipeline;
  private pSwigluBatch!: GPUComputePipeline;
  private pAddInplaceBatch!: GPUComputePipeline;
  private pCanonBatch!: GPUComputePipeline;
  private pRopeKvBatch!: GPUComputePipeline;
  private pAttnBatch!: GPUComputePipeline;
  private pSuppressBatch!: GPUComputePipeline;
  private pArgmaxBatch!: GPUComputePipeline;

  // Pre-allocated host scratch buffers to avoid per-token GC allocations
  private stepUniformAb = new ArrayBuffer(48);
  private stepUniformU32 = new Uint32Array(this.stepUniformAb);
  private stepUniformF32 = new Float32Array(this.stepUniformAb);
  private suppressUniformAb = new ArrayBuffer(16);
  private suppressUniformU32 = new Uint32Array(this.suppressUniformAb);
  private ngramHostScratch = new Float32Array(512);

  private validatedFirstDispatch = false;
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

  private async compileModule(code: string, label: string): Promise<GPUShaderModule> {
    const dev = this.device!;
    const mod = dev.createShaderModule({ code });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length > 0) {
      throw new Error(`WGSL ${label} shader error: ${errs.map((e) => e.message).join('; ')}`);
    }
    return mod;
  }

  private async compilePipelines(): Promise<void> {
    if (!this.device) throw new Error('No GPUDevice');
    const dev = this.device;

    const modCommon = await this.compileModule(WGSL_SHADERS, 'common');
    const modMatvec = await this.compileModule(WGSL_MATVEC, 'matvec');
    const modAttn = await this.compileModule(WGSL_CANON_ATTN, 'canon_attn');
    const modMatmulBatch = await this.compileModule(WGSL_MATMUL_BATCH, 'matmul_batch');
    const modElemBatch = await this.compileModule(WGSL_BORIS_ELEM_BATCH, 'elem_batch');
    const modAttnBatch = await this.compileModule(WGSL_BORIS_CANON_ATTN_BATCH, 'canon_attn_batch');
    const modSuppress = await this.compileModule(WGSL_SUPPRESS, 'suppress');
    const modArgmaxBatch = await this.compileModule(WGSL_ARGMAX_BATCH, 'argmax_batch');

    this.pRmsnorm = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modCommon, entryPoint: 'rmsnorm' },
    });
    this.pMatvec = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modMatvec, entryPoint: 'matvec' },
    });
    this.pSwiglu = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modCommon, entryPoint: 'swiglu' },
    });
    this.pAddInplace = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modCommon, entryPoint: 'add_inplace' },
    });
    this.pArgmax1 = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modCommon, entryPoint: 'argmax_stage1' },
    });
    this.pArgmax2 = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modCommon, entryPoint: 'argmax_stage2' },
    });
    this.pSuppress = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modSuppress, entryPoint: 'suppress_logits' },
    });
    this.pCanon = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modAttn, entryPoint: 'canon_conv' },
    });
    this.pRopeKv = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modAttn, entryPoint: 'rope_kv_update' },
    });
    this.pAttn = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modAttn, entryPoint: 'attention_step' },
    });

    this.pMatmulBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modMatmulBatch, entryPoint: 'matmul_batch' },
    });
    this.pRmsnormBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modElemBatch, entryPoint: 'rmsnorm_batch' },
    });
    this.pSwigluBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modElemBatch, entryPoint: 'swiglu_batch' },
    });
    this.pAddInplaceBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modElemBatch, entryPoint: 'add_inplace_batch' },
    });
    this.pCanonBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modAttnBatch, entryPoint: 'canon_conv_batch' },
    });
    this.pRopeKvBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modAttnBatch, entryPoint: 'rope_kv_update_batch' },
    });
    this.pAttnBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modAttnBatch, entryPoint: 'attention_step_batch' },
    });
    this.pSuppressBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modArgmaxBatch, entryPoint: 'suppress_logits_batch' },
    });
    this.pArgmaxBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: modArgmaxBatch, entryPoint: 'argmax_batch' },
    });
  }

  public async load(onProgress: (p: LoadProgress) => void, signal?: AbortSignal): Promise<void> {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      throw new Error('WebGPU is not available in this browser environment.');
    }

    this.unloading = false;
    this.validatedFirstDispatch = false;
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

      createdDevice.pushErrorScope('validation');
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
      this.suppressUniformBuf = this.createEmptyBuffer(16, GPUBufferUsage.UNIFORM | CD);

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
          S
        );
        const postAttnNorm = this.createBufferFromF32(
          await sf.readFloat32(`${p}.post_attention_layernorm.weight`),
          S
        );
        const canon = this.createBufferFromF32(
          await sf.readFloat32(`${p}.self_attn.canon`),
          S
        );
        const qkvProj = this.createBufferFromF32(
          await sf.readFloat32(`${p}.self_attn.qkv_proj.weight`),
          S
        );
        const oProj = this.createBufferFromF32(
          await sf.readFloat32(`${p}.self_attn.o_proj.weight`),
          S
        );
        const gateUpProj = this.createBufferFromF32(
          await sf.readFloat32(`${p}.mlp.gate_up_proj.weight`),
          S
        );
        const downProj = this.createBufferFromF32(
          await sf.readFloat32(`${p}.mlp.down_proj.weight`),
          S
        );
        const kCache = this.createEmptyBuffer(kvCacheBytes, S | CS | CD);
        const vCache = this.createEmptyBuffer(kvCacheBytes, S | CS | CD);
        const qkvHist = this.createEmptyBuffer(2 * qkvDim * 4, S | CS | CD);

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
              { binding: 3, resource: { buffer: this.hBuf } },
            ],
          }),
        });
        report(`layer ${i + 1}/${cfg.numHiddenLayers}`);
      }

      const loadValErr = await createdDevice.popErrorScope();
      if (loadValErr) {
        throw new Error(`WebGPU validation error during setup: ${loadValErr.message}`);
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
    const u32 = this.stepUniformU32;
    const f32 = this.stepUniformF32;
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
    this.device!.queue.writeBuffer(this.stepUniformBuf!, 0, this.stepUniformAb);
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
    if (this.ngramHostScratch.length !== cfg.hiddenSize) {
      this.ngramHostScratch = new Float32Array(cfg.hiddenSize);
    }
    const out = this.ngramHostScratch;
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

  private dispatchOp(
    pass: GPUComputePassEncoder,
    pipeline: GPUComputePipeline,
    bg: GPUBindGroup,
    wx: number,
    wy = 1
  ): void {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(wx, wy);
  }

  private prepareStepForward(
    ids: ArrayLike<number>,
    t: number,
    docStart: number
  ): void {
    const dev = this.device!;
    const cfg = this.cfg;
    const H = cfg.hiddenSize;
    const tokenId = ids[t];
    if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= cfg.vocabSize) {
      throw new Error(`Token ID out of range (${tokenId}) for vocabSize ${cfg.vocabSize}`);
    }
    const pos = t - docStart;

    const embSlice = this.embedTokensCpu!.subarray(tokenId * H, (tokenId + 1) * H);
    dev.queue.writeBuffer(this.hBuf!, 0, embSlice.buffer, embSlice.byteOffset, embSlice.byteLength);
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
  }

  private encodeStepForward(
    enc: GPUCommandEncoder,
    computeLogits: boolean,
    suppressCount = 0,
    copyArgmax = false,
    copyLogits = false
  ): void {
    const cfg = this.cfg;
    const H = cfg.hiddenSize;
    const qd = cfg.numAttentionHeads * cfg.headDim;
    const kd = cfg.numKeyValueHeads * cfg.headDim;
    const qkvDim = qd + 2 * kd;
    const inter = cfg.intermediateSize;

    const qkvWg = Math.ceil(qkvDim / 256);
    const addWg = Math.ceil(H / 256);
    const swigluWg = Math.ceil(inter / 256);
    const qkvMvWg = Math.ceil(qkvDim / 4);
    const hMvWg = Math.ceil(H / 4);
    const gateUpMvWg = Math.ceil((2 * inter) / 4);

    const pass = enc.beginComputePass();

    for (let li = 0; li < cfg.numHiddenLayers; li++) {
      if (li === cfg.ngramInsertAfter && this.bgNgramAdd) {
        this.dispatchOp(pass, this.pAddInplace, this.bgNgramAdd, addWg);
      }

      const layer = this.layers[li];

      this.dispatchOp(pass, this.pRmsnorm, layer.bgInputRms, 1);
      this.dispatchOp(pass, this.pMatvec, layer.bgQkv, qkvMvWg);
      this.dispatchOp(pass, this.pCanon, layer.bgCanon, qkvWg);
      this.dispatchOp(pass, this.pRopeKv, layer.bgRope, qkvWg);
      this.dispatchOp(pass, this.pAttn, layer.bgAttn, cfg.numAttentionHeads);
      this.dispatchOp(pass, this.pMatvec, layer.bgOProj, hMvWg);
      this.dispatchOp(pass, this.pAddInplace, layer.bgAddOProj, addWg);
      this.dispatchOp(pass, this.pRmsnorm, layer.bgPostRms, 1);
      this.dispatchOp(pass, this.pMatvec, layer.bgGateUp, gateUpMvWg);
      this.dispatchOp(pass, this.pSwiglu, layer.bgSwiglu, swigluWg);
      this.dispatchOp(pass, this.pMatvec, layer.bgDown, hMvWg);
      this.dispatchOp(pass, this.pAddInplace, layer.bgAddDown, addWg);
    }

    if (computeLogits && this.bgFinalRms && this.bgLmHead) {
      this.dispatchOp(pass, this.pRmsnorm, this.bgFinalRms, 1);
      this.dispatchOp(pass, this.pMatvec, this.bgLmHead, Math.ceil(cfg.vocabSize / 4));
      if (copyArgmax && this.bgArgmax1 && this.bgArgmax2) {
        if (suppressCount > 0 && this.bgSuppress) {
          this.dispatchOp(pass, this.pSuppress, this.bgSuppress, Math.ceil(suppressCount / 64));
        }
        this.dispatchOp(pass, this.pArgmax1, this.bgArgmax1, 128);
        this.dispatchOp(pass, this.pArgmax2, this.bgArgmax2, 1);
      }
    }

    pass.end();

    if (copyArgmax && this.argmaxOutBuf && this.argmaxReadBuf) {
      enc.copyBufferToBuffer(this.argmaxOutBuf, 0, this.argmaxReadBuf, 0, 4);
    }
    if (copyLogits && this.logitsBuf && this.logitsReadBuf) {
      enc.copyBufferToBuffer(this.logitsBuf, 0, this.logitsReadBuf, 0, cfg.vocabSize * 4);
    }
  }

  private syncSingleSuppress(suppressIds: readonly number[] | undefined): number {
    const dev = this.device;
    if (!dev || !this.logitsBuf || !this.suppressUniformBuf) return 0;
    const list = suppressIds ?? [];
    if (list.length === 0) {
      this.cachedSuppressCount = 0;
      return 0;
    }
    const key = list.join(',');
    if (key !== this.cachedSuppressKey || !this.bgSuppress) {
      const needed = list.length;
      if (!this.suppressIdsBuf || this.suppressIdsCapacity < needed) {
        this.suppressIdsBuf?.destroy();
        this.suppressIdsCapacity = Math.max(16, needed);
        this.suppressIdsBuf = this.createEmptyBuffer(
          this.suppressIdsCapacity * 4,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        );
        this.bgSuppress = dev.createBindGroup({
          layout: this.pSuppress.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.suppressUniformBuf } },
            { binding: 1, resource: { buffer: this.suppressIdsBuf } },
            { binding: 3, resource: { buffer: this.logitsBuf } },
          ],
        });
      }
      const u32 = new Uint32Array(needed);
      for (let i = 0; i < needed; i++) u32[i] = list[i] >>> 0;
      dev.queue.writeBuffer(this.suppressIdsBuf, 0, u32);
      this.suppressUniformU32[0] = needed;
      this.suppressUniformU32[1] = this.cfg.vocabSize;
      dev.queue.writeBuffer(this.suppressUniformBuf, 0, this.suppressUniformAb);
      this.cachedSuppressKey = key;
      this.cachedSuppressCount = needed;
    }
    return this.cachedSuppressCount;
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

    const validateThis = !this.validatedFirstDispatch;
    if (validateThis) {
      dev.pushErrorScope('validation');
    }

    this.prepareStepForward(ids, t, docStart);
    const enc = dev.createCommandEncoder();
    this.encodeStepForward(enc, computeLogits);
    dev.queue.submit([enc.finish()]);

    if (validateThis) {
      this.validatedFirstDispatch = true;
      const valErr = await dev.popErrorScope();
      if (valErr) {
        throw new Error(`WebGPU validation error on dispatch: ${valErr.message}`);
      }
    }
  }

  private async stepAndReadArgmaxGreedy(
    ids: ArrayLike<number>,
    t: number,
    docStart: number,
    suppressCount: number
  ): Promise<number> {
    const dev = this.device;
    const readBuf = this.argmaxReadBuf;
    if (this.unloading || !dev || !this.hBuf || !this.embedTokensCpu || !readBuf) {
      throw new Error('WebGPU engine not loaded');
    }

    const validateThis = !this.validatedFirstDispatch;
    if (validateThis) {
      dev.pushErrorScope('validation');
    }

    this.prepareStepForward(ids, t, docStart);
    const enc = dev.createCommandEncoder();
    this.encodeStepForward(enc, true, suppressCount, true, false);
    dev.queue.submit([enc.finish()]);

    if (validateThis) {
      this.validatedFirstDispatch = true;
      const valErr = await dev.popErrorScope();
      if (valErr) {
        throw new Error(`WebGPU validation error on dispatch: ${valErr.message}`);
      }
    }

    await readBuf.mapAsync(GPUMapMode.READ);
    try {
      if (this.unloading || this.argmaxReadBuf !== readBuf) {
        throw new Error('WebGPU engine unloaded during readback');
      }
      return new Uint32Array(readBuf.getMappedRange())[0];
    } finally {
      try {
        readBuf.unmap();
      } catch {
        // Buffer may have been destroyed during unload
      }
    }
  }

  private async stepAndReadLogits(
    ids: ArrayLike<number>,
    t: number,
    docStart: number
  ): Promise<Float32Array> {
    const dev = this.device;
    const readBuf = this.logitsReadBuf;
    if (this.unloading || !dev || !this.hBuf || !this.embedTokensCpu || !readBuf) {
      throw new Error('WebGPU engine not loaded');
    }

    const validateThis = !this.validatedFirstDispatch;
    if (validateThis) {
      dev.pushErrorScope('validation');
    }

    this.prepareStepForward(ids, t, docStart);
    const enc = dev.createCommandEncoder();
    this.encodeStepForward(enc, true, 0, false, true);
    dev.queue.submit([enc.finish()]);

    if (validateThis) {
      this.validatedFirstDispatch = true;
      const valErr = await dev.popErrorScope();
      if (valErr) {
        throw new Error(`WebGPU validation error on dispatch: ${valErr.message}`);
      }
    }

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

  public async readArgmaxTokenId(): Promise<number> {
    const dev = this.device;
    const readBuf = this.argmaxReadBuf;
    if (this.unloading || !dev || !this.bgArgmax1 || !this.bgArgmax2 || !this.argmaxOutBuf || !readBuf) {
      throw new Error('WebGPU engine not loaded');
    }
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.dispatchOp(pass, this.pArgmax1, this.bgArgmax1, 128);
    this.dispatchOp(pass, this.pArgmax2, this.bgArgmax2, 1);
    pass.end();
    enc.copyBufferToBuffer(this.argmaxOutBuf, 0, readBuf, 0, 4);
    dev.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    try {
      if (this.unloading || this.argmaxReadBuf !== readBuf) {
        throw new Error('WebGPU engine unloaded during readback');
      }
      return new Uint32Array(readBuf.getMappedRange())[0];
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
    const streamDec = this.tokenizer.createStreamingDecoder({ skipSpecialTokens: false });

    let finishReason: GenerationResult['finishReason'] = 'length';
    let stopReasonDetail: string | undefined;
    let rawText = '';
    let emittedClean = '';
    let docStart = 0;

    try {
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
      const useGpuGreedy = isGreedy && !hasRepPenalty;
      const suppressCount = useGpuGreedy ? this.syncSingleSuppress(suppressIds) : 0;

      const prefillLast = req.promptIds.length - 1;
      let lastYieldMs = performance.now();
      for (let t = 0; t < prefillLast; t++) {
        if (this.aborted) {
          finishReason = 'abort';
          break;
        }
        if (t === 0 || (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId)) {
          docStart = t;
        }
        await this.stepForward(ids, t, docStart, false);
        if ((t & 63) === 63 && performance.now() - lastYieldMs >= 16) {
          lastYieldMs = performance.now();
          await this.device.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 0));
        }
      }

      const decodeStart = performance.now();
      let pendingTokenId = -1;
      if (!this.aborted && finishReason !== 'abort') {
        if (prefillLast === 0 || (cfg.eosResetsContext && ids[prefillLast - 1] === cfg.eosTokenId)) {
          docStart = prefillLast;
        }
        if (maxNew === 0) {
          await this.stepForward(ids, prefillLast, docStart, true);
        } else if (useGpuGreedy) {
          pendingTokenId = await this.stepAndReadArgmaxGreedy(
            ids,
            prefillLast,
            docStart,
            suppressCount
          );
        } else {
          const logits = await this.stepAndReadLogits(ids, prefillLast, docStart);
          pendingTokenId = sampleFromLogits(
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
      }

      for (let step = 0; step < maxNew && !this.aborted && finishReason !== 'abort'; step++) {
        const nextId = pendingTokenId;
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
        if (this.aborted) {
          finishReason = 'abort';
          break;
        }

        const t = ids.length - 1;
        if (cfg.eosResetsContext && ids[t - 1] === cfg.eosTokenId) {
          docStart = t;
        }
        if (useGpuGreedy) {
          pendingTokenId = await this.stepAndReadArgmaxGreedy(ids, t, docStart, suppressCount);
        } else {
          const logits = await this.stepAndReadLogits(ids, t, docStart);
          pendingTokenId = sampleFromLogits(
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

  private destroySwarmWorkspace(): void {
    const ws = this.swarmWorkspace;
    if (!ws) return;
    for (const b of ws.ownedBufs) b.destroy();
    ws.batchSuppressIdsBuf?.destroy();
    this.swarmWorkspace = null;
  }

  private ensureSwarmWorkspace(
    B: number,
    kvCap: number,
    maxStorageLim: number,
    maxTotalKvBudget: number
  ) {
    const cur = this.swarmWorkspace;
    if (cur && cur.capB >= B && cur.capKv >= kvCap) {
      return cur;
    }

    const dev = this.device!;
    const cfg = this.cfg;
    const H = cfg.hiddenSize;
    const qd = cfg.numAttentionHeads * cfg.headDim;
    const kd = cfg.numKeyValueHeads * cfg.headDim;
    const qkvDim = qd + 2 * kd;
    const inter = cfg.intermediateSize;
    const V = cfg.vocabSize;

    let allocB = Math.max(cur?.capB ?? 0, B);
    let allocKv = Math.max(cur?.capKv ?? 0, kvCap);
    const estKvPerLayer = allocB * allocKv * kd * 4;
    const estTotalDyn = allocB * cfg.numHiddenLayers * (2 * allocKv * kd * 4 + 2 * qkvDim * 4);
    if (allocB > 1 && (estKvPerLayer > maxStorageLim || estTotalDyn > maxTotalKvBudget)) {
      allocB = B;
      allocKv = kvCap;
    }

    this.destroySwarmWorkspace();

    const S = GPUBufferUsage.STORAGE;
    const CD = GPUBufferUsage.COPY_DST;
    const CS = GPUBufferUsage.COPY_SRC;
    const ownedBufs: GPUBuffer[] = [];
    const makeBuf = (bytes: number, usage: GPUBufferUsageFlags): GPUBuffer => {
      const b = this.createEmptyBuffer(bytes, usage);
      ownedBufs.push(b);
      return b;
    };
    const makeConstU = (d0: number, d1: number): GPUBuffer => {
      const ab = new ArrayBuffer(16);
      const u32 = new Uint32Array(ab);
      u32[0] = d0;
      u32[1] = d1;
      const b = dev.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM,
        mappedAtCreation: true,
      });
      new Uint8Array(b.getMappedRange()).set(new Uint8Array(ab));
      b.unmap();
      ownedBufs.push(b);
      return b;
    };

    const batchCtrlBuf = makeBuf(16, GPUBufferUsage.UNIFORM | CD);
    const batchStepUniformBuf = makeBuf(384, GPUBufferUsage.UNIFORM | CD);
    const argmaxBatchUniformBuf = makeBuf(16, GPUBufferUsage.UNIFORM | CD);

    const hBatchBuf = makeBuf(allocB * H * 4, S | CD);
    const normBatchBuf = makeBuf(allocB * H * 4, S);
    const qkvRawBatchBuf = makeBuf(allocB * qkvDim * 4, S);
    const qkvConvBatchBuf = makeBuf(allocB * qkvDim * 4, S);
    const qVecBatchBuf = makeBuf(allocB * qd * 4, S);
    const attnOutBatchBuf = makeBuf(allocB * qd * 4, S);
    const oProjOutBatchBuf = makeBuf(allocB * H * 4, S);
    const gateUpBatchBuf = makeBuf(allocB * 2 * inter * 4, S);
    const mlpActBatchBuf = makeBuf(allocB * inter * 4, S);
    const downOutBatchBuf = makeBuf(allocB * H * 4, S);
    const ngramBatchBuf = makeBuf(allocB * H * 4, S | CD);
    const logitsBatchBuf = makeBuf(allocB * V * 4, S | CS);
    const logitsBatchReadBuf = makeBuf(allocB * V * 4, GPUBufferUsage.MAP_READ | CD);
    const argmaxBatchOutBuf = makeBuf(allocB * 4, S | CS);
    const argmaxBatchReadBuf = makeBuf(allocB * 4, GPUBufferUsage.MAP_READ | CD);

    const uQkvOp = makeConstU(qkvDim, H);
    const uOProjOp = makeConstU(H, qd);
    const uGateUpOp = makeConstU(2 * inter, H);
    const uDownOp = makeConstU(H, inter);
    const uLmHeadOp = makeConstU(V, H);

    const bgArgmaxBatch = dev.createBindGroup({
      layout: this.pArgmaxBatch.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: argmaxBatchUniformBuf } },
        { binding: 2, resource: { buffer: logitsBatchBuf } },
        { binding: 3, resource: { buffer: argmaxBatchOutBuf } },
      ],
    });
    const bgNgramAddBatch = dev.createBindGroup({
      layout: this.pAddInplaceBatch.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: batchStepUniformBuf } },
        { binding: 1, resource: { buffer: ngramBatchBuf } },
        { binding: 3, resource: { buffer: hBatchBuf } },
      ],
    });
    const bgFinalRmsBatch = dev.createBindGroup({
      layout: this.pRmsnormBatch.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: batchStepUniformBuf } },
        { binding: 1, resource: { buffer: hBatchBuf } },
        { binding: 2, resource: { buffer: this.finalNormGpu! } },
        { binding: 3, resource: { buffer: normBatchBuf } },
      ],
    });
    const bgLmHeadBatch = dev.createBindGroup({
      layout: this.pMatmulBatch.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uLmHeadOp } },
        { binding: 1, resource: { buffer: this.lmHeadGpu! } },
        { binding: 2, resource: { buffer: normBatchBuf } },
        { binding: 3, resource: { buffer: logitsBatchBuf } },
        { binding: 4, resource: { buffer: batchCtrlBuf } },
      ],
    });

    const batchLayers = this.layers.map((layer) => {
      const kCacheBatch = makeBuf(allocB * allocKv * kd * 4, S | CD);
      const vCacheBatch = makeBuf(allocB * allocKv * kd * 4, S | CD);
      const qkvHistBatch = makeBuf(allocB * 2 * qkvDim * 4, S | CD);
      return {
        kCacheBatch,
        vCacheBatch,
        qkvHistBatch,
        bgInputRms: dev.createBindGroup({
          layout: this.pRmsnormBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 1, resource: { buffer: hBatchBuf } },
            { binding: 2, resource: { buffer: layer.inputNorm } },
            { binding: 3, resource: { buffer: normBatchBuf } },
          ],
        }),
        bgQkv: dev.createBindGroup({
          layout: this.pMatmulBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uQkvOp } },
            { binding: 1, resource: { buffer: layer.qkvProj } },
            { binding: 2, resource: { buffer: normBatchBuf } },
            { binding: 3, resource: { buffer: qkvRawBatchBuf } },
            { binding: 4, resource: { buffer: batchCtrlBuf } },
          ],
        }),
        bgCanon: dev.createBindGroup({
          layout: this.pCanonBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 1, resource: { buffer: qkvRawBatchBuf } },
            { binding: 2, resource: { buffer: layer.canon } },
            { binding: 3, resource: { buffer: qkvHistBatch } },
            { binding: 7, resource: { buffer: qkvConvBatchBuf } },
          ],
        }),
        bgRope: dev.createBindGroup({
          layout: this.pRopeKvBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 1, resource: { buffer: qkvRawBatchBuf } },
            { binding: 3, resource: { buffer: qkvHistBatch } },
            { binding: 4, resource: { buffer: qVecBatchBuf } },
            { binding: 5, resource: { buffer: kCacheBatch } },
            { binding: 6, resource: { buffer: vCacheBatch } },
            { binding: 7, resource: { buffer: qkvConvBatchBuf } },
          ],
        }),
        bgAttn: dev.createBindGroup({
          layout: this.pAttnBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 4, resource: { buffer: qVecBatchBuf } },
            { binding: 5, resource: { buffer: kCacheBatch } },
            { binding: 6, resource: { buffer: vCacheBatch } },
            { binding: 8, resource: { buffer: attnOutBatchBuf } },
          ],
        }),
        bgOProj: dev.createBindGroup({
          layout: this.pMatmulBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uOProjOp } },
            { binding: 1, resource: { buffer: layer.oProj } },
            { binding: 2, resource: { buffer: attnOutBatchBuf } },
            { binding: 3, resource: { buffer: oProjOutBatchBuf } },
            { binding: 4, resource: { buffer: batchCtrlBuf } },
          ],
        }),
        bgAddOProj: dev.createBindGroup({
          layout: this.pAddInplaceBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 1, resource: { buffer: oProjOutBatchBuf } },
            { binding: 3, resource: { buffer: hBatchBuf } },
          ],
        }),
        bgPostRms: dev.createBindGroup({
          layout: this.pRmsnormBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 1, resource: { buffer: hBatchBuf } },
            { binding: 2, resource: { buffer: layer.postAttnNorm } },
            { binding: 3, resource: { buffer: normBatchBuf } },
          ],
        }),
        bgGateUp: dev.createBindGroup({
          layout: this.pMatmulBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uGateUpOp } },
            { binding: 1, resource: { buffer: layer.gateUpProj } },
            { binding: 2, resource: { buffer: normBatchBuf } },
            { binding: 3, resource: { buffer: gateUpBatchBuf } },
            { binding: 4, resource: { buffer: batchCtrlBuf } },
          ],
        }),
        bgSwiglu: dev.createBindGroup({
          layout: this.pSwigluBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 1, resource: { buffer: gateUpBatchBuf } },
            { binding: 3, resource: { buffer: mlpActBatchBuf } },
          ],
        }),
        bgDown: dev.createBindGroup({
          layout: this.pMatmulBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uDownOp } },
            { binding: 1, resource: { buffer: layer.downProj } },
            { binding: 2, resource: { buffer: mlpActBatchBuf } },
            { binding: 3, resource: { buffer: downOutBatchBuf } },
            { binding: 4, resource: { buffer: batchCtrlBuf } },
          ],
        }),
        bgAddDown: dev.createBindGroup({
          layout: this.pAddInplaceBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 1, resource: { buffer: downOutBatchBuf } },
            { binding: 3, resource: { buffer: hBatchBuf } },
          ],
        }),
      };
    });

    const stepAb = new ArrayBuffer(384);
    const stepU32 = new Uint32Array(stepAb);
    const stepF32 = new Float32Array(stepAb);
    stepU32[0] = qkvDim;
    stepU32[1] = qd;
    stepU32[2] = kd;
    stepU32[3] = cfg.numAttentionHeads;
    stepU32[4] = cfg.headDim;
    stepU32[5] = H;
    stepU32[6] = inter;
    stepF32[12] = cfg.ropeTheta;
    stepF32[13] = 1.0 / Math.sqrt(cfg.headDim);
    stepF32[14] = cfg.rmsNormEps;

    const ctrlAb = new ArrayBuffer(16);
    const argmaxAb = new ArrayBuffer(16);

    const ws = {
      capB: allocB,
      capKv: allocKv,
      ownedBufs,
      batchCtrlBuf,
      batchStepUniformBuf,
      argmaxBatchUniformBuf,
      hBatchBuf,
      normBatchBuf,
      qkvRawBatchBuf,
      qkvConvBatchBuf,
      qVecBatchBuf,
      attnOutBatchBuf,
      oProjOutBatchBuf,
      gateUpBatchBuf,
      mlpActBatchBuf,
      downOutBatchBuf,
      ngramBatchBuf,
      logitsBatchBuf,
      logitsBatchReadBuf,
      argmaxBatchOutBuf,
      argmaxBatchReadBuf,
      batchSuppressIdsBuf: null,
      batchSuppressCap: 0,
      cachedBatchSuppressKey: '',
      bgSuppressBatch: null,
      bgArgmaxBatch,
      bgNgramAddBatch,
      bgFinalRmsBatch,
      bgLmHeadBatch,
      batchLayers,
      hHost: new Float32Array(allocB * H),
      ngHost: new Float32Array(allocB * H),
      ctrlAb,
      ctrlU32: new Uint32Array(ctrlAb),
      stepAb,
      stepU32,
      stepF32,
      argmaxAb,
      argmaxU32: new Uint32Array(argmaxAb),
    };
    this.swarmWorkspace = ws;
    return ws;
  }

  private syncBatchSuppress(
    ws: NonNullable<Boris2WebGpuEngine['swarmWorkspace']>,
    suppressIds: readonly number[] | undefined
  ): number {
    const dev = this.device!;
    const list = suppressIds ?? [];
    if (list.length === 0) return 0;
    const key = list.join(',');
    if (key !== ws.cachedBatchSuppressKey || !ws.bgSuppressBatch) {
      const needed = list.length;
      if (!ws.batchSuppressIdsBuf || ws.batchSuppressCap < needed) {
        ws.batchSuppressIdsBuf?.destroy();
        ws.batchSuppressCap = Math.max(16, needed);
        ws.batchSuppressIdsBuf = this.createEmptyBuffer(
          ws.batchSuppressCap * 4,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        );
        ws.bgSuppressBatch = dev.createBindGroup({
          layout: this.pSuppressBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: ws.argmaxBatchUniformBuf } },
            { binding: 1, resource: { buffer: ws.batchSuppressIdsBuf } },
            { binding: 2, resource: { buffer: ws.logitsBatchBuf } },
          ],
        });
      }
      const u32 = new Uint32Array(needed);
      for (let i = 0; i < needed; i++) u32[i] = list[i] >>> 0;
      dev.queue.writeBuffer(ws.batchSuppressIdsBuf, 0, u32);
      ws.cachedBatchSuppressKey = key;
    }
    return list.length;
  }

  public async generateSwarmBatch(
    req: SwarmBatchRequest,
    onProgress: (ev: SwarmBatchProgressEvent) => void
  ): Promise<SwarmBatchResult> {
    if (!this.device || !this.tokenizer || !this.embedTokensCpu || !this.finalNormGpu || !this.lmHeadGpu) {
      throw new Error('WebGPU engine not loaded');
    }
    if (req.candidates.length === 0) {
      return { results: [], backend: 'webgpu', decodeMs: 0, totalMs: 0, tokensPerSec: 0 };
    }

    this.aborted = false;
    this.status = { ...this.status, state: 'generating', error: undefined };
    const tStart = performance.now();
    const dev = this.device;
    const cfg = this.cfg;
    const H = cfg.hiddenSize;
    const qd = cfg.numAttentionHeads * cfg.headDim;
    const kd = cfg.numKeyValueHeads * cfg.headDim;
    const qkvDim = qd + 2 * kd;
    const inter = cfg.intermediateSize;
    const V = cfg.vocabSize;
    const defaultSuppress =
      req.suppressTokenIds && req.suppressTokenIds.length > 0
        ? req.suppressTokenIds
        : this.manifest.suppressedTokenIds;

    const completedIds: number[] = [];
    const results: SwarmBatchCandidateResult[] = new Array(req.candidates.length);
    let totalGeneratedTokens = 0;
    let totalDecodeMs = 0;

    try {
      const maxStorageLim = this.adapterDetails?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
      const maxTotalKvBudget = 384 * 1024 * 1024;

      let cursor = 0;
      while (cursor < req.candidates.length && !this.aborted) {
        // Compute safe wave batch size for remaining candidates
        let waveCap = 0;
        let maxTotalInWave = 1;
        while (cursor + waveCap < req.candidates.length && waveCap < MAX_SWARM_BATCH_SLOTS) {
          const cand = req.candidates[cursor + waveCap];
          const candMax = Math.min(cfg.maxPositionEmbeddings, cand.promptIds.length + cand.maxNewTokens);
          const nextMax = Math.max(maxTotalInWave, candMax);
          const nextB = waveCap + 1;
          const perLayerKvBytes = nextB * nextMax * kd * 4;
          const totalDynamicBytes = nextB * cfg.numHiddenLayers * (2 * nextMax * kd * 4 + 2 * qkvDim * 4);
          if (
            nextB > 1 &&
            (perLayerKvBytes > maxStorageLim || totalDynamicBytes > maxTotalKvBudget)
          ) {
            break;
          }
          maxTotalInWave = nextMax;
          waveCap = nextB;
        }
        waveCap = Math.max(1, waveCap);

        const waveSpecs = req.candidates.slice(cursor, cursor + waveCap);
        const B = waveSpecs.length;
        const kvCap = Math.max(1, maxTotalInWave);
        const ws = this.ensureSwarmWorkspace(B, kvCap, maxStorageLim, maxTotalKvBudget);
        const canUseGpuArgmaxBatch = waveSpecs.every(
          (spec) =>
            (spec.doSample === false ||
              spec.temperature <= 0 ||
              !Number.isFinite(spec.temperature)) &&
            (spec.repetitionPenalty ?? 1.0) <= 1.0
        );
        const batchSuppressCount = canUseGpuArgmaxBatch
          ? this.syncBatchSuppress(ws, defaultSuppress)
          : 0;

        // Group candidates inside the wave by shared prompt prefix
        const promptGroups = new Map<string, { promptIds: number[]; slotIndices: number[] }>();
        for (let b = 0; b < B; b++) {
          const key = waveSpecs[b].promptIds.join(',');
          const grp = promptGroups.get(key);
          if (grp) grp.slotIndices.push(b);
          else promptGroups.set(key, { promptIds: waveSpecs[b].promptIds, slotIndices: [b] });
        }

        interface GpuWaveSlot {
          id: number;
          globalIdx: number;
          ids: number[];
          docStart: number;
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
          randomFn: () => number;
        }

        const slots: GpuWaveSlot[] = waveSpecs.map((spec, b) => {
          const maxTotal = Math.min(kvCap, spec.promptIds.length + spec.maxNewTokens);
          const maxNew = Math.max(0, maxTotal - spec.promptIds.length);
          return {
            id: spec.id,
            globalIdx: cursor + b,
            ids: [...spec.promptIds],
            docStart: 0,
            generatedIds: [],
            maxNew,
            matcher: new StopStringMatcher(spec.stopStrings),
            streamDec: this.tokenizer!.createStreamingDecoder({ skipSpecialTokens: false }),
            rawText: '',
            emittedClean: '',
            finishReason: 'length',
            looped: false,
            done: maxNew === 0,
            promptTokens: spec.promptIds.length,
            randomFn:
              spec.seed != null && Number.isFinite(spec.seed)
                ? createSeededRandom(spec.seed)
                : Math.random,
          };
        });

        const commitSlotToken = (slot: GpuWaveSlot, nextId: number) => {
          slot.generatedIds.push(nextId);
          slot.ids.push(nextId);
          totalGeneratedTokens++;

          if (
            nextId === req.eosTokenId ||
            (req.stopTokenIds && req.stopTokenIds.includes(nextId))
          ) {
            slot.rawText += slot.streamDec.pushToken(nextId) + slot.streamDec.flush();
            slot.finishReason = 'stop';
            slot.done = true;
            completedIds.push(slot.id);
            return;
          }

          const delta = slot.streamDec.pushToken(nextId);
          if (delta) slot.rawText += delta;
          const matchRes = slot.matcher.push(delta);
          if (matchRes.emit) slot.emittedClean += matchRes.emit;

          if (matchRes.matched) {
            slot.rawText += slot.streamDec.flush();
            slot.finishReason = 'stop';
            slot.done = true;
            completedIds.push(slot.id);
          } else if (
            req.checkLooped &&
            (slot.generatedIds.length & 15) === 0 &&
            isLoopedTokenSequence(slot.generatedIds)
          ) {
            slot.looped = true;
            slot.finishReason = 'stop';
            slot.done = true;
            completedIds.push(slot.id);
          } else if (slot.generatedIds.length >= slot.maxNew) {
            slot.finishReason = 'length';
            slot.done = true;
            completedIds.push(slot.id);
          }
        };

        // Shared prefix prefill per unique prompt -> GPU-to-GPU clone -> step 0 sampling
        const waveDecodeStart = performance.now();
        let lastYieldMs = performance.now();

        for (const grp of promptGroups.values()) {
          if (this.aborted) break;
          const pIds = grp.promptIds;
          let docStart = 0;
          for (let t = 0; t < pIds.length; t++) {
            if (this.aborted) break;
            if (t === 0 || (cfg.eosResetsContext && pIds[t - 1] === cfg.eosTokenId)) {
              docStart = t;
            }
            await this.stepForward(pIds, t, docStart, t === pIds.length - 1);
            if ((t & 63) === 63 && performance.now() - lastYieldMs >= 16) {
              lastYieldMs = performance.now();
              await dev.queue.onSubmittedWorkDone();
              await new Promise((r) => setTimeout(r, 0));
            }
          }
          if (this.aborted) break;

          const nextDocStart =
            cfg.eosResetsContext && pIds[pIds.length - 1] === cfg.eosTokenId
              ? pIds.length
              : docStart;
          const prefixLogits = await this.readLastLogits();

          // Copy KV cache & canon history from single-stream buffers into each slot in grp
          const enc = dev.createCommandEncoder();
          const kvCopyBytes = pIds.length * kd * 4;
          const histCopyBytes = 2 * qkvDim * 4;
          for (const b of grp.slotIndices) {
            slots[b].docStart = nextDocStart;
            const slotKvByteOff = b * kvCap * kd * 4;
            const slotHistByteOff = b * histCopyBytes;
            for (let li = 0; li < cfg.numHiddenLayers; li++) {
              const srcL = this.layers[li];
              const dstL = ws.batchLayers[li];
              enc.copyBufferToBuffer(srcL.kCache, 0, dstL.kCacheBatch, slotKvByteOff, kvCopyBytes);
              enc.copyBufferToBuffer(srcL.vCache, 0, dstL.vCacheBatch, slotKvByteOff, kvCopyBytes);
              enc.copyBufferToBuffer(srcL.qkvHist, 0, dstL.qkvHistBatch, slotHistByteOff, histCopyBytes);
            }
          }
          dev.queue.submit([enc.finish()]);

          // Sample token 0 for each slot in grp from shared prefixLogits
          for (const b of grp.slotIndices) {
            const slot = slots[b];
            if (slot.done) continue;
            const spec = waveSpecs[b];
            const nextId = sampleFromLogits(
              prefixLogits,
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
            commitSlotToken(slot, nextId);
          }
        }

        onProgress({
          activeIds: slots.filter((s) => !s.done).map((s) => s.id),
          completedIds: [...completedIds],
          totalTokens: totalGeneratedTokens,
          tokensPerSec: 0,
        });

        const qkvWg = Math.ceil(qkvDim / 256);
        const addWg = Math.ceil(H / 256);
        const swigluWg = Math.ceil(inter / 256);
        const hHost = ws.hHost;
        const ngHost = ws.ngHost;
        const ctrlAb = ws.ctrlAb;
        const ctrlU32 = ws.ctrlU32;
        const stepAb = ws.stepAb;
        const stepU32 = ws.stepU32;
        stepU32[7] = kvCap;
        stepU32[8] = B;

        let validatedBatch = false;

        // Batched parallel decode loop
        while (!this.aborted) {
          let activeMask = 0;
          let activeCount = 0;
          for (let b = 0; b < B; b++) {
            const slot = slots[b];
            if (slot.done) continue;
            const t = slot.ids.length - 1;
            if (cfg.eosResetsContext && slot.ids[t - 1] === cfg.eosTokenId) {
              slot.docStart = t;
            }
            const pos = t - slot.docStart;
            const tok = slot.ids[t];
            hHost.set(this.embedTokensCpu.subarray(tok * H, (tok + 1) * H), b * H);
            if (cfg.ngramInsertAfter < cfg.numHiddenLayers) {
              const ngVec = this.computeNgramVector(
                tok,
                t >= 1 ? slot.ids[t - 1] : 0,
                t >= 2 ? slot.ids[t - 2] : 0,
                pos >= 1,
                pos >= 2
              );
              ngHost.set(ngVec, b * H);
            }
            const sBase = 16 + b * 4;
            stepU32[sBase] = t;
            stepU32[sBase + 1] = slot.docStart;
            stepU32[sBase + 2] = pos;
            stepU32[sBase + 3] = 1;
            activeMask |= 1 << b;
            activeCount++;
          }
          if (activeCount === 0) break;

          if (!validatedBatch) {
            dev.pushErrorScope('validation');
          }

          ctrlU32[0] = B;
          ctrlU32[1] = activeMask >>> 0;
          stepU32[9] = activeMask >>> 0;
          dev.queue.writeBuffer(ws.batchCtrlBuf, 0, ctrlAb);
          dev.queue.writeBuffer(ws.batchStepUniformBuf, 0, stepAb);
          dev.queue.writeBuffer(ws.hBatchBuf, 0, hHost.buffer, hHost.byteOffset, B * H * 4);
          if (cfg.ngramInsertAfter < cfg.numHiddenLayers) {
            dev.queue.writeBuffer(ws.ngramBatchBuf, 0, ngHost.buffer, ngHost.byteOffset, B * H * 4);
          }
          if (canUseGpuArgmaxBatch) {
            ws.argmaxU32[0] = V;
            ws.argmaxU32[1] = B;
            ws.argmaxU32[2] = activeMask >>> 0;
            ws.argmaxU32[3] = batchSuppressCount;
            dev.queue.writeBuffer(ws.argmaxBatchUniformBuf, 0, ws.argmaxAb);
          }

          const enc = dev.createCommandEncoder();
          const pass = enc.beginComputePass();
          for (let li = 0; li < cfg.numHiddenLayers; li++) {
            if (li === cfg.ngramInsertAfter) {
              this.dispatchOp(pass, this.pAddInplaceBatch, ws.bgNgramAddBatch, addWg, B);
            }
            const bl = ws.batchLayers[li];
            this.dispatchOp(pass, this.pRmsnormBatch, bl.bgInputRms, 1, B);
            this.dispatchOp(pass, this.pMatmulBatch, bl.bgQkv, qkvDim, 1);
            this.dispatchOp(pass, this.pCanonBatch, bl.bgCanon, qkvWg, B);
            this.dispatchOp(pass, this.pRopeKvBatch, bl.bgRope, qkvWg, B);
            this.dispatchOp(pass, this.pAttnBatch, bl.bgAttn, cfg.numAttentionHeads, B);
            this.dispatchOp(pass, this.pMatmulBatch, bl.bgOProj, H, 1);
            this.dispatchOp(pass, this.pAddInplaceBatch, bl.bgAddOProj, addWg, B);
            this.dispatchOp(pass, this.pRmsnormBatch, bl.bgPostRms, 1, B);
            this.dispatchOp(pass, this.pMatmulBatch, bl.bgGateUp, 2 * inter, 1);
            this.dispatchOp(pass, this.pSwigluBatch, bl.bgSwiglu, swigluWg, B);
            this.dispatchOp(pass, this.pMatmulBatch, bl.bgDown, H, 1);
            this.dispatchOp(pass, this.pAddInplaceBatch, bl.bgAddDown, addWg, B);
          }
          this.dispatchOp(pass, this.pRmsnormBatch, ws.bgFinalRmsBatch, 1, B);
          this.dispatchOp(pass, this.pMatmulBatch, ws.bgLmHeadBatch, V, 1);
          if (canUseGpuArgmaxBatch) {
            if (batchSuppressCount > 0 && ws.bgSuppressBatch) {
              this.dispatchOp(
                pass,
                this.pSuppressBatch,
                ws.bgSuppressBatch,
                Math.ceil(batchSuppressCount / 64),
                B
              );
            }
            this.dispatchOp(pass, this.pArgmaxBatch, ws.bgArgmaxBatch, B, 1);
          }
          pass.end();
          if (canUseGpuArgmaxBatch) {
            enc.copyBufferToBuffer(ws.argmaxBatchOutBuf, 0, ws.argmaxBatchReadBuf, 0, B * 4);
          } else {
            enc.copyBufferToBuffer(ws.logitsBatchBuf, 0, ws.logitsBatchReadBuf, 0, B * V * 4);
          }
          dev.queue.submit([enc.finish()]);

          if (!validatedBatch) {
            validatedBatch = true;
            const valErr = await dev.popErrorScope();
            if (valErr) {
              throw new Error(`WebGPU swarm batch validation error: ${valErr.message}`);
            }
          }

          if (canUseGpuArgmaxBatch) {
            const readBuf = ws.argmaxBatchReadBuf;
            await readBuf.mapAsync(GPUMapMode.READ);
            try {
              if (this.unloading || this.swarmWorkspace !== ws) {
                throw new Error('WebGPU engine unloaded during batch readback');
              }
              const tokenIds = new Uint32Array(readBuf.getMappedRange(), 0, B);
              for (let b = 0; b < B; b++) {
                const slot = slots[b];
                if (slot.done) continue;
                commitSlotToken(slot, tokenIds[b]);
              }
            } finally {
              try {
                readBuf.unmap();
              } catch {
                // ignore
              }
            }
          } else {
            const readBuf = ws.logitsBatchReadBuf;
            await readBuf.mapAsync(GPUMapMode.READ);
            try {
              if (this.unloading || this.swarmWorkspace !== ws) {
                throw new Error('WebGPU engine unloaded during batch readback');
              }
              const allLogits = new Float32Array(readBuf.getMappedRange(), 0, B * V);
              for (let b = 0; b < B; b++) {
                const slot = slots[b];
                if (slot.done) continue;
                const spec = waveSpecs[b];
                const slotLogits = allLogits.subarray(b * V, (b + 1) * V);
                const nextId = sampleFromLogits(
                  slotLogits,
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
                commitSlotToken(slot, nextId);
              }
            } finally {
              try {
                readBuf.unmap();
              } catch {
                // ignore
              }
            }
          }

          const elapsedMs = Math.max(1, performance.now() - waveDecodeStart);
          onProgress({
            activeIds: slots.filter((s) => !s.done).map((s) => s.id),
            completedIds: [...completedIds],
            totalTokens: totalGeneratedTokens,
            tokensPerSec: totalGeneratedTokens / Math.max(0.001, (totalDecodeMs + elapsedMs) / 1000),
          });

          const now = performance.now();
          if (now - lastYieldMs >= 16) {
            lastYieldMs = now;
            await new Promise((r) => setTimeout(r, 0));
          }
        }

        totalDecodeMs += Math.max(1, performance.now() - waveDecodeStart);

        for (const slot of slots) {
          if (this.aborted && !slot.done) slot.finishReason = 'abort';
          if (slot.finishReason !== 'stop') {
            const tailBytes = slot.streamDec.flush();
            if (tailBytes) {
              slot.rawText += tailBytes;
              const tm = slot.matcher.push(tailBytes);
              if (tm.emit) slot.emittedClean += tm.emit;
            }
          }
          const flushed = slot.matcher.flush();
          if (flushed) slot.emittedClean += flushed;
          if (req.checkLooped && !slot.looped) {
            slot.looped = isLoopedTokenSequence(slot.generatedIds);
          }
          results[slot.globalIdx] = {
            id: slot.id,
            generatedIds: slot.generatedIds,
            rawText: slot.rawText,
            cleanText: slot.emittedClean,
            finishReason: slot.finishReason,
            promptTokens: slot.promptTokens,
            generatedTokens: slot.generatedIds.length,
            looped: slot.looped,
          };
        }

        cursor += B;
      }

      const decodeMs = Math.max(1, totalDecodeMs);
      const totalMs = performance.now() - tStart;
      this.status = { ...this.status, state: 'ready', error: undefined };
      return {
        results: results.filter(Boolean),
        backend: 'webgpu',
        decodeMs,
        totalMs,
        tokensPerSec:
          totalGeneratedTokens > 0
            ? totalGeneratedTokens / Math.max(0.001, decodeMs / 1000)
            : 0,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (this.status.state !== 'error' && this.device && this.tokenizer) {
        this.status = { ...this.status, state: 'ready', error: undefined };
      } else {
        this.status = { ...this.status, state: 'error', error: msg };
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
    let lastYieldMs = performance.now();
    for (let t = 0; t < clampedIds.length; t++) {
      if (this.aborted) {
        return req.optionTokenIds.map(() => 1 / req.optionTokenIds.length);
      }
      if (t === 0 || (cfg.eosResetsContext && clampedIds[t - 1] === cfg.eosTokenId)) {
        docStart = t;
      }
      await this.stepForward(clampedIds, t, docStart, t === clampedIds.length - 1);
      if ((t & 63) === 63 && performance.now() - lastYieldMs >= 16) {
        lastYieldMs = performance.now();
        await this.device.queue.onSubmittedWorkDone();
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

    this.destroySwarmWorkspace();

    this.bgNgramAdd = null;
    this.bgFinalRms = null;
    this.bgLmHead = null;
    this.bgArgmax1 = null;
    this.bgArgmax2 = null;
    this.bgSuppress = null;
    this.cachedSuppressKey = '';
    this.cachedSuppressCount = 0;
    this.suppressIdsCapacity = 0;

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
      this.suppressUniformBuf,
      this.suppressIdsBuf,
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
    this.suppressUniformBuf = null;
    this.suppressIdsBuf = null;

    this.lmHeadGpu?.destroy();
    this.lmHeadGpu = null;
    this.finalNormGpu?.destroy();
    this.finalNormGpu = null;
    this.device?.destroy();
    this.device = null;
    this.tokenizer = null;
    this.embedTokensCpu = null;
    this.ngramData = null;
    this.validatedFirstDispatch = false;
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
