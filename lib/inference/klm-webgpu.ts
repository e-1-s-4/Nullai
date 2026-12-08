/**
 * MinimaLabs/KLM-1.6 WebGPU (WGSL) F32 Inference Engine.
 *
 * Implements the full KLM-1.6 hybrid architecture equation-for-equation with
 * modeling_klm.py in pure F32 precision:
 * - Tied token embeddings & LM head [4160, 512]
 * - NgramMemory (CPU binary-search bigram/trigram lookup + projection, uploaded per step)
 * - AttnResSources in GPU storage buffers with unweighted RMSNorm keys and learned queries
 * - Hybrid 24-block residual stack:
 *   - Attention layers (3, 7, 11, 15, 19, 23): GQA (8 Q / 4 KV heads, head_dim=64),
 *     per-head QK-RMSNorm, half-rotation RoPE at absolute positions, v_first mixing,
 *     document-boundary causal mask, and sigmoid output gate
 *   - GDN-2 layers (all other 18): depthwise causal short_conv + SiLU (doc-start masked),
 *     fp32 log_decay, coalesced 4-workgroup x 128-thread GatedDeltaNet-2 recurrence with
 *     document-start state reset, per-head o_norm, and sigmoid g_proj gate
 * - vec4<f32> vectorized matvec + batched multi-trajectory matmul_batch for parallel swarm decode
 * - GPU suppressed-token masking + 2-stage argmax for 4-byte greedy readback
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

const WGSL_COMMON = /* wgsl */ `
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

// 1. Weighted RMSNorm: dim0 = dim, f0 = eps
@compute @workgroup_size(256)
fn rmsnorm_weighted(@builtin(local_invocation_id) lid: vec3<u32>) {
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

// 2. SwiGLU with separate gate (a) and up (b): out[j] = silu(a[j]) * b[j]
@compute @workgroup_size(256)
fn swiglu_sep(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= u.dim0) { return; }
  let g = a[j];
  out[j] = (g / (1.0 + exp(-g))) * b[j];
}

// 2b. SwiGLU packed: a = gate_up [2 * dim0], out[j] = silu(a[j]) * a[dim0 + j]
@compute @workgroup_size(256)
fn swiglu_packed(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  let inter = u.dim0;
  if (j >= inter) { return; }
  let g = a[j];
  out[j] = (g / (1.0 + exp(-g))) * a[inter + j];
}

// 3. Sum two vectors: out[i] = a[i] + b[i]
@compute @workgroup_size(256)
fn add_two(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.dim0) { return; }
  out[i] = a[i] + b[i];
}

// 4. Multiply out[i] *= sigmoid(a[i] + (b[i] if dim1 == 1 else 0.0))
@compute @workgroup_size(256)
fn mul_sigmoid_gate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.dim0) { return; }
  var g = a[i];
  if (u.dim1 != 0u) {
    g = g + b[i];
  }
  out[i] = out[i] * (1.0 / (1.0 + exp(-g)));
}

// 5. Argmax stage 1: reduce [vocabSize] -> 128 pairs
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

const WGSL_ARGMAX2 = /* wgsl */ `
@group(0) @binding(1) var<storage, read> cand: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_u32: array<u32>;

var<workgroup> wg_f32: array<f32, 128>;
var<workgroup> wg_u32: array<u32, 128>;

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

const WGSL_ATTN_RES = /* wgsl */ `
struct ResUniforms {
  dim: u32,        // H = 512
  slot: u32,       // slot index for add, OR nSources for mix
  queryIdx: u32,   // consumer query index (0..48)
  hasPartial: u32, // 1 if FFN partial source included else 0
  eps: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> ru: ResUniforms;
@group(0) @binding(1) var<storage, read> inputVec: array<f32>;         // [H]
@group(0) @binding(2) var<storage, read> queries: array<f32>;          // [49 * H]
@group(0) @binding(3) var<storage, read_write> srcValues: array<f32>;  // [maxSources * H]
@group(0) @binding(4) var<storage, read_write> srcNormed: array<f32>;  // [maxSources * H]
@group(0) @binding(5) var<storage, read_write> mixedOut: array<f32>;   // [H]

var<workgroup> wg_sum: array<f32, 256>;
var<workgroup> wg_sum4: array<vec4<f32>, 256>;
var<workgroup> wg_logits: array<f32, 32>;
var<workgroup> wg_weights: array<f32, 32>;

@compute @workgroup_size(256)
fn attn_res_add(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let H = ru.dim;
  let off = ru.slot * H;

  var ss: f32 = 0.0;
  var d = tid;
  loop {
    if (d >= H) { break; }
    let v = inputVec[d];
    srcValues[off + d] = v;
    ss = ss + v * v;
    d = d + 256u;
  }
  wg_sum[tid] = ss;
  workgroupBarrier();

  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let scale = inverseSqrt(wg_sum[0] / f32(H) + ru.eps);
  d = tid;
  loop {
    if (d >= H) { break; }
    srcNormed[off + d] = inputVec[d] * scale;
    d = d + 256u;
  }
}

@compute @workgroup_size(256)
fn attn_res_mix(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let H = ru.dim;
  let nSrc = ru.slot;
  let qOff = ru.queryIdx * H;

  var s: u32 = 0u;
  loop {
    if (s + 4u > nSrc) { break; }
    let sOff0 = s * H;
    let sOff1 = (s + 1u) * H;
    let sOff2 = (s + 2u) * H;
    let sOff3 = (s + 3u) * H;
    var dv = vec4<f32>(0.0);
    var d = tid;
    loop {
      if (d >= H) { break; }
      let qv = queries[qOff + d];
      dv.x = dv.x + srcNormed[sOff0 + d] * qv;
      dv.y = dv.y + srcNormed[sOff1 + d] * qv;
      dv.z = dv.z + srcNormed[sOff2 + d] * qv;
      dv.w = dv.w + srcNormed[sOff3 + d] * qv;
      d = d + 256u;
    }
    wg_sum4[tid] = dv;
    workgroupBarrier();

    var stride = 128u;
    loop {
      if (stride == 0u) { break; }
      if (tid < stride) {
        wg_sum4[tid] = wg_sum4[tid] + wg_sum4[tid + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    if (tid == 0u) {
      let sums = wg_sum4[0];
      wg_logits[s] = sums.x;
      wg_logits[s + 1u] = sums.y;
      wg_logits[s + 2u] = sums.z;
      wg_logits[s + 3u] = sums.w;
    }
    workgroupBarrier();
    s = s + 4u;
  }

  loop {
    if (s >= nSrc) { break; }
    let sOff = s * H;
    var dotVal: f32 = 0.0;
    var d = tid;
    loop {
      if (d >= H) { break; }
      dotVal = dotVal + srcNormed[sOff + d] * queries[qOff + d];
      d = d + 256u;
    }
    wg_sum[tid] = dotVal;
    workgroupBarrier();

    var stride = 128u;
    loop {
      if (stride == 0u) { break; }
      if (tid < stride) {
        wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    if (tid == 0u) {
      wg_logits[s] = wg_sum[0];
    }
    workgroupBarrier();
    s = s + 1u;
  }

  var totalCount = nSrc;
  if (ru.hasPartial != 0u) {
    var ss: f32 = 0.0;
    var d = tid;
    loop {
      if (d >= H) { break; }
      let v = inputVec[d];
      ss = ss + v * v;
      d = d + 256u;
    }
    wg_sum[tid] = ss;
    workgroupBarrier();

    var stride = 128u;
    loop {
      if (stride == 0u) { break; }
      if (tid < stride) {
        wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    let scale = inverseSqrt(wg_sum[0] / f32(H) + ru.eps);
    // Synchronize all threads after reading wg_sum[0] before writing wg_sum[tid] below
    workgroupBarrier();

    var dotVal: f32 = 0.0;
    d = tid;
    loop {
      if (d >= H) { break; }
      dotVal = dotVal + (inputVec[d] * scale) * queries[qOff + d];
      d = d + 256u;
    }
    wg_sum[tid] = dotVal;
    workgroupBarrier();

    stride = 128u;
    loop {
      if (stride == 0u) { break; }
      if (tid < stride) {
        wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    if (tid == 0u) {
      wg_logits[nSrc] = wg_sum[0];
    }
    workgroupBarrier();
    totalCount = totalCount + 1u;
  }

  if (tid == 0u) {
    var maxL: f32 = -3.402823e+38;
    var i: u32 = 0u;
    loop {
      if (i >= totalCount) { break; }
      if (wg_logits[i] > maxL) { maxL = wg_logits[i]; }
      i = i + 1u;
    }
    var sumE: f32 = 0.0;
    i = 0u;
    loop {
      if (i >= totalCount) { break; }
      let e = exp(wg_logits[i] - maxL);
      wg_weights[i] = e;
      sumE = sumE + e;
      i = i + 1u;
    }
    let invSum = 1.0 / sumE;
    i = 0u;
    loop {
      if (i >= totalCount) { break; }
      wg_weights[i] = wg_weights[i] * invSum;
      i = i + 1u;
    }
  }
  workgroupBarrier();

  var d = tid;
  loop {
    if (d >= H) { break; }
    var acc: f32 = 0.0;
    var i: u32 = 0u;
    loop {
      if (i + 4u > nSrc) { break; }
      acc = acc
        + wg_weights[i] * srcValues[i * H + d]
        + wg_weights[i + 1u] * srcValues[(i + 1u) * H + d]
        + wg_weights[i + 2u] * srcValues[(i + 2u) * H + d]
        + wg_weights[i + 3u] * srcValues[(i + 3u) * H + d];
      i = i + 4u;
    }
    loop {
      if (i >= nSrc) { break; }
      acc = acc + wg_weights[i] * srcValues[i * H + d];
      i = i + 1u;
    }
    if (ru.hasPartial != 0u) {
      acc = acc + wg_weights[nSrc] * inputVec[d];
    }
    mixedOut[d] = acc;
    d = d + 256u;
  }
}
`;

const WGSL_KLM_ATTN = /* wgsl */ `
struct AttnStepUniforms {
  t: u32,
  docStart: u32,
  inDocPos: u32,
  isDocStart: u32,
  nHead: u32,      // 8
  nKvHead: u32,    // 4
  headDim: u32,    // 64
  qd: u32,         // 512
  kd: u32,         // 256
  isFirstAttn: u32,
  eps: f32,
  ropeTheta: f32,
  attnScale: f32,
  yarnFactor: f32,
  yarnOrigMaxPos: f32,
  yarnMscale: f32,
};

@group(0) @binding(0) var<uniform> au: AttnStepUniforms;
@group(0) @binding(1) var<storage, read> qRaw: array<f32>;        // [qd]
@group(0) @binding(2) var<storage, read> kRaw: array<f32>;        // [kd]
@group(0) @binding(3) var<storage, read> vRaw: array<f32>;        // [kd]
@group(0) @binding(4) var<storage, read> qNormW: array<f32>;      // [headDim]
@group(0) @binding(5) var<storage, read> kNormW: array<f32>;      // [headDim]
@group(0) @binding(6) var<storage, read> valueMix: array<f32>;    // [2]
@group(0) @binding(7) var<storage, read_write> vFirst: array<f32>; // [kd]
@group(0) @binding(8) var<storage, read_write> qVec: array<f32>;   // [qd]
@group(0) @binding(9) var<storage, read_write> kCache: array<f32>; // [maxLen * kd]
@group(0) @binding(10) var<storage, read_write> vCache: array<f32>; // [maxLen * kd]
@group(0) @binding(11) var<storage, read_write> attnOut: array<f32>; // [qd]

var<workgroup> wg_head: array<f32, 64>;
var<workgroup> dot_wg: array<f32, 64>;
var<workgroup> dot4_wg: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn klm_attn_prep_q(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let w = wid.x;
  let j = lid.x;
  if (w >= au.nHead) { return; }
  let hd = au.headDim;
  let halfHd = hd >> 1u;

  let hOff = w * hd;
  let val = qRaw[hOff + j];
  wg_head[j] = val;
  dot_wg[j] = val * val;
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

  let scale = inverseSqrt(dot_wg[0] / f32(hd) + au.eps);
  wg_head[j] = wg_head[j] * scale * qNormW[j];
  workgroupBarrier();

  let pairIdx = j % halfHd;
  var freq = 1.0 / pow(au.ropeTheta, f32(2u * pairIdx) / f32(hd));
  if (au.yarnFactor > 1.0) {
    let twoPi = 6.283185307179586;
    let denom = 2.0 * log(au.ropeTheta);
    let lowF = f32(hd) * log(au.yarnOrigMaxPos / (32.0 * twoPi)) / denom;
    let highF = f32(hd) * log(au.yarnOrigMaxPos / twoPi) / denom;
    let low = max(floor(lowF), 0.0);
    let high = min(ceil(highF), f32(hd - 1u));
    let span = max(high - low, 1e-3);
    let ramp = clamp((f32(pairIdx) - low) / span, 0.0, 1.0);
    freq = (freq / au.yarnFactor) * ramp + freq * (1.0 - ramp);
  }
  let ang = f32(au.inDocPos) * freq;
  let cs = cos(ang) * au.yarnMscale;
  let sn = sin(ang) * au.yarnMscale;
  let a = wg_head[pairIdx];
  let b = wg_head[pairIdx + halfHd];
  qVec[hOff + j] = select(a * sn + b * cs, a * cs - b * sn, j < halfHd);
}

@compute @workgroup_size(64)
fn klm_attn_prep_kv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let kvH = wid.x;
  let j = lid.x;
  if (kvH >= au.nKvHead) { return; }
  let hd = au.headDim;
  let halfHd = hd >> 1u;

  let kvOff = kvH * hd;
  let kVal = kRaw[kvOff + j];
  wg_head[j] = kVal;
  dot_wg[j] = kVal * kVal;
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

  let scale = inverseSqrt(dot_wg[0] / f32(hd) + au.eps);
  wg_head[j] = wg_head[j] * scale * kNormW[j];
  workgroupBarrier();

  let pairIdx = j % halfHd;
  var freq = 1.0 / pow(au.ropeTheta, f32(2u * pairIdx) / f32(hd));
  if (au.yarnFactor > 1.0) {
    let twoPi = 6.283185307179586;
    let denom = 2.0 * log(au.ropeTheta);
    let lowF = f32(hd) * log(au.yarnOrigMaxPos / (32.0 * twoPi)) / denom;
    let highF = f32(hd) * log(au.yarnOrigMaxPos / twoPi) / denom;
    let low = max(floor(lowF), 0.0);
    let high = min(ceil(highF), f32(hd - 1u));
    let span = max(high - low, 1e-3);
    let ramp = clamp((f32(pairIdx) - low) / span, 0.0, 1.0);
    freq = (freq / au.yarnFactor) * ramp + freq * (1.0 - ramp);
  }
  let ang = f32(au.inDocPos) * freq;
  let cs = cos(ang) * au.yarnMscale;
  let sn = sin(ang) * au.yarnMscale;
  let a = wg_head[pairIdx];
  let b = wg_head[pairIdx + halfHd];
  let dst = au.t * au.kd + kvOff + j;
  kCache[dst] = select(a * sn + b * cs, a * cs - b * sn, j < halfHd);

  let vCur = vRaw[kvOff + j];
  if (au.isFirstAttn != 0u) {
    vFirst[kvOff + j] = vCur;
  }
  let vf = select(vFirst[kvOff + j], vCur, au.isFirstAttn != 0u);
  vCache[dst] = valueMix[0] * vCur + valueMix[1] * vf;
}

// GQA online softmax: 8 workgroups x 64 threads
@compute @workgroup_size(64)
fn klm_attention_step(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let head = wid.x;
  let j = lid.x;
  let kvRatio = au.nHead / au.nKvHead;
  let kvHead = head / kvRatio;
  let qOff = head * au.headDim;
  let kvOff = kvHead * au.headDim;
  let qVal = qVec[qOff + j];

  var maxScore: f32 = 0.0;
  var sumExp: f32 = 0.0;
  var acc: f32 = 0.0;

  var s = au.docStart;
  loop {
    if (s + 3u > au.t) { break; }
    let b0 = s * au.kd + kvOff + j;
    let b1 = (s + 1u) * au.kd + kvOff + j;
    let b2 = (s + 2u) * au.kd + kvOff + j;
    let b3 = (s + 3u) * au.kd + kvOff + j;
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

    let scores = dot4_wg[0] * au.attnScale;
    let v0 = vCache[b0];
    let v1 = vCache[b1];
    let v2 = vCache[b2];
    let v3 = vCache[b3];
    workgroupBarrier();

    if (s == au.docStart) {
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
    if (s > au.t) { break; }
    let kvBase = s * au.kd + kvOff;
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

    let score = dot_wg[0] * au.attnScale;
    let vVal = vCache[kvBase + j];
    if (s == au.docStart) {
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

const WGSL_GDN_HDR = /* wgsl */ `
struct GdnStepUniforms {
  inDocPos: u32,
  isDocStart: u32,
  inner: u32,      // 512
  gdnHeads: u32,   // 4
  gdnHeadDim: u32, // 128
  decayFloor: f32, // -20.0
  gdnNormEps: f32, // 1e-5
  invSqrtD: f32,   // 1 / sqrt(128)
};
`;

const WGSL_SHORT_CONV = WGSL_GDN_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> gu: GdnStepUniforms;
@group(0) @binding(1) var<storage, read> projIn: array<f32>;        // [inner]
@group(0) @binding(2) var<storage, read> convW: array<f32>;         // [inner * 4]
@group(0) @binding(3) var<storage, read_write> winBuf: array<f32>;  // [3 * inner]
@group(0) @binding(4) var<storage, read_write> convOut: array<f32>; // [inner]

// Pass 1: Short causal depthwise conv (kernel=4, doc-start masked via select) + SiLU
@compute @workgroup_size(256)
fn short_conv_silu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let inner = gu.inner;
  if (c >= inner) { return; }

  let w0 = winBuf[c];
  let w1 = winBuf[inner + c];
  let w2 = winBuf[2u * inner + c];
  let xCur = projIn[c];

  let cw = c * 4u;
  let conv = select(0.0, w0 * convW[cw], gu.inDocPos >= 3u)
           + select(0.0, w1 * convW[cw + 1u], gu.inDocPos >= 2u)
           + select(0.0, w2 * convW[cw + 2u], gu.inDocPos >= 1u)
           + xCur * convW[cw + 3u];
  convOut[c] = conv / (1.0 + exp(-conv));

  winBuf[c] = w1;
  winBuf[inner + c] = w2;
  winBuf[2u * inner + c] = xCur;
}
`;

const WGSL_GDN_DECAY = WGSL_GDN_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> gu: GdnStepUniforms;
@group(0) @binding(1) var<storage, read> fRaw: array<f32>;     // [inner]
@group(0) @binding(2) var<storage, read> dtBias: array<f32>;   // [inner]
@group(0) @binding(3) var<storage, read> aLog: array<f32>;     // [4]
@group(0) @binding(4) var<storage, read_write> gOut: array<f32>; // [inner]

@compute @workgroup_size(256)
fn gdn_log_decay(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= gu.inner) { return; }
  let head = idx / gu.gdnHeadDim;
  let s = fRaw[idx] + dtBias[idx];
  var logAct: f32 = s;
  if (s >= -20.0) {
    var sp: f32 = 0.0;
    if (s > 20.0) {
      sp = s + log(1.0 + exp(-s));
    } else {
      sp = log(1.0 + exp(s));
    }
    logAct = log(sp);
  }
  let logMag = aLog[head] + logAct;
  let ceiling = log(-gu.decayFloor);
  gOut[idx] = select(-exp(logMag), gu.decayFloor, logMag >= ceiling);
}
`;

const WGSL_GDN_RECURRENCE = WGSL_GDN_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> gu: GdnStepUniforms;
@group(0) @binding(1) var<storage, read> qConv: array<f32>;       // [inner]
@group(0) @binding(2) var<storage, read> kConv: array<f32>;       // [inner]
@group(0) @binding(3) var<storage, read> vConv: array<f32>;       // [inner]
@group(0) @binding(4) var<storage, read> gDecay: array<f32>;      // [inner]
@group(0) @binding(5) var<storage, read> bRaw: array<f32>;        // [inner]
@group(0) @binding(6) var<storage, read> wRaw: array<f32>;        // [inner]
@group(0) @binding(7) var<storage, read_write> state: array<f32>; // [4 * 128 * 128]
@group(0) @binding(8) var<storage, read_write> gdnO: array<f32>;  // [inner]

var<workgroup> wg_qnorm: array<f32, 128>;
var<workgroup> wg_knorm: array<f32, 128>;
var<workgroup> wg_bk: array<f32, 128>;
var<workgroup> wg_decay: array<f32, 128>;
var<workgroup> wg_red_q: array<f32, 128>;
var<workgroup> wg_red_k: array<f32, 128>;

@compute @workgroup_size(128)
fn gdn_recurrence(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let d = lid.x;
  let hd = gu.gdnHeadDim;
  let hOff = h * hd;
  let idx = hOff + d;

  let qVal = qConv[idx];
  let kVal = kConv[idx];
  wg_red_q[d] = qVal * qVal;
  wg_red_k[d] = kVal * kVal;
  workgroupBarrier();

  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride) {
      wg_red_q[d] = wg_red_q[d] + wg_red_q[d + stride];
      wg_red_k[d] = wg_red_k[d] + wg_red_k[d + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let qScale = inverseSqrt(wg_red_q[0] + 1e-6) * gu.invSqrtD;
  let kScale = inverseSqrt(wg_red_k[0] + 1e-6);

  let qN = qVal * qScale;
  let kN = kVal * kScale;
  let bSig = 1.0 / (1.0 + exp(-bRaw[idx]));
  wg_qnorm[d] = qN;
  wg_knorm[d] = kN;
  wg_bk[d] = bSig * kN;
  wg_decay[d] = select(exp(gDecay[idx]), 0.0, gu.isDocStart != 0u);
  workgroupBarrier();

  let sBase = h * hd * hd;
  var eraseVal: f32 = 0.0;
  var kk: u32 = 0u;
  loop {
    if (kk + 4u > hd) { break; }
    let a0 = sBase + kk * hd + d;
    let a1 = a0 + hd;
    let a2 = a1 + hd;
    let a3 = a2 + hd;
    let sd0 = select(state[a0] * wg_decay[kk], 0.0, gu.isDocStart != 0u);
    let sd1 = select(state[a1] * wg_decay[kk + 1u], 0.0, gu.isDocStart != 0u);
    let sd2 = select(state[a2] * wg_decay[kk + 2u], 0.0, gu.isDocStart != 0u);
    let sd3 = select(state[a3] * wg_decay[kk + 3u], 0.0, gu.isDocStart != 0u);
    state[a0] = sd0;
    state[a1] = sd1;
    state[a2] = sd2;
    state[a3] = sd3;
    eraseVal = eraseVal + wg_bk[kk] * sd0 + wg_bk[kk + 1u] * sd1 + wg_bk[kk + 2u] * sd2 + wg_bk[kk + 3u] * sd3;
    kk = kk + 4u;
  }
  loop {
    if (kk >= hd) { break; }
    let sAddr = sBase + kk * hd + d;
    let sDecayed = select(state[sAddr] * wg_decay[kk], 0.0, gu.isDocStart != 0u);
    state[sAddr] = sDecayed;
    eraseVal = eraseVal + wg_bk[kk] * sDecayed;
    kk = kk + 1u;
  }

  let wSig = 1.0 / (1.0 + exp(-wRaw[idx]));
  let delta = wSig * vConv[idx] - eraseVal;

  var oVal: f32 = 0.0;
  kk = 0u;
  loop {
    if (kk + 4u > hd) { break; }
    let a0 = sBase + kk * hd + d;
    let a1 = a0 + hd;
    let a2 = a1 + hd;
    let a3 = a2 + hd;
    let sn0 = state[a0] + wg_knorm[kk] * delta;
    let sn1 = state[a1] + wg_knorm[kk + 1u] * delta;
    let sn2 = state[a2] + wg_knorm[kk + 2u] * delta;
    let sn3 = state[a3] + wg_knorm[kk + 3u] * delta;
    state[a0] = sn0;
    state[a1] = sn1;
    state[a2] = sn2;
    state[a3] = sn3;
    oVal = oVal + wg_qnorm[kk] * sn0 + wg_qnorm[kk + 1u] * sn1 + wg_qnorm[kk + 2u] * sn2 + wg_qnorm[kk + 3u] * sn3;
    kk = kk + 4u;
  }
  loop {
    if (kk >= hd) { break; }
    let sAddr = sBase + kk * hd + d;
    let sNew = state[sAddr] + wg_knorm[kk] * delta;
    state[sAddr] = sNew;
    oVal = oVal + wg_qnorm[kk] * sNew;
    kk = kk + 1u;
  }

  gdnO[idx] = oVal;
}
`;

const WGSL_GDN_ONORM = WGSL_GDN_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> gu: GdnStepUniforms;
@group(0) @binding(1) var<storage, read> oNormW: array<f32>;        // [128]
@group(0) @binding(2) var<storage, read> gGate: array<f32>;         // [inner]
@group(0) @binding(3) var<storage, read> g1Bias: array<f32>;        // [inner]
@group(0) @binding(8) var<storage, read_write> gdnOGated: array<f32>; // [inner]

var<workgroup> wg_red: array<f32, 128>;

@compute @workgroup_size(128)
fn gdn_o_norm_gate(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let d = lid.x;
  let hd = gu.gdnHeadDim;
  let idx = h * hd + d;

  let v = gdnOGated[idx];
  wg_red[d] = v * v;
  workgroupBarrier();

  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride) {
      wg_red[d] = wg_red[d] + wg_red[d + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let scale = inverseSqrt(wg_red[0] / f32(hd) + gu.gdnNormEps);
  let normed = v * scale * oNormW[d];
  let gVal = gGate[idx] + g1Bias[idx];
  gdnOGated[idx] = normed * (1.0 / (1.0 + exp(-gVal)));
}
`;

const WGSL_MATMUL_BATCH = /* wgsl */ `
struct OpUniforms {
  rows: u32,
  cols: u32,
  inStride: u32,
  inOffset: u32,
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

var<workgroup> wg_batch: array<f32, 1280>;

@compute @workgroup_size(64)
fn matmul_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= op.rows) { return; }
  let tid = lid.x;
  let cols4 = op.cols >> 2u;
  let inStride4 = select(cols4, op.inStride >> 2u, op.inStride != 0u);
  let inOff4 = op.inOffset >> 2u;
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
        acc[b] = acc[b] + dot(wv, x4[b * inStride4 + inOff4 + c]);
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

const WGSL_KLM_BATCH_HDR = /* wgsl */ `
struct KlmBatchSlotInfo {
  t: u32,
  docStart: u32,
  inDocPos: u32,
  isDocStart: u32,
};

struct KlmBatchStepUniforms {
  hiddenSize: u32,
  qd: u32,
  kd: u32,
  inner: u32,
  nHead: u32,
  nKvHead: u32,
  headDim: u32,
  gdnHeads: u32,
  gdnHeadDim: u32,
  interSize: u32,
  maxSources: u32,
  kvCap: u32,
  batchSize: u32,
  activeMask: u32,
  eps: f32,
  ropeTheta: f32,
  attnScale: f32,
  yarnFactor: f32,
  yarnOrigMaxPos: f32,
  yarnMscale: f32,
  decayFloor: f32,
  gdnNormEps: f32,
  invSqrtD: f32,
  pad0: f32,
  slots: array<KlmBatchSlotInfo, 20>,
};
`;

const WGSL_KLM_ELEM_BATCH = WGSL_KLM_BATCH_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> bsu: KlmBatchStepUniforms;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> wg_f32: array<f32, 256>;

@compute @workgroup_size(256)
fn rmsnorm_weighted_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let slot = wid.y;
  if (slot >= bsu.batchSize || ((bsu.activeMask >> slot) & 1u) == 0u) { return; }
  let tid = lid.x;
  let dim = bsu.hiddenSize;
  let off = slot * dim;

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
    out[off + i] = a[off + i] * scale * b[i];
    i = i + 256u;
  }
}

@compute @workgroup_size(256)
fn swiglu_packed_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  let slot = gid.y;
  let inter = bsu.interSize;
  if (slot >= bsu.batchSize || ((bsu.activeMask >> slot) & 1u) == 0u || j >= inter) { return; }
  let inBase = slot * (2u * inter);
  let outBase = slot * inter;
  let g = a[inBase + j];
  out[outBase + j] = (g / (1.0 + exp(-g))) * a[inBase + inter + j];
}

@compute @workgroup_size(256)
fn add_two_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let slot = gid.y;
  let H = bsu.hiddenSize;
  if (slot >= bsu.batchSize || ((bsu.activeMask >> slot) & 1u) == 0u || i >= H) { return; }
  let off = slot * H + i;
  out[off] = a[off] + b[off];
}

@compute @workgroup_size(256)
fn mul_sigmoid_gate_packed_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let slot = gid.y;
  let H = bsu.hiddenSize;
  if (slot >= bsu.batchSize || ((bsu.activeMask >> slot) & 1u) == 0u || i >= H) { return; }
  let attnStride = bsu.qd + 2u * bsu.kd + H;
  let gateOff = slot * attnStride + bsu.qd + 2u * bsu.kd + i;
  let g = a[gateOff];
  let outOff = slot * H + i;
  out[outOff] = out[outOff] * (1.0 / (1.0 + exp(-g)));
}
`;

const WGSL_KLM_ATTN_RES_BATCH = WGSL_KLM_BATCH_HDR + /* wgsl */ `
struct ResUniforms {
  dim: u32,
  slot: u32,
  queryIdx: u32,
  hasPartial: u32,
  eps: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> ru: ResUniforms;
@group(0) @binding(1) var<storage, read> inputVec: array<f32>;         // [B * H]
@group(0) @binding(2) var<storage, read> queries: array<f32>;          // [49 * H]
@group(0) @binding(3) var<storage, read_write> srcValues: array<f32>;  // [B * maxSources * H]
@group(0) @binding(4) var<storage, read_write> srcNormed: array<f32>;  // [B * maxSources * H]
@group(0) @binding(5) var<storage, read_write> mixedOut: array<f32>;   // [B * H]
@group(0) @binding(6) var<uniform> bsu: KlmBatchStepUniforms;

var<workgroup> wg_sum: array<f32, 256>;
var<workgroup> wg_sum4: array<vec4<f32>, 256>;
var<workgroup> wg_logits: array<f32, 32>;
var<workgroup> wg_weights: array<f32, 32>;

@compute @workgroup_size(256)
fn attn_res_add_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b = wid.y;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u) { return; }
  let tid = lid.x;
  let H = ru.dim;
  let inOff = b * H;
  let dstOff = (b * bsu.maxSources + ru.slot) * H;

  var ss: f32 = 0.0;
  var d = tid;
  loop {
    if (d >= H) { break; }
    let v = inputVec[inOff + d];
    srcValues[dstOff + d] = v;
    ss = ss + v * v;
    d = d + 256u;
  }
  wg_sum[tid] = ss;
  workgroupBarrier();

  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let scale = inverseSqrt(wg_sum[0] / f32(H) + ru.eps);
  d = tid;
  loop {
    if (d >= H) { break; }
    srcNormed[dstOff + d] = inputVec[inOff + d] * scale;
    d = d + 256u;
  }
}

@compute @workgroup_size(256)
fn attn_res_mix_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b = wid.y;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u) { return; }
  let tid = lid.x;
  let H = ru.dim;
  let nSrc = ru.slot;
  let qOff = ru.queryIdx * H;
  let bSrcOff = b * bsu.maxSources * H;
  let inOff = b * H;

  var s: u32 = 0u;
  loop {
    if (s + 4u > nSrc) { break; }
    let sOff0 = bSrcOff + s * H;
    let sOff1 = sOff0 + H;
    let sOff2 = sOff1 + H;
    let sOff3 = sOff2 + H;
    var dv = vec4<f32>(0.0);
    var d = tid;
    loop {
      if (d >= H) { break; }
      let qv = queries[qOff + d];
      dv.x = dv.x + srcNormed[sOff0 + d] * qv;
      dv.y = dv.y + srcNormed[sOff1 + d] * qv;
      dv.z = dv.z + srcNormed[sOff2 + d] * qv;
      dv.w = dv.w + srcNormed[sOff3 + d] * qv;
      d = d + 256u;
    }
    wg_sum4[tid] = dv;
    workgroupBarrier();

    var stride = 128u;
    loop {
      if (stride == 0u) { break; }
      if (tid < stride) {
        wg_sum4[tid] = wg_sum4[tid] + wg_sum4[tid + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    if (tid == 0u) {
      let sums = wg_sum4[0];
      wg_logits[s] = sums.x;
      wg_logits[s + 1u] = sums.y;
      wg_logits[s + 2u] = sums.z;
      wg_logits[s + 3u] = sums.w;
    }
    workgroupBarrier();
    s = s + 4u;
  }

  loop {
    if (s >= nSrc) { break; }
    let sOff = bSrcOff + s * H;
    var dotVal: f32 = 0.0;
    var d = tid;
    loop {
      if (d >= H) { break; }
      dotVal = dotVal + srcNormed[sOff + d] * queries[qOff + d];
      d = d + 256u;
    }
    wg_sum[tid] = dotVal;
    workgroupBarrier();

    var stride = 128u;
    loop {
      if (stride == 0u) { break; }
      if (tid < stride) {
        wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    if (tid == 0u) {
      wg_logits[s] = wg_sum[0];
    }
    workgroupBarrier();
    s = s + 1u;
  }

  var totalCount = nSrc;
  if (ru.hasPartial != 0u) {
    var ss: f32 = 0.0;
    var d = tid;
    loop {
      if (d >= H) { break; }
      let v = inputVec[inOff + d];
      ss = ss + v * v;
      d = d + 256u;
    }
    wg_sum[tid] = ss;
    workgroupBarrier();

    var stride = 128u;
    loop {
      if (stride == 0u) { break; }
      if (tid < stride) {
        wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    let scale = inverseSqrt(wg_sum[0] / f32(H) + ru.eps);
    workgroupBarrier();

    var dotVal: f32 = 0.0;
    d = tid;
    loop {
      if (d >= H) { break; }
      dotVal = dotVal + (inputVec[inOff + d] * scale) * queries[qOff + d];
      d = d + 256u;
    }
    wg_sum[tid] = dotVal;
    workgroupBarrier();

    stride = 128u;
    loop {
      if (stride == 0u) { break; }
      if (tid < stride) {
        wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    if (tid == 0u) {
      wg_logits[nSrc] = wg_sum[0];
    }
    workgroupBarrier();
    totalCount = totalCount + 1u;
  }

  if (tid == 0u) {
    var maxL: f32 = -3.402823e+38;
    var i: u32 = 0u;
    loop {
      if (i >= totalCount) { break; }
      if (wg_logits[i] > maxL) { maxL = wg_logits[i]; }
      i = i + 1u;
    }
    var sumE: f32 = 0.0;
    i = 0u;
    loop {
      if (i >= totalCount) { break; }
      let e = exp(wg_logits[i] - maxL);
      wg_weights[i] = e;
      sumE = sumE + e;
      i = i + 1u;
    }
    let invSum = 1.0 / sumE;
    i = 0u;
    loop {
      if (i >= totalCount) { break; }
      wg_weights[i] = wg_weights[i] * invSum;
      i = i + 1u;
    }
  }
  workgroupBarrier();

  var d = tid;
  loop {
    if (d >= H) { break; }
    var acc: f32 = 0.0;
    var i: u32 = 0u;
    loop {
      if (i + 4u > nSrc) { break; }
      acc = acc
        + wg_weights[i] * srcValues[bSrcOff + i * H + d]
        + wg_weights[i + 1u] * srcValues[bSrcOff + (i + 1u) * H + d]
        + wg_weights[i + 2u] * srcValues[bSrcOff + (i + 2u) * H + d]
        + wg_weights[i + 3u] * srcValues[bSrcOff + (i + 3u) * H + d];
      i = i + 4u;
    }
    loop {
      if (i >= nSrc) { break; }
      acc = acc + wg_weights[i] * srcValues[bSrcOff + i * H + d];
      i = i + 1u;
    }
    if (ru.hasPartial != 0u) {
      acc = acc + wg_weights[nSrc] * inputVec[inOff + d];
    }
    mixedOut[inOff + d] = acc;
    d = d + 256u;
  }
}
`;

const WGSL_KLM_ATTN_PREP_Q_BATCH = WGSL_KLM_BATCH_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> bsu: KlmBatchStepUniforms;
@group(0) @binding(1) var<storage, read> qRaw: array<f32>;
@group(0) @binding(2) var<storage, read> qNormW: array<f32>;
@group(0) @binding(3) var<storage, read_write> qVec: array<f32>;

var<workgroup> wg_head: array<f32, 64>;
var<workgroup> dot_wg: array<f32, 64>;

@compute @workgroup_size(64)
fn klm_attn_prep_q_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b = wid.y;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u) { return; }
  let head = wid.x;
  let j = lid.x;
  let hd = bsu.headDim;
  let halfHd = hd >> 1u;
  let attnStride = bsu.qd + 2u * bsu.kd + bsu.hiddenSize;
  let rawOff = b * attnStride + head * hd;
  let qOff = b * bsu.qd + head * hd;

  let val = qRaw[rawOff + j];
  wg_head[j] = val;
  dot_wg[j] = val * val;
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

  let scale = inverseSqrt(dot_wg[0] / f32(hd) + bsu.eps);
  wg_head[j] = wg_head[j] * scale * qNormW[j];
  workgroupBarrier();

  let pairIdx = j % halfHd;
  var freq = 1.0 / pow(bsu.ropeTheta, f32(2u * pairIdx) / f32(hd));
  if (bsu.yarnFactor > 1.0) {
    let twoPi = 6.283185307179586;
    let denom = 2.0 * log(bsu.ropeTheta);
    let lowF = f32(hd) * log(bsu.yarnOrigMaxPos / (32.0 * twoPi)) / denom;
    let highF = f32(hd) * log(bsu.yarnOrigMaxPos / twoPi) / denom;
    let low = max(floor(lowF), 0.0);
    let high = min(ceil(highF), f32(hd - 1u));
    let span = max(high - low, 1e-3);
    let ramp = clamp((f32(pairIdx) - low) / span, 0.0, 1.0);
    freq = (freq / bsu.yarnFactor) * ramp + freq * (1.0 - ramp);
  }
  let ang = f32(bsu.slots[b].inDocPos) * freq;
  let cs = cos(ang) * bsu.yarnMscale;
  let sn = sin(ang) * bsu.yarnMscale;
  let av = wg_head[pairIdx];
  let bv = wg_head[pairIdx + halfHd];
  qVec[qOff + j] = select(av * sn + bv * cs, av * cs - bv * sn, j < halfHd);
}
`;

const WGSL_KLM_ATTN_PREP_KV_BATCH = WGSL_KLM_BATCH_HDR + /* wgsl */ `
struct LayerAttnFlag {
  isFirstAttn: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> lf: LayerAttnFlag;
@group(0) @binding(1) var<uniform> bsu: KlmBatchStepUniforms;
@group(0) @binding(2) var<storage, read> qkvGateRaw: array<f32>;
@group(0) @binding(4) var<storage, read> kNormW: array<f32>;
@group(0) @binding(5) var<storage, read> valueMix: array<f32>;
@group(0) @binding(6) var<storage, read_write> vFirst: array<f32>;
@group(0) @binding(7) var<storage, read_write> kCache: array<f32>;
@group(0) @binding(8) var<storage, read_write> vCache: array<f32>;

var<workgroup> wg_head: array<f32, 64>;
var<workgroup> dot_wg: array<f32, 64>;

@compute @workgroup_size(64)
fn klm_attn_prep_kv_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b = wid.y;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u) { return; }
  let kvH = wid.x;
  let j = lid.x;
  let hd = bsu.headDim;
  let halfHd = hd >> 1u;
  let kvOff = kvH * hd;
  let bKdOff = b * bsu.kd + kvOff;
  let attnStride = bsu.qd + 2u * bsu.kd + bsu.hiddenSize;
  let rawKvBase = b * attnStride + bsu.qd + kvOff;

  let kVal = qkvGateRaw[rawKvBase + j];
  wg_head[j] = kVal;
  dot_wg[j] = kVal * kVal;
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

  let scale = inverseSqrt(dot_wg[0] / f32(hd) + bsu.eps);
  wg_head[j] = wg_head[j] * scale * kNormW[j];
  workgroupBarrier();

  let pairIdx = j % halfHd;
  var freq = 1.0 / pow(bsu.ropeTheta, f32(2u * pairIdx) / f32(hd));
  if (bsu.yarnFactor > 1.0) {
    let twoPi = 6.283185307179586;
    let denom = 2.0 * log(bsu.ropeTheta);
    let lowF = f32(hd) * log(bsu.yarnOrigMaxPos / (32.0 * twoPi)) / denom;
    let highF = f32(hd) * log(bsu.yarnOrigMaxPos / twoPi) / denom;
    let low = max(floor(lowF), 0.0);
    let high = min(ceil(highF), f32(hd - 1u));
    let span = max(high - low, 1e-3);
    let ramp = clamp((f32(pairIdx) - low) / span, 0.0, 1.0);
    freq = (freq / bsu.yarnFactor) * ramp + freq * (1.0 - ramp);
  }
  let slotT = bsu.slots[b].t;
  let inDocPos = bsu.slots[b].inDocPos;
  let ang = f32(inDocPos) * freq;
  let cs = cos(ang) * bsu.yarnMscale;
  let sn = sin(ang) * bsu.yarnMscale;
  let av = wg_head[pairIdx];
  let bv = wg_head[pairIdx + halfHd];
  let dst = b * bsu.kvCap * bsu.kd + slotT * bsu.kd + kvOff + j;
  kCache[dst] = select(av * sn + bv * cs, av * cs - bv * sn, j < halfHd);

  let vCur = qkvGateRaw[rawKvBase + bsu.kd + j];
  if (lf.isFirstAttn != 0u) {
    vFirst[bKdOff + j] = vCur;
  }
  let vf = select(vFirst[bKdOff + j], vCur, lf.isFirstAttn != 0u);
  vCache[dst] = valueMix[0] * vCur + valueMix[1] * vf;
}
`;

const WGSL_KLM_ATTN_STEP_BATCH = WGSL_KLM_BATCH_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> bsu: KlmBatchStepUniforms;
@group(0) @binding(1) var<storage, read> qVec: array<f32>;
@group(0) @binding(2) var<storage, read> kCache: array<f32>;
@group(0) @binding(3) var<storage, read> vCache: array<f32>;
@group(0) @binding(4) var<storage, read_write> attnOut: array<f32>;

var<workgroup> dot_wg: array<f32, 64>;
var<workgroup> dot4_wg: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn klm_attention_step_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b = wid.y;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u) { return; }
  let head = wid.x;
  let j = lid.x;
  let kvRatio = bsu.nHead / bsu.nKvHead;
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

const WGSL_KLM_SHORT_CONV_BATCH = WGSL_KLM_BATCH_HDR + /* wgsl */ `
struct ConvSliceUniform {
  inStride: u32,
  inOffset: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> bsu: KlmBatchStepUniforms;
@group(0) @binding(1) var<storage, read> projIn: array<f32>;
@group(0) @binding(2) var<storage, read> convW: array<f32>;
@group(0) @binding(3) var<storage, read_write> winBuf: array<f32>;
@group(0) @binding(4) var<storage, read_write> convOut: array<f32>;
@group(0) @binding(5) var<uniform> cu: ConvSliceUniform;

@compute @workgroup_size(256)
fn short_conv_silu_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let b = gid.y;
  let inner = bsu.inner;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u || c >= inner) { return; }

  let inDocPos = bsu.slots[b].inDocPos;
  let outOff = b * inner + c;
  let winBase = b * 3u * inner;

  let w0 = winBuf[winBase + c];
  let w1 = winBuf[winBase + inner + c];
  let w2 = winBuf[winBase + 2u * inner + c];
  let xCur = projIn[b * cu.inStride + cu.inOffset + c];

  let cw = c * 4u;
  let conv = select(0.0, w0 * convW[cw], inDocPos >= 3u)
           + select(0.0, w1 * convW[cw + 1u], inDocPos >= 2u)
           + select(0.0, w2 * convW[cw + 2u], inDocPos >= 1u)
           + xCur * convW[cw + 3u];
  convOut[outOff] = conv / (1.0 + exp(-conv));

  winBuf[winBase + c] = w1;
  winBuf[winBase + inner + c] = w2;
  winBuf[winBase + 2u * inner + c] = xCur;
}
`;

const WGSL_KLM_GDN_DECAY_BATCH = WGSL_KLM_BATCH_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> bsu: KlmBatchStepUniforms;
@group(0) @binding(1) var<storage, read> fRaw: array<f32>;
@group(0) @binding(2) var<storage, read> dtBias: array<f32>;
@group(0) @binding(3) var<storage, read> aLog: array<f32>;
@group(0) @binding(4) var<storage, read_write> gOut: array<f32>;

@compute @workgroup_size(256)
fn gdn_log_decay_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let b = gid.y;
  let inner = bsu.inner;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u || idx >= inner) { return; }

  let off = b * inner + idx;
  let head = idx / bsu.gdnHeadDim;
  let s = fRaw[off] + dtBias[idx];
  var logAct: f32 = s;
  if (s >= -20.0) {
    var sp: f32 = 0.0;
    if (s > 20.0) {
      sp = s + log(1.0 + exp(-s));
    } else {
      sp = log(1.0 + exp(s));
    }
    logAct = log(sp);
  }
  let logMag = aLog[head] + logAct;
  let ceiling = log(-bsu.decayFloor);
  gOut[off] = select(-exp(logMag), bsu.decayFloor, logMag >= ceiling);
}
`;

const WGSL_KLM_GDN_RECURRENCE_BATCH = WGSL_KLM_BATCH_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> bsu: KlmBatchStepUniforms;
@group(0) @binding(1) var<storage, read> qConv: array<f32>;
@group(0) @binding(2) var<storage, read> kConv: array<f32>;
@group(0) @binding(3) var<storage, read> vConv: array<f32>;
@group(0) @binding(4) var<storage, read> gDecay: array<f32>;
@group(0) @binding(5) var<storage, read> gdnInRaw: array<f32>;
@group(0) @binding(7) var<storage, read_write> state: array<f32>;
@group(0) @binding(8) var<storage, read_write> gdnO: array<f32>;

var<workgroup> wg_qnorm: array<f32, 128>;
var<workgroup> wg_knorm: array<f32, 128>;
var<workgroup> wg_bk: array<f32, 128>;
var<workgroup> wg_decay: array<f32, 128>;
var<workgroup> wg_red_q: array<f32, 128>;
var<workgroup> wg_red_k: array<f32, 128>;

@compute @workgroup_size(128)
fn gdn_recurrence_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b = wid.y;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u) { return; }
  let h = wid.x;
  let d = lid.x;
  let hd = bsu.gdnHeadDim;
  let idx = b * bsu.inner + h * hd + d;
  let gdnStride = 5u * bsu.inner + 2u * hd;
  let gdnInBase = b * gdnStride + h * hd + d;
  let isDocStart = bsu.slots[b].isDocStart;

  let qVal = qConv[idx];
  let kVal = kConv[idx];
  wg_red_q[d] = qVal * qVal;
  wg_red_k[d] = kVal * kVal;
  workgroupBarrier();

  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride) {
      wg_red_q[d] = wg_red_q[d] + wg_red_q[d + stride];
      wg_red_k[d] = wg_red_k[d] + wg_red_k[d + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let qScale = inverseSqrt(wg_red_q[0] + 1e-6) * bsu.invSqrtD;
  let kScale = inverseSqrt(wg_red_k[0] + 1e-6);

  let qN = qVal * qScale;
  let kN = kVal * kScale;
  let bSig = 1.0 / (1.0 + exp(-gdnInRaw[gdnInBase + 3u * bsu.inner]));
  wg_qnorm[d] = qN;
  wg_knorm[d] = kN;
  wg_bk[d] = bSig * kN;
  wg_decay[d] = select(exp(gDecay[idx]), 0.0, isDocStart != 0u);
  workgroupBarrier();

  let sBase = b * (bsu.gdnHeads * hd * hd) + h * hd * hd;
  var eraseVal: f32 = 0.0;
  var kk: u32 = 0u;
  loop {
    if (kk + 4u > hd) { break; }
    let a0 = sBase + kk * hd + d;
    let a1 = a0 + hd;
    let a2 = a1 + hd;
    let a3 = a2 + hd;
    let sd0 = select(state[a0] * wg_decay[kk], 0.0, isDocStart != 0u);
    let sd1 = select(state[a1] * wg_decay[kk + 1u], 0.0, isDocStart != 0u);
    let sd2 = select(state[a2] * wg_decay[kk + 2u], 0.0, isDocStart != 0u);
    let sd3 = select(state[a3] * wg_decay[kk + 3u], 0.0, isDocStart != 0u);
    state[a0] = sd0;
    state[a1] = sd1;
    state[a2] = sd2;
    state[a3] = sd3;
    eraseVal = eraseVal + wg_bk[kk] * sd0 + wg_bk[kk + 1u] * sd1 + wg_bk[kk + 2u] * sd2 + wg_bk[kk + 3u] * sd3;
    kk = kk + 4u;
  }
  loop {
    if (kk >= hd) { break; }
    let sAddr = sBase + kk * hd + d;
    let sDecayed = select(state[sAddr] * wg_decay[kk], 0.0, isDocStart != 0u);
    state[sAddr] = sDecayed;
    eraseVal = eraseVal + wg_bk[kk] * sDecayed;
    kk = kk + 1u;
  }

  let wSig = 1.0 / (1.0 + exp(-gdnInRaw[gdnInBase + 4u * bsu.inner]));
  let delta = wSig * vConv[idx] - eraseVal;

  var oVal: f32 = 0.0;
  kk = 0u;
  loop {
    if (kk + 4u > hd) { break; }
    let a0 = sBase + kk * hd + d;
    let a1 = a0 + hd;
    let a2 = a1 + hd;
    let a3 = a2 + hd;
    let sn0 = state[a0] + wg_knorm[kk] * delta;
    let sn1 = state[a1] + wg_knorm[kk + 1u] * delta;
    let sn2 = state[a2] + wg_knorm[kk + 2u] * delta;
    let sn3 = state[a3] + wg_knorm[kk + 3u] * delta;
    state[a0] = sn0;
    state[a1] = sn1;
    state[a2] = sn2;
    state[a3] = sn3;
    oVal = oVal + wg_qnorm[kk] * sn0 + wg_qnorm[kk + 1u] * sn1 + wg_qnorm[kk + 2u] * sn2 + wg_qnorm[kk + 3u] * sn3;
    kk = kk + 4u;
  }
  loop {
    if (kk >= hd) { break; }
    let sAddr = sBase + kk * hd + d;
    let sNew = state[sAddr] + wg_knorm[kk] * delta;
    state[sAddr] = sNew;
    oVal = oVal + wg_qnorm[kk] * sNew;
    kk = kk + 1u;
  }

  gdnO[idx] = oVal;
}
`;

const WGSL_KLM_GDN_ONORM_BATCH = WGSL_KLM_BATCH_HDR + /* wgsl */ `
@group(0) @binding(0) var<uniform> bsu: KlmBatchStepUniforms;
@group(0) @binding(1) var<storage, read> oNormW: array<f32>;
@group(0) @binding(2) var<storage, read> gGate: array<f32>;
@group(0) @binding(3) var<storage, read> g1Bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> gdnOGated: array<f32>;

var<workgroup> wg_red: array<f32, 128>;

@compute @workgroup_size(128)
fn gdn_o_norm_gate_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b = wid.y;
  if (b >= bsu.batchSize || ((bsu.activeMask >> b) & 1u) == 0u) { return; }
  let h = wid.x;
  let d = lid.x;
  let hd = bsu.gdnHeadDim;
  let chanIdx = h * hd + d;
  let idx = b * bsu.inner + chanIdx;

  let v = gdnOGated[idx];
  wg_red[d] = v * v;
  workgroupBarrier();

  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride) {
      wg_red[d] = wg_red[d] + wg_red[d + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let scale = inverseSqrt(wg_red[0] / f32(hd) + bsu.gdnNormEps);
  let normed = v * scale * oNormW[d];
  let gVal = gGate[idx] + g1Bias[chanIdx];
  gdnOGated[idx] = normed * (1.0 / (1.0 + exp(-gVal)));
}
`;

interface KlmGpuAttentionBlock {
  isAttention: true;
  mixerNorm: GPUBuffer;
  ffnNorm: GPUBuffer;
  qkvGateProj: GPUBuffer;
  oProj: GPUBuffer;
  qNorm: GPUBuffer;
  kNorm: GPUBuffer;
  valueMix: GPUBuffer;
  ffnGateUp: GPUBuffer;
  ffnDown: GPUBuffer;
  kCache: GPUBuffer;
  vCache: GPUBuffer;
  isFirstAttn: boolean;
  bgResMixMixer: GPUBindGroup;
  bgMixerNorm: GPUBindGroup;
  bgQkvGate: GPUBindGroup;
  bgAttnPrepQ: GPUBindGroup;
  bgAttnPrepKv: GPUBindGroup;
  bgAttnStep: GPUBindGroup;
  bgAttnGate: GPUBindGroup;
  bgOProj: GPUBindGroup;
  bgResMixFfn: GPUBindGroup;
  bgFfnNorm: GPUBindGroup;
  bgFfnGateUp: GPUBindGroup;
  bgFfnSwiglu: GPUBindGroup;
  bgFfnDown: GPUBindGroup;
  bgBlockSum: GPUBindGroup;
  bgResAddBlock: GPUBindGroup;
}

interface KlmGpuGdnBlock {
  isAttention: false;
  mixerNorm: GPUBuffer;
  ffnNorm: GPUBuffer;
  gdnInProj: GPUBuffer;
  f1Proj: GPUBuffer;
  g1Proj: GPUBuffer;
  g1Bias: GPUBuffer;
  qConvW: GPUBuffer;
  kConvW: GPUBuffer;
  vConvW: GPUBuffer;
  aLog: GPUBuffer;
  dtBias: GPUBuffer;
  oNorm: GPUBuffer;
  oProj: GPUBuffer;
  ffnGateUp: GPUBuffer;
  ffnDown: GPUBuffer;
  gdnState: GPUBuffer;
  winQ: GPUBuffer;
  winK: GPUBuffer;
  winV: GPUBuffer;
  bgResMixMixer: GPUBindGroup;
  bgMixerNorm: GPUBindGroup;
  bgGdnIn: GPUBindGroup;
  bgF1: GPUBindGroup;
  bgG1: GPUBindGroup;
  bgConvQ: GPUBindGroup;
  bgConvK: GPUBindGroup;
  bgConvV: GPUBindGroup;
  bgLogDecay: GPUBindGroup;
  bgRecurrence: GPUBindGroup;
  bgONormGate: GPUBindGroup;
  bgOProj: GPUBindGroup;
  bgResMixFfn: GPUBindGroup;
  bgFfnNorm: GPUBindGroup;
  bgFfnGateUp: GPUBindGroup;
  bgFfnSwiglu: GPUBindGroup;
  bgFfnDown: GPUBindGroup;
  bgBlockSum: GPUBindGroup;
  bgResAddBlock: GPUBindGroup;
}

type KlmGpuBlock = KlmGpuAttentionBlock | KlmGpuGdnBlock;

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

export class KlmWebGpuEngine implements InferenceEngine {
  private device: GPUDevice | null = null;
  private adapterDetails: AdapterDetails | null = null;
  private tokenizer: Boris2Tokenizer | null = null;
  private cfg: KlmArchitectureConfig;

  private embedTokensCpu: Float32Array | null = null;
  private lmHeadGpu: GPUBuffer | null = null;
  private finalNormGpu: GPUBuffer | null = null;
  private attnResQueriesGpu: GPUBuffer | null = null;
  private memoryData: {
    bigramKeys: Int32Array;
    bigram: Float32Array;
    bigramProj: Float32Array;
    trigramKeys: BigInt64Array;
    trigram: Float32Array;
    trigramProj: Float32Array;
  } | null = null;
  private blocks: KlmGpuBlock[] = [];

  // Shared GPU scratch buffers
  private embedInBuf: GPUBuffer | null = null;
  private ngramInBuf: GPUBuffer | null = null;
  private srcValuesBuf: GPUBuffer | null = null;
  private srcNormedBuf: GPUBuffer | null = null;
  private mixedBuf: GPUBuffer | null = null;
  private normBuf: GPUBuffer | null = null;
  private mixerOutBuf: GPUBuffer | null = null;
  private blockSumBuf: GPUBuffer | null = null;

  private attnProjOutBuf: GPUBuffer | null = null;
  private vFirstBuf: GPUBuffer | null = null;
  private qVecBuf: GPUBuffer | null = null;
  private attnOutBuf: GPUBuffer | null = null;

  private gdnInOutBuf: GPUBuffer | null = null;
  private gdnQConvBuf: GPUBuffer | null = null;
  private gdnKConvBuf: GPUBuffer | null = null;
  private gdnVConvBuf: GPUBuffer | null = null;
  private gdnFBuf: GPUBuffer | null = null;
  private gdnGBuf: GPUBuffer | null = null;
  private gdnGateBuf: GPUBuffer | null = null;
  private gdnOBuf: GPUBuffer | null = null;

  private ffnGateUpBuf: GPUBuffer | null = null;
  private ffnActBuf: GPUBuffer | null = null;
  private ffnDownBuf: GPUBuffer | null = null;

  private logitsBuf: GPUBuffer | null = null;
  private argmaxCandBuf: GPUBuffer | null = null;
  private argmaxOutBuf: GPUBuffer | null = null;
  private argmaxReadBuf: GPUBuffer | null = null;
  private logitsReadBuf: GPUBuffer | null = null;
  private suppressUniformBuf: GPUBuffer | null = null;
  private suppressIdsBuf: GPUBuffer | null = null;
  private suppressIdsCapacity = 0;
  private cachedSuppressKey = '';
  private cachedSuppressCount = 0;

  private gdnStepUniformBuf: GPUBuffer | null = null;
  private attnStepFirstUniformBuf: GPUBuffer | null = null;
  private attnStepOtherUniformBuf: GPUBuffer | null = null;
  private paramUniforms: GPUBuffer[] = [];

  private gdnStepAb = new ArrayBuffer(32);
  private gdnStepU32 = new Uint32Array(this.gdnStepAb);
  private gdnStepF32 = new Float32Array(this.gdnStepAb);
  private attnStepAb = new ArrayBuffer(64);
  private attnStepU32 = new Uint32Array(this.attnStepAb);
  private attnStepF32 = new Float32Array(this.attnStepAb);
  private suppressUniformAb = new ArrayBuffer(16);
  private suppressUniformU32 = new Uint32Array(this.suppressUniformAb);
  private ngramHostScratch = new Float32Array(0);

  private bgResAddEmbed: GPUBindGroup | null = null;
  private bgResAddNgram: GPUBindGroup | null = null;
  private bgResMixFinal: GPUBindGroup | null = null;
  private bgFinalRms: GPUBindGroup | null = null;
  private bgLmHead: GPUBindGroup | null = null;
  private bgSuppressLogits: GPUBindGroup | null = null;
  private bgArgmax1: GPUBindGroup | null = null;
  private bgArgmax2: GPUBindGroup | null = null;

  // Reusable Swarm GPU workspace across waves & multi-round tool calls
  private swarmWorkspace: {
    capB: number;
    capKv: number;
    ownedBufs: GPUBuffer[];
    batchCtrlBuf: GPUBuffer;
    batchStepUniformBuf: GPUBuffer;
    argmaxBatchUniformBuf: GPUBuffer;
    embedInBatchBuf: GPUBuffer;
    ngramInBatchBuf: GPUBuffer;
    srcValuesBatchBuf: GPUBuffer;
    srcNormedBatchBuf: GPUBuffer;
    mixedBatchBuf: GPUBuffer;
    normBatchBuf: GPUBuffer;
    mixerOutBatchBuf: GPUBuffer;
    blockSumBatchBuf: GPUBuffer;
    attnProjOutBatchBuf: GPUBuffer;
    vFirstBatchBuf: GPUBuffer;
    qVecBatchBuf: GPUBuffer;
    attnOutBatchBuf: GPUBuffer;
    gdnInOutBatchBuf: GPUBuffer;
    gdnQConvBatchBuf: GPUBuffer;
    gdnKConvBatchBuf: GPUBuffer;
    gdnVConvBatchBuf: GPUBuffer;
    gdnFBatchBuf: GPUBuffer;
    gdnGBatchBuf: GPUBuffer;
    gdnGateBatchBuf: GPUBuffer;
    gdnOBatchBuf: GPUBuffer;
    ffnGateUpBatchBuf: GPUBuffer;
    ffnActBatchBuf: GPUBuffer;
    ffnDownBatchBuf: GPUBuffer;
    logitsBatchBuf: GPUBuffer;
    logitsBatchReadBuf: GPUBuffer;
    argmaxBatchOutBuf: GPUBuffer;
    argmaxBatchReadBuf: GPUBuffer;
    batchSuppressIdsBuf: GPUBuffer | null;
    batchSuppressCap: number;
    cachedBatchSuppressKey: string;
    bgSuppressBatch: GPUBindGroup | null;
    bgArgmaxBatch: GPUBindGroup;
    bgResAddEmbedBatch: GPUBindGroup;
    bgResAddNgramBatch: GPUBindGroup;
    bgResMixFinalBatch: GPUBindGroup;
    bgFinalRmsBatch: GPUBindGroup;
    bgLmHeadBatch: GPUBindGroup;
    batchBlocks: Array<
      | {
          isAttention: true;
          kCacheBatch: GPUBuffer;
          vCacheBatch: GPUBuffer;
          bgResMixMixer: GPUBindGroup;
          bgMixerNorm: GPUBindGroup;
          bgQkvGate: GPUBindGroup;
          bgAttnPrepQ: GPUBindGroup;
          bgAttnPrepKv: GPUBindGroup;
          bgAttnStep: GPUBindGroup;
          bgAttnGate: GPUBindGroup;
          bgOProj: GPUBindGroup;
          bgResMixFfn: GPUBindGroup;
          bgFfnNorm: GPUBindGroup;
          bgFfnGateUp: GPUBindGroup;
          bgFfnSwiglu: GPUBindGroup;
          bgFfnDown: GPUBindGroup;
          bgBlockSum: GPUBindGroup;
          bgResAddBlock: GPUBindGroup;
        }
      | {
          isAttention: false;
          gdnStateBatch: GPUBuffer;
          winQBatch: GPUBuffer;
          winKBatch: GPUBuffer;
          winVBatch: GPUBuffer;
          bgResMixMixer: GPUBindGroup;
          bgMixerNorm: GPUBindGroup;
          bgGdnIn: GPUBindGroup;
          bgF1: GPUBindGroup;
          bgG1: GPUBindGroup;
          bgConvQ: GPUBindGroup;
          bgConvK: GPUBindGroup;
          bgConvV: GPUBindGroup;
          bgLogDecay: GPUBindGroup;
          bgRecurrence: GPUBindGroup;
          bgONormGate: GPUBindGroup;
          bgOProj: GPUBindGroup;
          bgResMixFfn: GPUBindGroup;
          bgFfnNorm: GPUBindGroup;
          bgFfnGateUp: GPUBindGroup;
          bgFfnSwiglu: GPUBindGroup;
          bgFfnDown: GPUBindGroup;
          bgBlockSum: GPUBindGroup;
          bgResAddBlock: GPUBindGroup;
        }
    >;
    embedHost: Float32Array;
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
  private pSwigluPacked!: GPUComputePipeline;
  private pAddTwo!: GPUComputePipeline;
  private pMulSigmoidGate!: GPUComputePipeline;
  private pSuppressLogits!: GPUComputePipeline;
  private pArgmax1!: GPUComputePipeline;
  private pArgmax2!: GPUComputePipeline;
  private pResAdd!: GPUComputePipeline;
  private pResMix!: GPUComputePipeline;
  private pAttnPrepQ!: GPUComputePipeline;
  private pAttnPrepKv!: GPUComputePipeline;
  private pAttnStep!: GPUComputePipeline;
  private pShortConv!: GPUComputePipeline;
  private pGdnLogDecay!: GPUComputePipeline;
  private pGdnRecurrence!: GPUComputePipeline;
  private pGdnONormGate!: GPUComputePipeline;

  // Batched Swarm Pipelines
  private pMatmulBatch!: GPUComputePipeline;
  private pRmsnormBatch!: GPUComputePipeline;
  private pSwigluPackedBatch!: GPUComputePipeline;
  private pAddTwoBatch!: GPUComputePipeline;
  private pMulSigmoidGatePackedBatch!: GPUComputePipeline;
  private pResAddBatch!: GPUComputePipeline;
  private pResMixBatch!: GPUComputePipeline;
  private pAttnPrepQBatch!: GPUComputePipeline;
  private pAttnPrepKvBatch!: GPUComputePipeline;
  private pAttnStepBatch!: GPUComputePipeline;
  private pShortConvBatch!: GPUComputePipeline;
  private pGdnLogDecayBatch!: GPUComputePipeline;
  private pGdnRecurrenceBatch!: GPUComputePipeline;
  private pGdnONormGateBatch!: GPUComputePipeline;
  private pSuppressBatch!: GPUComputePipeline;
  private pArgmaxBatch!: GPUComputePipeline;

  private validatedFirstDispatch = false;
  private aborted = false;
  private unloading = false;
  private kvCacheCapacity = 0;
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
    private readonly manifest: ModelManifest = KLM_1_6_MANIFEST
  ) {
    this.deviceLostCallback = onDeviceLost;
    if (manifest.architecture.modelType !== 'klm') {
      throw new Error(`Invalid architecture for KlmWebGpuEngine: ${manifest.architecture.modelType}`);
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

  private createConcatBufferFromF32(arrays: Float32Array[], usage: GPUBufferUsageFlags): GPUBuffer {
    if (!this.device) throw new Error('No GPUDevice');
    let totalFloats = 0;
    for (const a of arrays) totalFloats += a.length;
    const alignedSize = Math.max(4, (totalFloats * 4 + 3) & ~3);
    const buf = this.device.createBuffer({
      size: alignedSize,
      usage: usage | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    const dst = new Float32Array(buf.getMappedRange());
    let off = 0;
    for (const a of arrays) {
      dst.set(a, off);
      off += a.length;
    }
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
    const dev = this.device;

    const compileMod = async (code: string, label: string) => {
      const mod = dev.createShaderModule({ code });
      const info = await mod.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length > 0) {
        throw new Error(`WGSL ${label} error: ${errs.map((e) => e.message).join('; ')}`);
      }
      return mod;
    };

    const mCommon = await compileMod(WGSL_COMMON, 'common');
    const mMatvec = await compileMod(WGSL_MATVEC, 'matvec');
    const mArgmax2 = await compileMod(WGSL_ARGMAX2, 'argmax2');
    const mSuppress = await compileMod(WGSL_SUPPRESS, 'suppress');
    const mRes = await compileMod(WGSL_ATTN_RES, 'attn_res');
    const mAttn = await compileMod(WGSL_KLM_ATTN, 'klm_attn');
    const mShortConv = await compileMod(WGSL_SHORT_CONV, 'short_conv');
    const mGdnDecay = await compileMod(WGSL_GDN_DECAY, 'gdn_decay');
    const mGdnRec = await compileMod(WGSL_GDN_RECURRENCE, 'gdn_recurrence');
    const mGdnONorm = await compileMod(WGSL_GDN_ONORM, 'gdn_onorm');

    const mMatmulBatch = await compileMod(WGSL_MATMUL_BATCH, 'matmul_batch');
    const mElemBatch = await compileMod(WGSL_KLM_ELEM_BATCH, 'klm_elem_batch');
    const mResBatch = await compileMod(WGSL_KLM_ATTN_RES_BATCH, 'klm_res_batch');
    const mAttnPrepQBatch = await compileMod(WGSL_KLM_ATTN_PREP_Q_BATCH, 'klm_attn_prep_q_batch');
    const mAttnPrepKvBatch = await compileMod(WGSL_KLM_ATTN_PREP_KV_BATCH, 'klm_attn_prep_kv_batch');
    const mAttnStepBatch = await compileMod(WGSL_KLM_ATTN_STEP_BATCH, 'klm_attn_step_batch');
    const mShortConvBatch = await compileMod(WGSL_KLM_SHORT_CONV_BATCH, 'klm_short_conv_batch');
    const mGdnDecayBatch = await compileMod(WGSL_KLM_GDN_DECAY_BATCH, 'klm_gdn_decay_batch');
    const mGdnRecBatch = await compileMod(WGSL_KLM_GDN_RECURRENCE_BATCH, 'klm_gdn_rec_batch');
    const mGdnONormBatch = await compileMod(WGSL_KLM_GDN_ONORM_BATCH, 'klm_gdn_onorm_batch');
    const mArgmaxBatch = await compileMod(WGSL_ARGMAX_BATCH, 'argmax_batch');

    this.pRmsnorm = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mCommon, entryPoint: 'rmsnorm_weighted' },
    });
    this.pMatvec = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mMatvec, entryPoint: 'matvec' },
    });
    this.pSwigluPacked = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mCommon, entryPoint: 'swiglu_packed' },
    });
    this.pAddTwo = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mCommon, entryPoint: 'add_two' },
    });
    this.pMulSigmoidGate = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mCommon, entryPoint: 'mul_sigmoid_gate' },
    });
    this.pSuppressLogits = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mSuppress, entryPoint: 'suppress_logits' },
    });
    this.pArgmax1 = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mCommon, entryPoint: 'argmax_stage1' },
    });
    this.pArgmax2 = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mArgmax2, entryPoint: 'argmax_stage2' },
    });
    this.pResAdd = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mRes, entryPoint: 'attn_res_add' },
    });
    this.pResMix = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mRes, entryPoint: 'attn_res_mix' },
    });
    this.pAttnPrepQ = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mAttn, entryPoint: 'klm_attn_prep_q' },
    });
    this.pAttnPrepKv = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mAttn, entryPoint: 'klm_attn_prep_kv' },
    });
    this.pAttnStep = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mAttn, entryPoint: 'klm_attention_step' },
    });
    this.pShortConv = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mShortConv, entryPoint: 'short_conv_silu' },
    });
    this.pGdnLogDecay = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mGdnDecay, entryPoint: 'gdn_log_decay' },
    });
    this.pGdnRecurrence = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mGdnRec, entryPoint: 'gdn_recurrence' },
    });
    this.pGdnONormGate = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mGdnONorm, entryPoint: 'gdn_o_norm_gate' },
    });

    this.pMatmulBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mMatmulBatch, entryPoint: 'matmul_batch' },
    });
    this.pRmsnormBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mElemBatch, entryPoint: 'rmsnorm_weighted_batch' },
    });
    this.pSwigluPackedBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mElemBatch, entryPoint: 'swiglu_packed_batch' },
    });
    this.pAddTwoBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mElemBatch, entryPoint: 'add_two_batch' },
    });
    this.pMulSigmoidGatePackedBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mElemBatch, entryPoint: 'mul_sigmoid_gate_packed_batch' },
    });
    this.pResAddBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mResBatch, entryPoint: 'attn_res_add_batch' },
    });
    this.pResMixBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mResBatch, entryPoint: 'attn_res_mix_batch' },
    });
    this.pAttnPrepQBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mAttnPrepQBatch, entryPoint: 'klm_attn_prep_q_batch' },
    });
    this.pAttnPrepKvBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mAttnPrepKvBatch, entryPoint: 'klm_attn_prep_kv_batch' },
    });
    this.pAttnStepBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mAttnStepBatch, entryPoint: 'klm_attention_step_batch' },
    });
    this.pShortConvBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mShortConvBatch, entryPoint: 'short_conv_silu_batch' },
    });
    this.pGdnLogDecayBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mGdnDecayBatch, entryPoint: 'gdn_log_decay_batch' },
    });
    this.pGdnRecurrenceBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mGdnRecBatch, entryPoint: 'gdn_recurrence_batch' },
    });
    this.pGdnONormGateBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mGdnONormBatch, entryPoint: 'gdn_o_norm_gate_batch' },
    });
    this.pSuppressBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mArgmaxBatch, entryPoint: 'suppress_logits_batch' },
    });
    this.pArgmaxBatch = await dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mArgmaxBatch, entryPoint: 'argmax_batch' },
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

      const minStorage = 8_519_680;
      if (
        adapter.limits.maxStorageBufferBindingSize < minStorage ||
        adapter.limits.maxBufferSize < minStorage ||
        adapter.limits.maxComputeInvocationsPerWorkgroup < 256 ||
        adapter.limits.maxComputeWorkgroupStorageSize < 16384
      ) {
        throw new Error(
          `WebGPU adapter limits too low (maxStorage=${adapter.limits.maxStorageBufferBindingSize}, maxBuffer=${adapter.limits.maxBufferSize}).`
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

      const maxStorage = Math.min(adapter.limits.maxStorageBufferBindingSize, 128 * 1024 * 1024);
      const maxBuf = Math.min(adapter.limits.maxBufferSize, 256 * 1024 * 1024);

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
      const embed = await sf.readFloat32('model.embed.weight');
      this.embedTokensCpu = embed;
      this.lmHeadGpu = this.createBufferFromF32(embed, GPUBufferUsage.STORAGE);
      this.finalNormGpu = this.createBufferFromF32(
        await sf.readFloat32('model.norm.weight'),
        GPUBufferUsage.STORAGE
      );
      const rawResQuery = await sf.readFloat32('model.attn_res_query');
      const rawResNorm = await sf.readFloat32('model.attn_res_norm');
      const queries = new Float32Array(rawResQuery.length);
      for (let i = 0; i < rawResQuery.length; i++) {
        queries[i] = rawResQuery[i] * rawResNorm[i];
      }
      this.attnResQueriesGpu = this.createBufferFromF32(queries, GPUBufferUsage.STORAGE);
      report('embeddings');

      if (signal?.aborted) throw new Error('Model loading aborted');
      this.memoryData = {
        bigramKeys: await sf.readInt32('model.memory.bigram_keys'),
        bigram: await sf.readFloat32('model.memory.bigram.weight'),
        bigramProj: await sf.readFloat32('model.memory.bigram_proj.weight'),
        trigramKeys: await sf.readInt64AsBigInt('model.memory.trigram_keys'),
        trigram: await sf.readFloat32('model.memory.trigram.weight'),
        trigramProj: await sf.readFloat32('model.memory.trigram_proj.weight'),
      };
      report('ngram');

      const H = cfg.hiddenSize;
      const hd = cfg.headDim;
      const qd = cfg.numAttentionHeads * hd;
      const kd = cfg.numKeyValueHeads * hd;
      const inner = cfg.gdnHeads * cfg.gdnHeadDim;
      const inter = cfg.intermediateSize;
      const maxSources = cfg.numHiddenLayers + 2;
      this.kvCacheCapacity = Math.min(cfg.maxPositionEmbeddings, 4096);
      const kvCacheBytes = this.kvCacheCapacity * kd * 4;
      const gdnStateBytes = cfg.gdnHeads * cfg.gdnHeadDim * cfg.gdnHeadDim * 4;
      const gdnWinBytes = (cfg.gdnConvKernel - 1) * inner * 4;

      const S = GPUBufferUsage.STORAGE;
      const CD = GPUBufferUsage.COPY_DST;
      const CS = GPUBufferUsage.COPY_SRC;

      this.embedInBuf = this.createEmptyBuffer(H * 4, S | CD);
      this.ngramInBuf = this.createEmptyBuffer(H * 4, S | CD);
      this.srcValuesBuf = this.createEmptyBuffer(maxSources * H * 4, S);
      this.srcNormedBuf = this.createEmptyBuffer(maxSources * H * 4, S);
      this.mixedBuf = this.createEmptyBuffer(H * 4, S);
      this.normBuf = this.createEmptyBuffer(H * 4, S);
      this.mixerOutBuf = this.createEmptyBuffer(H * 4, S);
      this.blockSumBuf = this.createEmptyBuffer(H * 4, S);

      this.attnProjOutBuf = this.createEmptyBuffer((qd + 2 * kd + H) * 4, S);
      this.vFirstBuf = this.createEmptyBuffer(kd * 4, S);
      this.qVecBuf = this.createEmptyBuffer(qd * 4, S);
      this.attnOutBuf = this.createEmptyBuffer(qd * 4, S);

      this.gdnInOutBuf = this.createEmptyBuffer((5 * inner + 2 * cfg.gdnHeadDim) * 4, S);
      this.gdnQConvBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnKConvBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnVConvBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnFBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnGBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnGateBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnOBuf = this.createEmptyBuffer(inner * 4, S);

      this.ffnGateUpBuf = this.createEmptyBuffer(2 * inter * 4, S);
      this.ffnActBuf = this.createEmptyBuffer(inter * 4, S);
      this.ffnDownBuf = this.createEmptyBuffer(H * 4, S);

      this.logitsBuf = this.createEmptyBuffer(cfg.vocabSize * 4, S | CS);
      this.argmaxCandBuf = this.createEmptyBuffer(256 * 4, S);
      this.argmaxOutBuf = this.createEmptyBuffer(4, S | CS);
      this.argmaxReadBuf = this.createEmptyBuffer(4, GPUBufferUsage.MAP_READ | CD);
      this.logitsReadBuf = this.createEmptyBuffer(cfg.vocabSize * 4, GPUBufferUsage.MAP_READ | CD);
      this.suppressUniformBuf = this.createEmptyBuffer(16, GPUBufferUsage.UNIFORM | CD);

      this.gdnStepUniformBuf = this.createEmptyBuffer(32, GPUBufferUsage.UNIFORM | CD);
      this.attnStepFirstUniformBuf = this.createEmptyBuffer(64, GPUBufferUsage.UNIFORM | CD);
      this.attnStepOtherUniformBuf = this.createEmptyBuffer(64, GPUBufferUsage.UNIFORM | CD);

      const dev = this.device!;
      const makeUniform = (
        d0: number,
        d1: number,
        d2: number,
        d3: number,
        f0 = 0,
        f1 = 0,
        f2 = 0,
        f3 = 0
      ): GPUBuffer => {
        const ab = new ArrayBuffer(32);
        const u32 = new Uint32Array(ab);
        const f32 = new Float32Array(ab);
        u32[0] = d0;
        u32[1] = d1;
        u32[2] = d2;
        u32[3] = d3;
        f32[4] = f0;
        f32[5] = f1;
        f32[6] = f2;
        f32[7] = f3;
        const buf = dev.createBuffer({
          size: 32,
          usage: GPUBufferUsage.UNIFORM,
          mappedAtCreation: true,
        });
        new Uint8Array(buf.getMappedRange()).set(new Uint8Array(ab));
        buf.unmap();
        this.paramUniforms.push(buf);
        return buf;
      };

      const toRes = (r: GPUBuffer | GPUBufferBinding): GPUBufferBinding =>
        'buffer' in r ? r : { buffer: r };

      const makeMatvec = (
        rows: number,
        cols: number,
        mat: GPUBuffer | GPUBufferBinding,
        vec: GPUBuffer | GPUBufferBinding,
        dst: GPUBuffer | GPUBufferBinding
      ) =>
        dev.createBindGroup({
          layout: this.pMatvec.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: makeUniform(rows, cols, 0, 0) } },
            { binding: 1, resource: toRes(mat) },
            { binding: 2, resource: toRes(vec) },
            { binding: 3, resource: toRes(dst) },
          ],
        });

      const uRmsHidden = makeUniform(H, 0, 0, 0, cfg.rmsNormEps);
      const uAddHidden = makeUniform(H, 0, 0, 0);
      const uGateAttn = makeUniform(H, 0, 0, 0);
      const uSwiglu = makeUniform(inter, 0, 0, 0);
      const uArgmax1 = makeUniform(cfg.vocabSize, 0, 0, 0);

      const makeResAddBg = (slot: number, vec: GPUBuffer) =>
        dev.createBindGroup({
          layout: this.pResAdd.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: makeUniform(H, slot, 0, 0, cfg.rmsNormEps) } },
            { binding: 1, resource: { buffer: vec } },
            { binding: 3, resource: { buffer: this.srcValuesBuf! } },
            { binding: 4, resource: { buffer: this.srcNormedBuf! } },
          ],
        });

      const makeResMixBg = (nSrc: number, queryIdx: number, partial: GPUBuffer | null) =>
        dev.createBindGroup({
          layout: this.pResMix.getBindGroupLayout(0),
          entries: [
            {
              binding: 0,
              resource: {
                buffer: makeUniform(H, nSrc, queryIdx, partial ? 1 : 0, cfg.rmsNormEps),
              },
            },
            { binding: 1, resource: { buffer: partial ?? this.embedInBuf! } },
            { binding: 2, resource: { buffer: this.attnResQueriesGpu! } },
            { binding: 3, resource: { buffer: this.srcValuesBuf! } },
            { binding: 4, resource: { buffer: this.srcNormedBuf! } },
            { binding: 5, resource: { buffer: this.mixedBuf! } },
          ],
        });

      this.bgResAddEmbed = makeResAddBg(0, this.embedInBuf);
      this.bgResAddNgram = makeResAddBg(1, this.ngramInBuf);
      this.bgResMixFinal = makeResMixBg(cfg.numHiddenLayers + 2, 2 * cfg.numHiddenLayers, null);

      this.bgFinalRms = dev.createBindGroup({
        layout: this.pRmsnorm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uRmsHidden } },
          { binding: 1, resource: { buffer: this.mixedBuf } },
          { binding: 2, resource: { buffer: this.finalNormGpu } },
          { binding: 3, resource: { buffer: this.normBuf } },
        ],
      });
      this.bgLmHead = makeMatvec(cfg.vocabSize, H, this.lmHeadGpu, this.normBuf, this.logitsBuf);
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

      this.blocks = [];
      let seenFirstAttn = false;

      const attnQSlice: GPUBufferBinding = { buffer: this.attnProjOutBuf, offset: 0, size: qd * 4 };
      const attnKSlice: GPUBufferBinding = { buffer: this.attnProjOutBuf, offset: qd * 4, size: kd * 4 };
      const attnVSlice: GPUBufferBinding = {
        buffer: this.attnProjOutBuf,
        offset: (qd + kd) * 4,
        size: kd * 4,
      };
      const attnGateSlice: GPUBufferBinding = {
        buffer: this.attnProjOutBuf,
        offset: (qd + 2 * kd) * 4,
        size: H * 4,
      };

      const gdnQSlice: GPUBufferBinding = { buffer: this.gdnInOutBuf, offset: 0, size: inner * 4 };
      const gdnKSlice: GPUBufferBinding = {
        buffer: this.gdnInOutBuf,
        offset: inner * 4,
        size: inner * 4,
      };
      const gdnVSlice: GPUBufferBinding = {
        buffer: this.gdnInOutBuf,
        offset: 2 * inner * 4,
        size: inner * 4,
      };
      const gdnBSlice: GPUBufferBinding = {
        buffer: this.gdnInOutBuf,
        offset: 3 * inner * 4,
        size: inner * 4,
      };
      const gdnWSlice: GPUBufferBinding = {
        buffer: this.gdnInOutBuf,
        offset: 4 * inner * 4,
        size: inner * 4,
      };
      const gdnF0Slice: GPUBufferBinding = {
        buffer: this.gdnInOutBuf,
        offset: 5 * inner * 4,
        size: cfg.gdnHeadDim * 4,
      };
      const gdnG0Slice: GPUBufferBinding = {
        buffer: this.gdnInOutBuf,
        offset: (5 * inner + cfg.gdnHeadDim) * 4,
        size: cfg.gdnHeadDim * 4,
      };

      for (let i = 0; i < cfg.numHiddenLayers; i++) {
        if (signal?.aborted) throw new Error('Model loading aborted');
        const p = `model.blocks.${i}`;
        const isAttn = i % cfg.attentionEvery === cfg.attentionEvery - 1;
        const nSrcAtLayer = 2 + i;

        const mixerNorm = this.createBufferFromF32(
          await sf.readFloat32(`${p}.mixer_norm.weight`),
          S
        );
        const ffnNorm = this.createBufferFromF32(await sf.readFloat32(`${p}.ffn_norm.weight`), S);
        const ffnGateUp = this.createConcatBufferFromF32(
          [
            await sf.readFloat32(`${p}.ffn.gate.weight`),
            await sf.readFloat32(`${p}.ffn.up.weight`),
          ],
          S
        );
        const ffnDown = this.createBufferFromF32(await sf.readFloat32(`${p}.ffn.down.weight`), S);

        const bgResMixMixer = makeResMixBg(nSrcAtLayer, 2 * i, null);
        const bgMixerNorm = dev.createBindGroup({
          layout: this.pRmsnorm.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uRmsHidden } },
            { binding: 1, resource: { buffer: this.mixedBuf } },
            { binding: 2, resource: { buffer: mixerNorm } },
            { binding: 3, resource: { buffer: this.normBuf } },
          ],
        });
        const bgResMixFfn = makeResMixBg(nSrcAtLayer, 2 * i + 1, this.mixerOutBuf);
        const bgFfnNorm = dev.createBindGroup({
          layout: this.pRmsnorm.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uRmsHidden } },
            { binding: 1, resource: { buffer: this.mixedBuf } },
            { binding: 2, resource: { buffer: ffnNorm } },
            { binding: 3, resource: { buffer: this.normBuf } },
          ],
        });
        const bgFfnGateUp = makeMatvec(2 * inter, H, ffnGateUp, this.normBuf, this.ffnGateUpBuf);
        const bgFfnSwiglu = dev.createBindGroup({
          layout: this.pSwigluPacked.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uSwiglu } },
            { binding: 1, resource: { buffer: this.ffnGateUpBuf } },
            { binding: 3, resource: { buffer: this.ffnActBuf } },
          ],
        });
        const bgFfnDown = makeMatvec(H, inter, ffnDown, this.ffnActBuf, this.ffnDownBuf);
        const bgBlockSum = dev.createBindGroup({
          layout: this.pAddTwo.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uAddHidden } },
            { binding: 1, resource: { buffer: this.mixerOutBuf } },
            { binding: 2, resource: { buffer: this.ffnDownBuf } },
            { binding: 3, resource: { buffer: this.blockSumBuf } },
          ],
        });
        const bgResAddBlock = makeResAddBg(nSrcAtLayer, this.blockSumBuf);

        if (isAttn) {
          const isFirstAttn = !seenFirstAttn;
          seenFirstAttn = true;
          const qkvGateProj = this.createConcatBufferFromF32(
            [
              await sf.readFloat32(`${p}.mixer.q_proj.weight`),
              await sf.readFloat32(`${p}.mixer.k_proj.weight`),
              await sf.readFloat32(`${p}.mixer.v_proj.weight`),
              await sf.readFloat32(`${p}.mixer.gate_proj.weight`),
            ],
            S
          );
          const oProj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.o_proj.weight`),
            S
          );
          const qNorm = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.q_norm.weight`),
            S
          );
          const kNorm = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.k_norm.weight`),
            S
          );
          const valueMix = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.value_mix`),
            S
          );
          const kCache = this.createEmptyBuffer(kvCacheBytes, S | CS | CD);
          const vCache = this.createEmptyBuffer(kvCacheBytes, S | CS | CD);
          const uAttnStep = isFirstAttn
            ? this.attnStepFirstUniformBuf!
            : this.attnStepOtherUniformBuf!;

          this.blocks.push({
            isAttention: true,
            mixerNorm,
            ffnNorm,
            qkvGateProj,
            oProj,
            qNorm,
            kNorm,
            valueMix,
            ffnGateUp,
            ffnDown,
            kCache,
            vCache,
            isFirstAttn,
            bgResMixMixer,
            bgMixerNorm,
            bgQkvGate: makeMatvec(
              qd + 2 * kd + H,
              H,
              qkvGateProj,
              this.normBuf,
              this.attnProjOutBuf
            ),
            bgAttnPrepQ: dev.createBindGroup({
              layout: this.pAttnPrepQ.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uAttnStep } },
                { binding: 1, resource: attnQSlice },
                { binding: 4, resource: { buffer: qNorm } },
                { binding: 8, resource: { buffer: this.qVecBuf } },
              ],
            }),
            bgAttnPrepKv: dev.createBindGroup({
              layout: this.pAttnPrepKv.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uAttnStep } },
                { binding: 2, resource: attnKSlice },
                { binding: 3, resource: attnVSlice },
                { binding: 5, resource: { buffer: kNorm } },
                { binding: 6, resource: { buffer: valueMix } },
                { binding: 7, resource: { buffer: this.vFirstBuf } },
                { binding: 9, resource: { buffer: kCache } },
                { binding: 10, resource: { buffer: vCache } },
              ],
            }),
            bgAttnStep: dev.createBindGroup({
              layout: this.pAttnStep.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uAttnStep } },
                { binding: 8, resource: { buffer: this.qVecBuf } },
                { binding: 9, resource: { buffer: kCache } },
                { binding: 10, resource: { buffer: vCache } },
                { binding: 11, resource: { buffer: this.attnOutBuf } },
              ],
            }),
            bgAttnGate: dev.createBindGroup({
              layout: this.pMulSigmoidGate.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uGateAttn } },
                { binding: 1, resource: attnGateSlice },
                { binding: 2, resource: attnGateSlice },
                { binding: 3, resource: { buffer: this.attnOutBuf } },
              ],
            }),
            bgOProj: makeMatvec(H, H, oProj, this.attnOutBuf, this.mixerOutBuf),
            bgResMixFfn,
            bgFfnNorm,
            bgFfnGateUp,
            bgFfnSwiglu,
            bgFfnDown,
            bgBlockSum,
            bgResAddBlock,
          });
        } else {
          const gdnInProj = this.createConcatBufferFromF32(
            [
              await sf.readFloat32(`${p}.mixer.q_proj.weight`),
              await sf.readFloat32(`${p}.mixer.k_proj.weight`),
              await sf.readFloat32(`${p}.mixer.v_proj.weight`),
              await sf.readFloat32(`${p}.mixer.b_proj.weight`),
              await sf.readFloat32(`${p}.mixer.w_proj.weight`),
              await sf.readFloat32(`${p}.mixer.f_proj.0.weight`),
              await sf.readFloat32(`${p}.mixer.g_proj.0.weight`),
            ],
            S
          );
          const f1Proj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.f_proj.1.weight`),
            S
          );
          const g1Proj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.g_proj.1.weight`),
            S
          );
          const g1Bias = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.g_proj.1.bias`),
            S
          );
          const qConvW = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.q_conv1d.weight`),
            S
          );
          const kConvW = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.k_conv1d.weight`),
            S
          );
          const vConvW = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.v_conv1d.weight`),
            S
          );
          const aLog = this.createBufferFromF32(await sf.readFloat32(`${p}.mixer.A_log`), S);
          const dtBias = this.createBufferFromF32(await sf.readFloat32(`${p}.mixer.dt_bias`), S);
          const oNorm = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.o_norm.weight`),
            S
          );
          const oProj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.o_proj.weight`),
            S
          );
          const gdnState = this.createEmptyBuffer(gdnStateBytes, S | CS | CD);
          const winQ = this.createEmptyBuffer(gdnWinBytes, S | CS | CD);
          const winK = this.createEmptyBuffer(gdnWinBytes, S | CS | CD);
          const winV = this.createEmptyBuffer(gdnWinBytes, S | CS | CD);

          const makeConvBg = (
            projSlice: GPUBufferBinding,
            weightBuf: GPUBuffer,
            winBuf: GPUBuffer,
            outBuf: GPUBuffer
          ) =>
            dev.createBindGroup({
              layout: this.pShortConv.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.gdnStepUniformBuf! } },
                { binding: 1, resource: projSlice },
                { binding: 2, resource: { buffer: weightBuf } },
                { binding: 3, resource: { buffer: winBuf } },
                { binding: 4, resource: { buffer: outBuf } },
              ],
            });

          this.blocks.push({
            isAttention: false,
            mixerNorm,
            ffnNorm,
            gdnInProj,
            f1Proj,
            g1Proj,
            g1Bias,
            qConvW,
            kConvW,
            vConvW,
            aLog,
            dtBias,
            oNorm,
            oProj,
            ffnGateUp,
            ffnDown,
            gdnState,
            winQ,
            winK,
            winV,
            bgResMixMixer,
            bgMixerNorm,
            bgGdnIn: makeMatvec(
              5 * inner + 2 * cfg.gdnHeadDim,
              H,
              gdnInProj,
              this.normBuf,
              this.gdnInOutBuf
            ),
            bgF1: makeMatvec(inner, cfg.gdnHeadDim, f1Proj, gdnF0Slice, this.gdnFBuf),
            bgG1: makeMatvec(inner, cfg.gdnHeadDim, g1Proj, gdnG0Slice, this.gdnGateBuf),
            bgConvQ: makeConvBg(gdnQSlice, qConvW, winQ, this.gdnQConvBuf),
            bgConvK: makeConvBg(gdnKSlice, kConvW, winK, this.gdnKConvBuf),
            bgConvV: makeConvBg(gdnVSlice, vConvW, winV, this.gdnVConvBuf),
            bgLogDecay: dev.createBindGroup({
              layout: this.pGdnLogDecay.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.gdnStepUniformBuf } },
                { binding: 1, resource: { buffer: this.gdnFBuf } },
                { binding: 2, resource: { buffer: dtBias } },
                { binding: 3, resource: { buffer: aLog } },
                { binding: 4, resource: { buffer: this.gdnGBuf } },
              ],
            }),
            bgRecurrence: dev.createBindGroup({
              layout: this.pGdnRecurrence.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.gdnStepUniformBuf } },
                { binding: 1, resource: { buffer: this.gdnQConvBuf } },
                { binding: 2, resource: { buffer: this.gdnKConvBuf } },
                { binding: 3, resource: { buffer: this.gdnVConvBuf } },
                { binding: 4, resource: { buffer: this.gdnGBuf } },
                { binding: 5, resource: gdnBSlice },
                { binding: 6, resource: gdnWSlice },
                { binding: 7, resource: { buffer: gdnState } },
                { binding: 8, resource: { buffer: this.gdnOBuf } },
              ],
            }),
            bgONormGate: dev.createBindGroup({
              layout: this.pGdnONormGate.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.gdnStepUniformBuf } },
                { binding: 1, resource: { buffer: oNorm } },
                { binding: 2, resource: { buffer: this.gdnGateBuf } },
                { binding: 3, resource: { buffer: g1Bias } },
                { binding: 8, resource: { buffer: this.gdnOBuf } },
              ],
            }),
            bgOProj: makeMatvec(H, inner, oProj, this.gdnOBuf, this.mixerOutBuf),
            bgResMixFfn,
            bgFfnNorm,
            bgFfnGateUp,
            bgFfnSwiglu,
            bgFfnDown,
            bgBlockSum,
            bgResAddBlock,
          });
        }
        report(`block ${i + 1}/${cfg.numHiddenLayers}`);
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
        memoryBytesEstimate: this.manifest.totalDownloadBytes + cfg.numHiddenLayers * 1024 * 1024,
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

  private computeNgramVector(tok: number, prev1Raw: number, prev2Raw: number): Float32Array {
    const m = this.memoryData!;
    const cfg = this.cfg;
    const eos = cfg.eosTokenId;
    const V = cfg.vocabSize;
    const reset1 = prev1Raw === eos;
    const p1 = reset1 ? 0 : prev1Raw;
    const p2 = reset1 || prev2Raw === eos ? 0 : prev2Raw;

    const biRow = binarySearchInt32Row(m.bigramKeys, p1 * V + tok);
    const triRow = binarySearchInt64Row(
      m.trigramKeys,
      (BigInt(p2) * BigInt(V) + BigInt(p1)) * BigInt(V) + BigInt(tok)
    );
    const dim = cfg.ngramDim;
    const biOff = biRow * dim;
    const triOff = triRow * dim;
    if (this.ngramHostScratch.length !== cfg.hiddenSize) {
      this.ngramHostScratch = new Float32Array(cfg.hiddenSize);
    }
    const out = this.ngramHostScratch;
    for (let d = 0; d < cfg.hiddenSize; d++) {
      let sum = 0;
      const pOff = d * dim;
      for (let k = 0; k < dim; k++) {
        sum += m.bigramProj[pOff + k] * m.bigram[biOff + k] + m.trigramProj[pOff + k] * m.trigram[triOff + k];
      }
      out[d] = sum;
    }
    return out;
  }

  private async ensureKvCacheCapacity(neededLen: number): Promise<void> {
    if (!this.device || neededLen <= this.kvCacheCapacity) return;
    const dev = this.device;
    const qd = this.cfg.numAttentionHeads * this.cfg.headDim;
    const kd = this.cfg.numKeyValueHeads * this.cfg.headDim;
    const clampedTarget = Math.min(this.cfg.maxPositionEmbeddings, neededLen);
    if (clampedTarget <= this.kvCacheCapacity) return;

    // Above 4096 tokens, grow tightly to clampedTarget instead of 2x doubling (avoids jumping 16K -> 32K eagerly).
    const newCap =
      clampedTarget <= 4096
        ? Math.min(
            this.cfg.maxPositionEmbeddings,
            Math.max(clampedTarget, Math.max(4096, this.kvCacheCapacity * 2))
          )
        : clampedTarget;
    const oldBytes = this.kvCacheCapacity * kd * 4;
    const newBytes = newCap * kd * 4;
    const maxBind = dev.limits?.maxStorageBufferBindingSize ?? Number.MAX_SAFE_INTEGER;
    const maxBuf = dev.limits?.maxBufferSize ?? Number.MAX_SAFE_INTEGER;
    if (newBytes > maxBind || newBytes > maxBuf) {
      throw new Error(
        `Context length ${newCap} requires ${(newBytes / (1024 * 1024)).toFixed(1)} MiB per attention KV buffer, exceeding this WebGPU adapter's limit (${(Math.min(maxBind, maxBuf) / (1024 * 1024)).toFixed(0)} MiB). Reduce Max Tokens or shorten the prompt.`
      );
    }

    const S = GPUBufferUsage.STORAGE;
    const CD = GPUBufferUsage.COPY_DST;
    const CS = GPUBufferUsage.COPY_SRC;

    const oldBuffers: GPUBuffer[] = [];
    const staged: Array<{
      blk: Extract<KlmGpuBlock, { isAttention: true }>;
      newK: GPUBuffer;
      newV: GPUBuffer;
    }> = [];

    dev.pushErrorScope('out-of-memory');
    try {
      const enc = dev.createCommandEncoder();
      for (const blk of this.blocks) {
        if (!blk.isAttention) continue;
        const newK = this.createEmptyBuffer(newBytes, S | CS | CD);
        const newV = this.createEmptyBuffer(newBytes, S | CS | CD);
        staged.push({ blk, newK, newV });
        if (oldBytes > 0) {
          enc.copyBufferToBuffer(blk.kCache, 0, newK, 0, oldBytes);
          enc.copyBufferToBuffer(blk.vCache, 0, newV, 0, oldBytes);
        }
      }

      dev.queue.submit([enc.finish()]);
      const oomErr = await dev.popErrorScope();
      if (oomErr) {
        for (const item of staged) {
          item.newK.destroy();
          item.newV.destroy();
        }
        const totalMiB = Math.round((staged.length * 2 * newBytes) / (1024 * 1024));
        throw new Error(
          `Insufficient GPU memory to allocate ${newCap}-token KLM KV cache (~${totalMiB} MiB VRAM). Reduce Max Tokens or shorten the prompt. (${oomErr.message})`
        );
      }

      const attnQSlice: GPUBufferBinding = { buffer: this.attnProjOutBuf!, offset: 0, size: qd * 4 };
      const attnKSlice: GPUBufferBinding = {
        buffer: this.attnProjOutBuf!,
        offset: qd * 4,
        size: kd * 4,
      };
      const attnVSlice: GPUBufferBinding = {
        buffer: this.attnProjOutBuf!,
        offset: (qd + kd) * 4,
        size: kd * 4,
      };

      for (const { blk, newK, newV } of staged) {
        oldBuffers.push(blk.kCache, blk.vCache);
        blk.kCache = newK;
        blk.vCache = newV;
        const uAttnStep = blk.isFirstAttn
          ? this.attnStepFirstUniformBuf!
          : this.attnStepOtherUniformBuf!;
        blk.bgAttnPrepQ = dev.createBindGroup({
          layout: this.pAttnPrepQ.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uAttnStep } },
            { binding: 1, resource: attnQSlice },
            { binding: 4, resource: { buffer: blk.qNorm } },
            { binding: 8, resource: { buffer: this.qVecBuf! } },
          ],
        });
        blk.bgAttnPrepKv = dev.createBindGroup({
          layout: this.pAttnPrepKv.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uAttnStep } },
            { binding: 2, resource: attnKSlice },
            { binding: 3, resource: attnVSlice },
            { binding: 5, resource: { buffer: blk.kNorm } },
            { binding: 6, resource: { buffer: blk.valueMix } },
            { binding: 7, resource: { buffer: this.vFirstBuf! } },
            { binding: 9, resource: { buffer: newK } },
            { binding: 10, resource: { buffer: newV } },
          ],
        });
        blk.bgAttnStep = dev.createBindGroup({
          layout: this.pAttnStep.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uAttnStep } },
            { binding: 8, resource: { buffer: this.qVecBuf! } },
            { binding: 9, resource: { buffer: newK } },
            { binding: 10, resource: { buffer: newV } },
            { binding: 11, resource: { buffer: this.attnOutBuf! } },
          ],
        });
      }

      await dev.queue.onSubmittedWorkDone();
      for (const b of oldBuffers) b.destroy();
      this.kvCacheCapacity = newCap;
    } catch (err) {
      await dev.popErrorScope().catch(() => null);
      throw err;
    }
  }

  private writeStepUniforms(t: number, docStart: number): void {
    const dev = this.device!;
    const cfg = this.cfg;
    const inDocPos = t - docStart;
    const isDocStart = t === 0 || inDocPos === 0 ? 1 : 0;

    const gu32 = this.gdnStepU32;
    const gf32 = this.gdnStepF32;
    gu32[0] = inDocPos;
    gu32[1] = isDocStart;
    gu32[2] = cfg.gdnHeads * cfg.gdnHeadDim;
    gu32[3] = cfg.gdnHeads;
    gu32[4] = cfg.gdnHeadDim;
    gf32[5] = cfg.decayFloor;
    gf32[6] = cfg.gdnNormEps;
    gf32[7] = 1.0 / Math.sqrt(cfg.gdnHeadDim);
    dev.queue.writeBuffer(this.gdnStepUniformBuf!, 0, this.gdnStepAb);

    const yarnFactor = cfg.yarnFactor ?? 1.0;
    const yarnOrigMaxPos = cfg.yarnOriginalMaxPositionEmbeddings ?? 2048;
    const yarnMscale = yarnFactor > 1.0 ? 0.1 * Math.log(yarnFactor) + 1.0 : 1.0;
    const au32 = this.attnStepU32;
    const af32 = this.attnStepF32;
    au32[0] = t;
    au32[1] = docStart;
    au32[2] = inDocPos;
    au32[3] = isDocStart;
    au32[4] = cfg.numAttentionHeads;
    au32[5] = cfg.numKeyValueHeads;
    au32[6] = cfg.headDim;
    au32[7] = cfg.numAttentionHeads * cfg.headDim;
    au32[8] = cfg.numKeyValueHeads * cfg.headDim;
    af32[10] = cfg.rmsNormEps;
    af32[11] = cfg.ropeTheta;
    af32[12] = 1.0 / Math.sqrt(cfg.headDim);
    af32[13] = yarnFactor;
    af32[14] = yarnOrigMaxPos;
    af32[15] = yarnMscale;

    au32[9] = 1;
    dev.queue.writeBuffer(this.attnStepFirstUniformBuf!, 0, this.attnStepAb);
    au32[9] = 0;
    dev.queue.writeBuffer(this.attnStepOtherUniformBuf!, 0, this.attnStepAb);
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

  private syncSingleSuppress(suppressIds: readonly number[] | undefined): number {
    const dev = this.device;
    if (!dev || !this.logitsBuf || !this.suppressUniformBuf) return 0;
    const list = suppressIds ?? [];
    if (list.length === 0) {
      this.cachedSuppressCount = 0;
      return 0;
    }
    const key = list.join(',');
    if (key !== this.cachedSuppressKey || !this.bgSuppressLogits) {
      const needed = list.length;
      if (!this.suppressIdsBuf || this.suppressIdsCapacity < needed) {
        this.suppressIdsBuf?.destroy();
        this.suppressIdsCapacity = Math.max(16, needed);
        this.suppressIdsBuf = this.createEmptyBuffer(
          this.suppressIdsCapacity * 4,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        );
        this.bgSuppressLogits = dev.createBindGroup({
          layout: this.pSuppressLogits.getBindGroupLayout(0),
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

    const embSlice = this.embedTokensCpu!.subarray(tokenId * H, (tokenId + 1) * H);
    dev.queue.writeBuffer(this.embedInBuf!, 0, embSlice.buffer, embSlice.byteOffset, embSlice.byteLength);
    const ngVec = this.computeNgramVector(
      tokenId,
      t >= 1 ? ids[t - 1] : 0,
      t >= 2 ? ids[t - 2] : 0
    );
    dev.queue.writeBuffer(this.ngramInBuf!, 0, ngVec.buffer, ngVec.byteOffset, ngVec.byteLength);
    this.writeStepUniforms(t, docStart);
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
    const inner = cfg.gdnHeads * cfg.gdnHeadDim;
    const inter = cfg.intermediateSize;

    const pass = enc.beginComputePass();
    this.dispatchOp(pass, this.pResAdd, this.bgResAddEmbed!, 1);
    this.dispatchOp(pass, this.pResAdd, this.bgResAddNgram!, 1);

    const hWg = Math.ceil(H / 256);
    const innerWg = Math.ceil(inner / 256);
    const interWg = Math.ceil(inter / 256);
    const hMvWg = Math.ceil(H / 4);
    const innerMvWg = Math.ceil(inner / 4);
    const attnQkvGateMvWg = Math.ceil((qd + 2 * kd + H) / 4);
    const gdnInMvWg = Math.ceil((5 * inner + 2 * cfg.gdnHeadDim) / 4);
    const ffnGateUpMvWg = Math.ceil((2 * inter) / 4);

    for (const blk of this.blocks) {
      this.dispatchOp(pass, this.pResMix, blk.bgResMixMixer, 1);
      this.dispatchOp(pass, this.pRmsnorm, blk.bgMixerNorm, 1);

      if (blk.isAttention) {
        this.dispatchOp(pass, this.pMatvec, blk.bgQkvGate, attnQkvGateMvWg);
        this.dispatchOp(pass, this.pAttnPrepQ, blk.bgAttnPrepQ, cfg.numAttentionHeads);
        this.dispatchOp(pass, this.pAttnPrepKv, blk.bgAttnPrepKv, cfg.numKeyValueHeads);
        this.dispatchOp(pass, this.pAttnStep, blk.bgAttnStep, cfg.numAttentionHeads);
        this.dispatchOp(pass, this.pMulSigmoidGate, blk.bgAttnGate, hWg);
        this.dispatchOp(pass, this.pMatvec, blk.bgOProj, hMvWg);
      } else {
        this.dispatchOp(pass, this.pMatvec, blk.bgGdnIn, gdnInMvWg);
        this.dispatchOp(pass, this.pMatvec, blk.bgF1, innerMvWg);
        this.dispatchOp(pass, this.pMatvec, blk.bgG1, innerMvWg);

        this.dispatchOp(pass, this.pShortConv, blk.bgConvQ, innerWg);
        this.dispatchOp(pass, this.pShortConv, blk.bgConvK, innerWg);
        this.dispatchOp(pass, this.pShortConv, blk.bgConvV, innerWg);
        this.dispatchOp(pass, this.pGdnLogDecay, blk.bgLogDecay, innerWg);
        this.dispatchOp(pass, this.pGdnRecurrence, blk.bgRecurrence, cfg.gdnHeads);
        this.dispatchOp(pass, this.pGdnONormGate, blk.bgONormGate, cfg.gdnHeads);
        this.dispatchOp(pass, this.pMatvec, blk.bgOProj, hMvWg);
      }

      this.dispatchOp(pass, this.pResMix, blk.bgResMixFfn, 1);
      this.dispatchOp(pass, this.pRmsnorm, blk.bgFfnNorm, 1);
      this.dispatchOp(pass, this.pMatvec, blk.bgFfnGateUp, ffnGateUpMvWg);
      this.dispatchOp(pass, this.pSwigluPacked, blk.bgFfnSwiglu, interWg);
      this.dispatchOp(pass, this.pMatvec, blk.bgFfnDown, hMvWg);
      this.dispatchOp(pass, this.pAddTwo, blk.bgBlockSum, hWg);
      this.dispatchOp(pass, this.pResAdd, blk.bgResAddBlock, 1);
    }

    if (computeLogits) {
      this.dispatchOp(pass, this.pResMix, this.bgResMixFinal!, 1);
      this.dispatchOp(pass, this.pRmsnorm, this.bgFinalRms!, 1);
      this.dispatchOp(pass, this.pMatvec, this.bgLmHead!, Math.ceil(cfg.vocabSize / 4));
      if (copyArgmax && this.bgArgmax1 && this.bgArgmax2) {
        if (suppressCount > 0 && this.bgSuppressLogits) {
          this.dispatchOp(
            pass,
            this.pSuppressLogits,
            this.bgSuppressLogits,
            Math.ceil(suppressCount / 64)
          );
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

  public async stepForward(
    ids: ArrayLike<number>,
    t: number,
    docStart: number,
    computeLogits: boolean
  ): Promise<void> {
    const dev = this.device;
    if (!dev || !this.embedInBuf || !this.ngramInBuf || !this.embedTokensCpu) {
      throw new Error('KLM WebGPU engine not loaded');
    }
    if (t >= this.kvCacheCapacity) {
      await this.ensureKvCacheCapacity(t + 1);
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
        throw new Error(`KLM WebGPU validation error on dispatch: ${valErr.message}`);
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
    if (this.unloading || !dev || !this.embedInBuf || !this.ngramInBuf || !this.embedTokensCpu || !readBuf) {
      throw new Error('KLM WebGPU engine not loaded');
    }
    if (t >= this.kvCacheCapacity) {
      await this.ensureKvCacheCapacity(t + 1);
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
        throw new Error(`KLM WebGPU validation error on dispatch: ${valErr.message}`);
      }
    }

    await readBuf.mapAsync(GPUMapMode.READ);
    try {
      if (this.unloading || this.argmaxReadBuf !== readBuf) {
        throw new Error('KLM WebGPU engine unloaded during readback');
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
    if (this.unloading || !dev || !this.embedInBuf || !this.ngramInBuf || !this.embedTokensCpu || !readBuf) {
      throw new Error('KLM WebGPU engine not loaded');
    }
    if (t >= this.kvCacheCapacity) {
      await this.ensureKvCacheCapacity(t + 1);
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
        throw new Error(`KLM WebGPU validation error on dispatch: ${valErr.message}`);
      }
    }

    await readBuf.mapAsync(GPUMapMode.READ);
    try {
      if (this.unloading || this.logitsReadBuf !== readBuf) {
        throw new Error('KLM WebGPU engine unloaded during readback');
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

  public async readArgmaxTokenId(applyManifestSuppress: boolean): Promise<number> {
    const dev = this.device;
    const readBuf = this.argmaxReadBuf;
    if (this.unloading || !dev || !this.bgArgmax1 || !this.bgArgmax2 || !this.argmaxOutBuf || !readBuf) {
      throw new Error('KLM WebGPU engine not loaded');
    }
    const suppressCount = applyManifestSuppress
      ? this.syncSingleSuppress(this.manifest.suppressedTokenIds)
      : 0;
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    if (suppressCount > 0 && this.bgSuppressLogits) {
      this.dispatchOp(pass, this.pSuppressLogits, this.bgSuppressLogits, Math.ceil(suppressCount / 64));
    }
    this.dispatchOp(pass, this.pArgmax1, this.bgArgmax1, 128);
    this.dispatchOp(pass, this.pArgmax2, this.bgArgmax2, 1);
    pass.end();
    enc.copyBufferToBuffer(this.argmaxOutBuf, 0, readBuf, 0, 4);
    dev.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    try {
      if (this.unloading || this.argmaxReadBuf !== readBuf) {
        throw new Error('KLM WebGPU engine unloaded during readback');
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
      throw new Error('KLM WebGPU engine not loaded');
    }
    const bytes = this.cfg.vocabSize * 4;
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.logitsBuf, 0, readBuf, 0, bytes);
    dev.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    try {
      if (this.unloading || this.logitsReadBuf !== readBuf) {
        throw new Error('KLM WebGPU engine unloaded during readback');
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

    const suppressIds =
      req.suppressTokenIds && req.suppressTokenIds.length > 0
        ? req.suppressTokenIds
        : this.manifest.suppressedTokenIds;

    let finishReason: GenerationResult['finishReason'] = 'length';
    let stopReasonDetail: string | undefined;
    let rawText = '';
    let emittedClean = '';
    let docStart = 0;

    try {
      await this.ensureKvCacheCapacity(maxTotal);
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
        this.status = { ...this.status, state: 'error', error: msg };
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
    maxTotalVramBudget: number
  ) {
    const cur = this.swarmWorkspace;
    if (cur && cur.capB >= B && cur.capKv >= kvCap) {
      return cur;
    }

    const dev = this.device!;
    const cfg = this.cfg;
    const H = cfg.hiddenSize;
    const hd = cfg.headDim;
    const qd = cfg.numAttentionHeads * hd;
    const kd = cfg.numKeyValueHeads * hd;
    const inner = cfg.gdnHeads * cfg.gdnHeadDim;
    const inter = cfg.intermediateSize;
    const maxSources = cfg.numHiddenLayers + 2;
    const V = cfg.vocabSize;
    const attnStride = qd + 2 * kd + H;
    const gdnStride = 5 * inner + 2 * cfg.gdnHeadDim;
    const gdnStateBytes = cfg.gdnHeads * cfg.gdnHeadDim * cfg.gdnHeadDim * 4;
    const gdnWinBytes = (cfg.gdnConvKernel - 1) * inner * 4;
    const numAttnBlocks = this.blocks.filter((b) => b.isAttention).length;
    const numGdnBlocks = this.blocks.length - numAttnBlocks;

    let allocB = Math.max(cur?.capB ?? 0, B);
    let allocKv = Math.max(cur?.capKv ?? 0, kvCap);
    const estKvPerLayer = allocB * allocKv * kd * 4;
    const estTotalDyn =
      allocB *
      (numAttnBlocks * 2 * allocKv * kd * 4 +
        numGdnBlocks * (gdnStateBytes + 3 * gdnWinBytes) +
        2 * maxSources * H * 4);
    if (allocB > 1 && (estKvPerLayer > maxStorageLim || estTotalDyn > maxTotalVramBudget)) {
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
    const makeUniform4 = (d0: number, d1: number, d2 = 0, d3 = 0): GPUBuffer => {
      const ab = new ArrayBuffer(16);
      const u32 = new Uint32Array(ab);
      u32[0] = d0;
      u32[1] = d1;
      u32[2] = d2;
      u32[3] = d3;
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
    const makeResU = (slot: number, queryIdx: number, hasPartial: number): GPUBuffer => {
      const ab = new ArrayBuffer(32);
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      u32[0] = H;
      u32[1] = slot;
      u32[2] = queryIdx;
      u32[3] = hasPartial;
      f32[4] = cfg.rmsNormEps;
      const b = dev.createBuffer({
        size: 32,
        usage: GPUBufferUsage.UNIFORM,
        mappedAtCreation: true,
      });
      new Uint8Array(b.getMappedRange()).set(new Uint8Array(ab));
      b.unmap();
      ownedBufs.push(b);
      return b;
    };

    const batchCtrlBuf = makeBuf(16, GPUBufferUsage.UNIFORM | CD);
    const batchStepUniformBuf = makeBuf(416, GPUBufferUsage.UNIFORM | CD);
    const argmaxBatchUniformBuf = makeBuf(16, GPUBufferUsage.UNIFORM | CD);
    const uFirstAttnFlag = makeUniform4(1, 0, 0, 0);
    const uOtherAttnFlag = makeUniform4(0, 0, 0, 0);
    const uConvQ = makeUniform4(gdnStride, 0, 0, 0);
    const uConvK = makeUniform4(gdnStride, inner, 0, 0);
    const uConvV = makeUniform4(gdnStride, 2 * inner, 0, 0);

    const embedInBatchBuf = makeBuf(allocB * H * 4, S | CD);
    const ngramInBatchBuf = makeBuf(allocB * H * 4, S | CD);
    const srcValuesBatchBuf = makeBuf(allocB * maxSources * H * 4, S);
    const srcNormedBatchBuf = makeBuf(allocB * maxSources * H * 4, S);
    const mixedBatchBuf = makeBuf(allocB * H * 4, S);
    const normBatchBuf = makeBuf(allocB * H * 4, S);
    const mixerOutBatchBuf = makeBuf(allocB * H * 4, S);
    const blockSumBatchBuf = makeBuf(allocB * H * 4, S);

    const attnProjOutBatchBuf = makeBuf(allocB * attnStride * 4, S);
    const vFirstBatchBuf = makeBuf(allocB * kd * 4, S);
    const qVecBatchBuf = makeBuf(allocB * qd * 4, S);
    const attnOutBatchBuf = makeBuf(allocB * qd * 4, S);

    const gdnInOutBatchBuf = makeBuf(allocB * gdnStride * 4, S);
    const gdnQConvBatchBuf = makeBuf(allocB * inner * 4, S);
    const gdnKConvBatchBuf = makeBuf(allocB * inner * 4, S);
    const gdnVConvBatchBuf = makeBuf(allocB * inner * 4, S);
    const gdnFBatchBuf = makeBuf(allocB * inner * 4, S);
    const gdnGBatchBuf = makeBuf(allocB * inner * 4, S);
    const gdnGateBatchBuf = makeBuf(allocB * inner * 4, S);
    const gdnOBatchBuf = makeBuf(allocB * inner * 4, S);

    const ffnGateUpBatchBuf = makeBuf(allocB * 2 * inter * 4, S);
    const ffnActBatchBuf = makeBuf(allocB * inter * 4, S);
    const ffnDownBatchBuf = makeBuf(allocB * H * 4, S);

    const logitsBatchBuf = makeBuf(allocB * V * 4, S | CS);
    const logitsBatchReadBuf = makeBuf(allocB * V * 4, GPUBufferUsage.MAP_READ | CD);
    const argmaxBatchOutBuf = makeBuf(allocB * 4, S | CS);
    const argmaxBatchReadBuf = makeBuf(allocB * 4, GPUBufferUsage.MAP_READ | CD);

    const opUniformCache = new Map<string, GPUBuffer>();
    const getOpU = (rows: number, cols: number, inStride = 0, inOffset = 0) => {
      const k = `${rows}x${cols}x${inStride}x${inOffset}`;
      let u = opUniformCache.get(k);
      if (!u) {
        u = makeUniform4(rows, cols, inStride, inOffset);
        opUniformCache.set(k, u);
      }
      return u;
    };

    const makeMatmulBatch = (
      rows: number,
      cols: number,
      mat: GPUBuffer | GPUBufferBinding,
      vec: GPUBuffer,
      dst: GPUBuffer,
      inStride = 0,
      inOffset = 0
    ) =>
      dev.createBindGroup({
        layout: this.pMatmulBatch.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: getOpU(rows, cols, inStride, inOffset) } },
          { binding: 1, resource: 'buffer' in mat ? mat : { buffer: mat } },
          { binding: 2, resource: { buffer: vec } },
          { binding: 3, resource: { buffer: dst } },
          { binding: 4, resource: { buffer: batchCtrlBuf } },
        ],
      });

    const makeResAddBatch = (slot: number, vec: GPUBuffer) =>
      dev.createBindGroup({
        layout: this.pResAddBatch.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: makeResU(slot, 0, 0) } },
          { binding: 1, resource: { buffer: vec } },
          { binding: 3, resource: { buffer: srcValuesBatchBuf } },
          { binding: 4, resource: { buffer: srcNormedBatchBuf } },
          { binding: 6, resource: { buffer: batchStepUniformBuf } },
        ],
      });

    const makeResMixBatch = (nSrc: number, queryIdx: number, partial: GPUBuffer | null) =>
      dev.createBindGroup({
        layout: this.pResMixBatch.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: makeResU(nSrc, queryIdx, partial ? 1 : 0) } },
          { binding: 1, resource: { buffer: partial ?? embedInBatchBuf } },
          { binding: 2, resource: { buffer: this.attnResQueriesGpu! } },
          { binding: 3, resource: { buffer: srcValuesBatchBuf } },
          { binding: 4, resource: { buffer: srcNormedBatchBuf } },
          { binding: 5, resource: { buffer: mixedBatchBuf } },
          { binding: 6, resource: { buffer: batchStepUniformBuf } },
        ],
      });

    const bgArgmaxBatch = dev.createBindGroup({
      layout: this.pArgmaxBatch.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: argmaxBatchUniformBuf } },
        { binding: 2, resource: { buffer: logitsBatchBuf } },
        { binding: 3, resource: { buffer: argmaxBatchOutBuf } },
      ],
    });
    const bgResAddEmbedBatch = makeResAddBatch(0, embedInBatchBuf);
    const bgResAddNgramBatch = makeResAddBatch(1, ngramInBatchBuf);
    const bgResMixFinalBatch = makeResMixBatch(cfg.numHiddenLayers + 2, 2 * cfg.numHiddenLayers, null);
    const bgFinalRmsBatch = dev.createBindGroup({
      layout: this.pRmsnormBatch.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: batchStepUniformBuf } },
        { binding: 1, resource: { buffer: mixedBatchBuf } },
        { binding: 2, resource: { buffer: this.finalNormGpu! } },
        { binding: 3, resource: { buffer: normBatchBuf } },
      ],
    });
    const bgLmHeadBatch = makeMatmulBatch(V, H, this.lmHeadGpu!, normBatchBuf, logitsBatchBuf);

    const batchBlocks: NonNullable<KlmWebGpuEngine['swarmWorkspace']>['batchBlocks'] = this.blocks.map(
      (blk, i) => {
        const nSrcAtLayer = 2 + i;
        const bgResMixMixer = makeResMixBatch(nSrcAtLayer, 2 * i, null);
        const bgMixerNorm = dev.createBindGroup({
          layout: this.pRmsnormBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 1, resource: { buffer: mixedBatchBuf } },
            { binding: 2, resource: { buffer: blk.mixerNorm } },
            { binding: 3, resource: { buffer: normBatchBuf } },
          ],
        });
        const bgResMixFfn = makeResMixBatch(nSrcAtLayer, 2 * i + 1, mixerOutBatchBuf);
        const bgFfnNorm = dev.createBindGroup({
          layout: this.pRmsnormBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 1, resource: { buffer: mixedBatchBuf } },
            { binding: 2, resource: { buffer: blk.ffnNorm } },
            { binding: 3, resource: { buffer: normBatchBuf } },
          ],
        });
        const bgFfnGateUp = makeMatmulBatch(
          2 * inter,
          H,
          blk.ffnGateUp,
          normBatchBuf,
          ffnGateUpBatchBuf
        );
        const bgFfnSwiglu = dev.createBindGroup({
          layout: this.pSwigluPackedBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 1, resource: { buffer: ffnGateUpBatchBuf } },
            { binding: 3, resource: { buffer: ffnActBatchBuf } },
          ],
        });
        const bgFfnDown = makeMatmulBatch(H, inter, blk.ffnDown, ffnActBatchBuf, ffnDownBatchBuf);
        const bgBlockSum = dev.createBindGroup({
          layout: this.pAddTwoBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: batchStepUniformBuf } },
            { binding: 1, resource: { buffer: mixerOutBatchBuf } },
            { binding: 2, resource: { buffer: ffnDownBatchBuf } },
            { binding: 3, resource: { buffer: blockSumBatchBuf } },
          ],
        });
        const bgResAddBlock = makeResAddBatch(nSrcAtLayer, blockSumBatchBuf);

        if (blk.isAttention) {
          const kCacheBatch = makeBuf(allocB * allocKv * kd * 4, S | CD);
          const vCacheBatch = makeBuf(allocB * allocKv * kd * 4, S | CD);
          return {
            isAttention: true,
            kCacheBatch,
            vCacheBatch,
            bgResMixMixer,
            bgMixerNorm,
            bgQkvGate: makeMatmulBatch(
              attnStride,
              H,
              blk.qkvGateProj,
              normBatchBuf,
              attnProjOutBatchBuf
            ),
            bgAttnPrepQ: dev.createBindGroup({
              layout: this.pAttnPrepQBatch.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: batchStepUniformBuf } },
                { binding: 1, resource: { buffer: attnProjOutBatchBuf } },
                { binding: 2, resource: { buffer: blk.qNorm } },
                { binding: 3, resource: { buffer: qVecBatchBuf } },
              ],
            }),
            bgAttnPrepKv: dev.createBindGroup({
              layout: this.pAttnPrepKvBatch.getBindGroupLayout(0),
              entries: [
                {
                  binding: 0,
                  resource: { buffer: blk.isFirstAttn ? uFirstAttnFlag : uOtherAttnFlag },
                },
                { binding: 1, resource: { buffer: batchStepUniformBuf } },
                { binding: 2, resource: { buffer: attnProjOutBatchBuf } },
                { binding: 4, resource: { buffer: blk.kNorm } },
                { binding: 5, resource: { buffer: blk.valueMix } },
                { binding: 6, resource: { buffer: vFirstBatchBuf } },
                { binding: 7, resource: { buffer: kCacheBatch } },
                { binding: 8, resource: { buffer: vCacheBatch } },
              ],
            }),
            bgAttnStep: dev.createBindGroup({
              layout: this.pAttnStepBatch.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: batchStepUniformBuf } },
                { binding: 1, resource: { buffer: qVecBatchBuf } },
                { binding: 2, resource: { buffer: kCacheBatch } },
                { binding: 3, resource: { buffer: vCacheBatch } },
                { binding: 4, resource: { buffer: attnOutBatchBuf } },
              ],
            }),
            bgAttnGate: dev.createBindGroup({
              layout: this.pMulSigmoidGatePackedBatch.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: batchStepUniformBuf } },
                { binding: 1, resource: { buffer: attnProjOutBatchBuf } },
                { binding: 3, resource: { buffer: attnOutBatchBuf } },
              ],
            }),
            bgOProj: makeMatmulBatch(H, H, blk.oProj, attnOutBatchBuf, mixerOutBatchBuf),
            bgResMixFfn,
            bgFfnNorm,
            bgFfnGateUp,
            bgFfnSwiglu,
            bgFfnDown,
            bgBlockSum,
            bgResAddBlock,
          };
        } else {
          const gdnStateBatch = makeBuf(allocB * gdnStateBytes, S | CD);
          const winQBatch = makeBuf(allocB * gdnWinBytes, S | CD);
          const winKBatch = makeBuf(allocB * gdnWinBytes, S | CD);
          const winVBatch = makeBuf(allocB * gdnWinBytes, S | CD);
          const makeConvBatch = (
            uConv: GPUBuffer,
            wBuf: GPUBuffer,
            winBuf: GPUBuffer,
            outBuf: GPUBuffer
          ) =>
            dev.createBindGroup({
              layout: this.pShortConvBatch.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: batchStepUniformBuf } },
                { binding: 1, resource: { buffer: gdnInOutBatchBuf } },
                { binding: 2, resource: { buffer: wBuf } },
                { binding: 3, resource: { buffer: winBuf } },
                { binding: 4, resource: { buffer: outBuf } },
                { binding: 5, resource: { buffer: uConv } },
              ],
            });

          return {
            isAttention: false,
            gdnStateBatch,
            winQBatch,
            winKBatch,
            winVBatch,
            bgResMixMixer,
            bgMixerNorm,
            bgGdnIn: makeMatmulBatch(
              gdnStride,
              H,
              blk.gdnInProj,
              normBatchBuf,
              gdnInOutBatchBuf
            ),
            bgF1: makeMatmulBatch(
              inner,
              cfg.gdnHeadDim,
              blk.f1Proj,
              gdnInOutBatchBuf,
              gdnFBatchBuf,
              gdnStride,
              5 * inner
            ),
            bgG1: makeMatmulBatch(
              inner,
              cfg.gdnHeadDim,
              blk.g1Proj,
              gdnInOutBatchBuf,
              gdnGateBatchBuf,
              gdnStride,
              5 * inner + cfg.gdnHeadDim
            ),
            bgConvQ: makeConvBatch(uConvQ, blk.qConvW, winQBatch, gdnQConvBatchBuf),
            bgConvK: makeConvBatch(uConvK, blk.kConvW, winKBatch, gdnKConvBatchBuf),
            bgConvV: makeConvBatch(uConvV, blk.vConvW, winVBatch, gdnVConvBatchBuf),
            bgLogDecay: dev.createBindGroup({
              layout: this.pGdnLogDecayBatch.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: batchStepUniformBuf } },
                { binding: 1, resource: { buffer: gdnFBatchBuf } },
                { binding: 2, resource: { buffer: blk.dtBias } },
                { binding: 3, resource: { buffer: blk.aLog } },
                { binding: 4, resource: { buffer: gdnGBatchBuf } },
              ],
            }),
            bgRecurrence: dev.createBindGroup({
              layout: this.pGdnRecurrenceBatch.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: batchStepUniformBuf } },
                { binding: 1, resource: { buffer: gdnQConvBatchBuf } },
                { binding: 2, resource: { buffer: gdnKConvBatchBuf } },
                { binding: 3, resource: { buffer: gdnVConvBatchBuf } },
                { binding: 4, resource: { buffer: gdnGBatchBuf } },
                { binding: 5, resource: { buffer: gdnInOutBatchBuf } },
                { binding: 7, resource: { buffer: gdnStateBatch } },
                { binding: 8, resource: { buffer: gdnOBatchBuf } },
              ],
            }),
            bgONormGate: dev.createBindGroup({
              layout: this.pGdnONormGateBatch.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: batchStepUniformBuf } },
                { binding: 1, resource: { buffer: blk.oNorm } },
                { binding: 2, resource: { buffer: gdnGateBatchBuf } },
                { binding: 3, resource: { buffer: blk.g1Bias } },
                { binding: 4, resource: { buffer: gdnOBatchBuf } },
              ],
            }),
            bgOProj: makeMatmulBatch(H, inner, blk.oProj, gdnOBatchBuf, mixerOutBatchBuf),
            bgResMixFfn,
            bgFfnNorm,
            bgFfnGateUp,
            bgFfnSwiglu,
            bgFfnDown,
            bgBlockSum,
            bgResAddBlock,
          };
        }
      }
    );

    const stepAb = new ArrayBuffer(416);
    const stepU32 = new Uint32Array(stepAb);
    const stepF32 = new Float32Array(stepAb);
    const yarnFactor = cfg.yarnFactor ?? 1.0;
    const yarnOrigMaxPos = cfg.yarnOriginalMaxPositionEmbeddings ?? 2048;
    const yarnMscale = yarnFactor > 1.0 ? 0.1 * Math.log(yarnFactor) + 1.0 : 1.0;

    stepU32[0] = H;
    stepU32[1] = qd;
    stepU32[2] = kd;
    stepU32[3] = inner;
    stepU32[4] = cfg.numAttentionHeads;
    stepU32[5] = cfg.numKeyValueHeads;
    stepU32[6] = hd;
    stepU32[7] = cfg.gdnHeads;
    stepU32[8] = cfg.gdnHeadDim;
    stepU32[9] = inter;
    stepU32[10] = maxSources;
    stepF32[14] = cfg.rmsNormEps;
    stepF32[15] = cfg.ropeTheta;
    stepF32[16] = 1.0 / Math.sqrt(hd);
    stepF32[17] = yarnFactor;
    stepF32[18] = yarnOrigMaxPos;
    stepF32[19] = yarnMscale;
    stepF32[20] = cfg.decayFloor;
    stepF32[21] = cfg.gdnNormEps;
    stepF32[22] = 1.0 / Math.sqrt(cfg.gdnHeadDim);

    const ctrlAb = new ArrayBuffer(16);
    const argmaxAb = new ArrayBuffer(16);

    const ws = {
      capB: allocB,
      capKv: allocKv,
      ownedBufs,
      batchCtrlBuf,
      batchStepUniformBuf,
      argmaxBatchUniformBuf,
      embedInBatchBuf,
      ngramInBatchBuf,
      srcValuesBatchBuf,
      srcNormedBatchBuf,
      mixedBatchBuf,
      normBatchBuf,
      mixerOutBatchBuf,
      blockSumBatchBuf,
      attnProjOutBatchBuf,
      vFirstBatchBuf,
      qVecBatchBuf,
      attnOutBatchBuf,
      gdnInOutBatchBuf,
      gdnQConvBatchBuf,
      gdnKConvBatchBuf,
      gdnVConvBatchBuf,
      gdnFBatchBuf,
      gdnGBatchBuf,
      gdnGateBatchBuf,
      gdnOBatchBuf,
      ffnGateUpBatchBuf,
      ffnActBatchBuf,
      ffnDownBatchBuf,
      logitsBatchBuf,
      logitsBatchReadBuf,
      argmaxBatchOutBuf,
      argmaxBatchReadBuf,
      batchSuppressIdsBuf: null,
      batchSuppressCap: 0,
      cachedBatchSuppressKey: '',
      bgSuppressBatch: null,
      bgArgmaxBatch,
      bgResAddEmbedBatch,
      bgResAddNgramBatch,
      bgResMixFinalBatch,
      bgFinalRmsBatch,
      bgLmHeadBatch,
      batchBlocks,
      embedHost: new Float32Array(allocB * H),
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
    ws: NonNullable<KlmWebGpuEngine['swarmWorkspace']>,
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
    if (
      !this.device ||
      !this.tokenizer ||
      !this.embedTokensCpu ||
      !this.lmHeadGpu ||
      !this.finalNormGpu ||
      !this.attnResQueriesGpu
    ) {
      throw new Error('KLM WebGPU engine not loaded');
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
    const hd = cfg.headDim;
    const qd = cfg.numAttentionHeads * hd;
    const kd = cfg.numKeyValueHeads * hd;
    const inner = cfg.gdnHeads * cfg.gdnHeadDim;
    const inter = cfg.intermediateSize;
    const maxSources = cfg.numHiddenLayers + 2;
    const V = cfg.vocabSize;
    const attnStride = qd + 2 * kd + H;
    const gdnStride = 5 * inner + 2 * cfg.gdnHeadDim;
    const gdnStateBytes = cfg.gdnHeads * cfg.gdnHeadDim * cfg.gdnHeadDim * 4;
    const gdnWinBytes = (cfg.gdnConvKernel - 1) * inner * 4;
    const numAttnBlocks = this.blocks.filter((b) => b.isAttention).length;
    const numGdnBlocks = this.blocks.length - numAttnBlocks;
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
      const maxTotalVramBudget = 384 * 1024 * 1024;

      let cursor = 0;
      while (cursor < req.candidates.length && !this.aborted) {
        let waveCap = 0;
        let maxTotalInWave = 1;
        while (cursor + waveCap < req.candidates.length && waveCap < MAX_SWARM_BATCH_SLOTS) {
          const cand = req.candidates[cursor + waveCap];
          const candMax = Math.min(cfg.maxPositionEmbeddings, cand.promptIds.length + cand.maxNewTokens);
          const nextMax = Math.max(maxTotalInWave, candMax);
          const nextB = waveCap + 1;
          const perAttnKvBytes = nextB * nextMax * kd * 4;
          const totalDynamicBytes =
            nextB *
            (numAttnBlocks * 2 * nextMax * kd * 4 +
              numGdnBlocks * (gdnStateBytes + 3 * gdnWinBytes) +
              2 * maxSources * H * 4);
          if (
            nextB > 1 &&
            (perAttnKvBytes > maxStorageLim || totalDynamicBytes > maxTotalVramBudget)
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
        await this.ensureKvCacheCapacity(kvCap);
        const ws = this.ensureSwarmWorkspace(B, kvCap, maxStorageLim, maxTotalVramBudget);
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

        const promptGroups = new Map<string, { promptIds: number[]; slotIndices: number[] }>();
        for (let b = 0; b < B; b++) {
          const key = waveSpecs[b].promptIds.join(',');
          const grp = promptGroups.get(key);
          if (grp) grp.slotIndices.push(b);
          else promptGroups.set(key, { promptIds: waveSpecs[b].promptIds, slotIndices: [b] });
        }

        interface KlmGpuSlot {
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

        const slots: KlmGpuSlot[] = waveSpecs.map((spec, b) => {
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

        const commitSlotToken = (slot: KlmGpuSlot, nextId: number) => {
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

          const enc = dev.createCommandEncoder();
          const kvCopyBytes = pIds.length * kd * 4;
          for (const b of grp.slotIndices) {
            slots[b].docStart = nextDocStart;
            const slotKvByteOff = b * kvCap * kd * 4;
            const slotGdnStateOff = b * gdnStateBytes;
            const slotWinOff = b * gdnWinBytes;
            for (let li = 0; li < this.blocks.length; li++) {
              const srcB = this.blocks[li];
              const dstB = ws.batchBlocks[li];
              if (srcB.isAttention && dstB.isAttention) {
                enc.copyBufferToBuffer(srcB.kCache, 0, dstB.kCacheBatch, slotKvByteOff, kvCopyBytes);
                enc.copyBufferToBuffer(srcB.vCache, 0, dstB.vCacheBatch, slotKvByteOff, kvCopyBytes);
              } else if (!srcB.isAttention && !dstB.isAttention) {
                enc.copyBufferToBuffer(srcB.gdnState, 0, dstB.gdnStateBatch, slotGdnStateOff, gdnStateBytes);
                enc.copyBufferToBuffer(srcB.winQ, 0, dstB.winQBatch, slotWinOff, gdnWinBytes);
                enc.copyBufferToBuffer(srcB.winK, 0, dstB.winKBatch, slotWinOff, gdnWinBytes);
                enc.copyBufferToBuffer(srcB.winV, 0, dstB.winVBatch, slotWinOff, gdnWinBytes);
              }
            }
          }
          dev.queue.submit([enc.finish()]);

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

        const hWg = Math.ceil(H / 256);
        const innerWg = Math.ceil(inner / 256);
        const interWg = Math.ceil(inter / 256);
        const embedHost = ws.embedHost;
        const ngHost = ws.ngHost;
        const ctrlAb = ws.ctrlAb;
        const ctrlU32 = ws.ctrlU32;
        const stepAb = ws.stepAb;
        const stepU32 = ws.stepU32;
        stepU32[11] = kvCap;
        stepU32[12] = B;

        let validatedBatch = false;

        while (!this.aborted) {
          let activeMask = 0;
          let activeCount = 0;
          for (let b = 0; b < B; b++) {
            const slot = slots[b];
            if (slot.done) continue;
            const t = slot.ids.length - 1;
            const isDocStart = t === 0 || (cfg.eosResetsContext && slot.ids[t - 1] === cfg.eosTokenId);
            if (isDocStart) {
              slot.docStart = t;
            }
            const inDocPos = t - slot.docStart;
            const tok = slot.ids[t];
            embedHost.set(this.embedTokensCpu.subarray(tok * H, (tok + 1) * H), b * H);
            ngHost.set(
              this.computeNgramVector(tok, t >= 1 ? slot.ids[t - 1] : 0, t >= 2 ? slot.ids[t - 2] : 0),
              b * H
            );
            const sBase = 24 + b * 4;
            stepU32[sBase] = t;
            stepU32[sBase + 1] = slot.docStart;
            stepU32[sBase + 2] = inDocPos;
            stepU32[sBase + 3] = isDocStart ? 1 : 0;
            activeMask |= 1 << b;
            activeCount++;
          }
          if (activeCount === 0) break;

          if (!validatedBatch) {
            dev.pushErrorScope('validation');
          }

          ctrlU32[0] = B;
          ctrlU32[1] = activeMask >>> 0;
          stepU32[13] = activeMask >>> 0;
          dev.queue.writeBuffer(ws.batchCtrlBuf, 0, ctrlAb);
          dev.queue.writeBuffer(ws.batchStepUniformBuf, 0, stepAb);
          dev.queue.writeBuffer(
            ws.embedInBatchBuf,
            0,
            embedHost.buffer,
            embedHost.byteOffset,
            B * H * 4
          );
          dev.queue.writeBuffer(
            ws.ngramInBatchBuf,
            0,
            ngHost.buffer,
            ngHost.byteOffset,
            B * H * 4
          );
          if (canUseGpuArgmaxBatch) {
            ws.argmaxU32[0] = V;
            ws.argmaxU32[1] = B;
            ws.argmaxU32[2] = activeMask >>> 0;
            ws.argmaxU32[3] = batchSuppressCount;
            dev.queue.writeBuffer(ws.argmaxBatchUniformBuf, 0, ws.argmaxAb);
          }

          const enc = dev.createCommandEncoder();
          const pass = enc.beginComputePass();
          this.dispatchOp(pass, this.pResAddBatch, ws.bgResAddEmbedBatch, 1, B);
          this.dispatchOp(pass, this.pResAddBatch, ws.bgResAddNgramBatch, 1, B);

          for (const blk of ws.batchBlocks) {
            this.dispatchOp(pass, this.pResMixBatch, blk.bgResMixMixer, 1, B);
            this.dispatchOp(pass, this.pRmsnormBatch, blk.bgMixerNorm, 1, B);

            if (blk.isAttention) {
              this.dispatchOp(pass, this.pMatmulBatch, blk.bgQkvGate, attnStride, 1);
              this.dispatchOp(pass, this.pAttnPrepQBatch, blk.bgAttnPrepQ, cfg.numAttentionHeads, B);
              this.dispatchOp(pass, this.pAttnPrepKvBatch, blk.bgAttnPrepKv, cfg.numKeyValueHeads, B);
              this.dispatchOp(pass, this.pAttnStepBatch, blk.bgAttnStep, cfg.numAttentionHeads, B);
              this.dispatchOp(pass, this.pMulSigmoidGatePackedBatch, blk.bgAttnGate, hWg, B);
              this.dispatchOp(pass, this.pMatmulBatch, blk.bgOProj, H, 1);
            } else {
              this.dispatchOp(pass, this.pMatmulBatch, blk.bgGdnIn, gdnStride, 1);
              this.dispatchOp(pass, this.pMatmulBatch, blk.bgF1, inner, 1);
              this.dispatchOp(pass, this.pMatmulBatch, blk.bgG1, inner, 1);

              this.dispatchOp(pass, this.pShortConvBatch, blk.bgConvQ, innerWg, B);
              this.dispatchOp(pass, this.pShortConvBatch, blk.bgConvK, innerWg, B);
              this.dispatchOp(pass, this.pShortConvBatch, blk.bgConvV, innerWg, B);
              this.dispatchOp(pass, this.pGdnLogDecayBatch, blk.bgLogDecay, innerWg, B);
              this.dispatchOp(pass, this.pGdnRecurrenceBatch, blk.bgRecurrence, cfg.gdnHeads, B);
              this.dispatchOp(pass, this.pGdnONormGateBatch, blk.bgONormGate, cfg.gdnHeads, B);
              this.dispatchOp(pass, this.pMatmulBatch, blk.bgOProj, H, 1);
            }

            this.dispatchOp(pass, this.pResMixBatch, blk.bgResMixFfn, 1, B);
            this.dispatchOp(pass, this.pRmsnormBatch, blk.bgFfnNorm, 1, B);
            this.dispatchOp(pass, this.pMatmulBatch, blk.bgFfnGateUp, 2 * inter, 1);
            this.dispatchOp(pass, this.pSwigluPackedBatch, blk.bgFfnSwiglu, interWg, B);
            this.dispatchOp(pass, this.pMatmulBatch, blk.bgFfnDown, H, 1);
            this.dispatchOp(pass, this.pAddTwoBatch, blk.bgBlockSum, hWg, B);
            this.dispatchOp(pass, this.pResAddBatch, blk.bgResAddBlock, 1, B);
          }

          this.dispatchOp(pass, this.pResMixBatch, ws.bgResMixFinalBatch, 1, B);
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
              throw new Error(`KLM WebGPU swarm batch validation error: ${valErr.message}`);
            }
          }

          if (canUseGpuArgmaxBatch) {
            const readBuf = ws.argmaxBatchReadBuf;
            await readBuf.mapAsync(GPUMapMode.READ);
            try {
              if (this.unloading || this.swarmWorkspace !== ws) {
                throw new Error('KLM WebGPU engine unloaded during batch readback');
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
                throw new Error('KLM WebGPU engine unloaded during batch readback');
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
    await this.ensureKvCacheCapacity(clampedIds.length);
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
    this.kvCacheCapacity = 0;
    this.validatedFirstDispatch = false;

    for (const b of this.blocks) {
      b.mixerNorm.destroy();
      b.ffnNorm.destroy();
      b.ffnGateUp.destroy();
      b.ffnDown.destroy();
      b.oProj.destroy();
      if (b.isAttention) {
        b.qkvGateProj.destroy();
        b.qNorm.destroy();
        b.kNorm.destroy();
        b.valueMix.destroy();
        b.kCache.destroy();
        b.vCache.destroy();
      } else {
        b.gdnInProj.destroy();
        b.f1Proj.destroy();
        b.g1Proj.destroy();
        b.g1Bias.destroy();
        b.qConvW.destroy();
        b.kConvW.destroy();
        b.vConvW.destroy();
        b.aLog.destroy();
        b.dtBias.destroy();
        b.oNorm.destroy();
        b.gdnState.destroy();
        b.winQ.destroy();
        b.winK.destroy();
        b.winV.destroy();
      }
    }
    this.blocks = [];

    this.destroySwarmWorkspace();

    for (const u of this.paramUniforms) u.destroy();
    this.paramUniforms = [];

    const bufs = [
      this.embedInBuf,
      this.ngramInBuf,
      this.srcValuesBuf,
      this.srcNormedBuf,
      this.mixedBuf,
      this.normBuf,
      this.mixerOutBuf,
      this.blockSumBuf,
      this.attnProjOutBuf,
      this.vFirstBuf,
      this.qVecBuf,
      this.attnOutBuf,
      this.gdnInOutBuf,
      this.gdnQConvBuf,
      this.gdnKConvBuf,
      this.gdnVConvBuf,
      this.gdnFBuf,
      this.gdnGBuf,
      this.gdnGateBuf,
      this.gdnOBuf,
      this.ffnGateUpBuf,
      this.ffnActBuf,
      this.ffnDownBuf,
      this.logitsBuf,
      this.argmaxCandBuf,
      this.argmaxOutBuf,
      this.argmaxReadBuf,
      this.logitsReadBuf,
      this.suppressUniformBuf,
      this.suppressIdsBuf,
      this.gdnStepUniformBuf,
      this.attnStepFirstUniformBuf,
      this.attnStepOtherUniformBuf,
      this.lmHeadGpu,
      this.finalNormGpu,
      this.attnResQueriesGpu,
    ];
    for (const b of bufs) b?.destroy();

    this.embedInBuf = null;
    this.ngramInBuf = null;
    this.srcValuesBuf = null;
    this.srcNormedBuf = null;
    this.mixedBuf = null;
    this.normBuf = null;
    this.mixerOutBuf = null;
    this.blockSumBuf = null;
    this.attnProjOutBuf = null;
    this.vFirstBuf = null;
    this.qVecBuf = null;
    this.attnOutBuf = null;
    this.gdnInOutBuf = null;
    this.gdnQConvBuf = null;
    this.gdnKConvBuf = null;
    this.gdnVConvBuf = null;
    this.gdnFBuf = null;
    this.gdnGBuf = null;
    this.gdnGateBuf = null;
    this.gdnOBuf = null;
    this.ffnGateUpBuf = null;
    this.ffnActBuf = null;
    this.ffnDownBuf = null;
    this.logitsBuf = null;
    this.argmaxCandBuf = null;
    this.argmaxOutBuf = null;
    this.argmaxReadBuf = null;
    this.logitsReadBuf = null;
    this.suppressUniformBuf = null;
    this.suppressIdsBuf = null;
    this.suppressIdsCapacity = 0;
    this.cachedSuppressKey = '';
    this.cachedSuppressCount = 0;
    this.gdnStepUniformBuf = null;
    this.attnStepFirstUniformBuf = null;
    this.attnStepOtherUniformBuf = null;
    this.lmHeadGpu = null;
    this.finalNormGpu = null;
    this.attnResQueriesGpu = null;

    this.bgResAddEmbed = null;
    this.bgResAddNgram = null;
    this.bgResMixFinal = null;
    this.bgFinalRms = null;
    this.bgLmHead = null;
    this.bgSuppressLogits = null;
    this.bgArgmax1 = null;
    this.bgArgmax2 = null;

    this.device?.destroy();
    this.device = null;
    this.tokenizer = null;
    this.embedTokensCpu = null;
    this.memoryData = null;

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
