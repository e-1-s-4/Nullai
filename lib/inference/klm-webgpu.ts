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

// 2. MatVec: dim0 = rows, dim1 = cols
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

// 3. SwiGLU with separate gate (a) and up (b): out[j] = silu(a[j]) * b[j]
@compute @workgroup_size(256)
fn swiglu_sep(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= u.dim0) { return; }
  let g = a[j];
  out[j] = (g / (1.0 + exp(-g))) * b[j];
}

// 4. Sum two vectors: out[i] = a[i] + b[i]
@compute @workgroup_size(256)
fn add_two(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.dim0) { return; }
  out[i] = a[i] + b[i];
}

// 5. Multiply out[i] *= sigmoid(a[i] + (b[i] if dim1 == 1 else 0.0))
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

// 6. Argmax stage 1: reduce [vocabSize] -> 128 pairs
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
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> su: SuppressUniforms;
@group(0) @binding(1) var<storage, read> suppress_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> logits: array<f32>;

@compute @workgroup_size(64)
fn suppress_logits(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= su.count) { return; }
  let tok = suppress_ids[idx];
  logits[tok] = -3.402823e+38;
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
    if (s >= nSrc) { break; }
    let sOff = s * H;
    var dot: f32 = 0.0;
    var d = tid;
    loop {
      if (d >= H) { break; }
      dot = dot + srcNormed[sOff + d] * queries[qOff + d];
      d = d + 256u;
    }
    wg_sum[tid] = dot;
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
    var dot: f32 = 0.0;
    d = tid;
    loop {
      if (d >= H) { break; }
      dot = dot + (inputVec[d] * scale) * queries[qOff + d];
      d = d + 256u;
    }
    wg_sum[tid] = dot;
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

// Prep Q (workgroups 0..7) and K+V (workgroups 8..11): total 12 workgroups x 64 threads
@compute @workgroup_size(64)
fn klm_attn_prep(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let w = wid.x;
  let j = lid.x;
  let hd = au.headDim;
  let halfHd = hd >> 1u;

  if (w < au.nHead) {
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
  } else {
    let kvH = w - au.nHead;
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

    // Value + v_first mixing
    let vCur = vRaw[kvOff + j];
    if (au.isFirstAttn != 0u) {
      vFirst[kvOff + j] = vCur;
    }
    let vf = select(vFirst[kvOff + j], vCur, au.isFirstAttn != 0u);
    vCache[dst] = valueMix[0] * vCur + valueMix[1] * vf;
  }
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

  var maxScore: f32 = -3.402823e+38;
  var sumExp: f32 = 0.0;
  var acc: f32 = 0.0;

  var s = au.docStart;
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

// Pass 1: Short causal depthwise conv (kernel=4, doc-start masked) + SiLU
@compute @workgroup_size(256)
fn short_conv_silu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let inner = gu.inner;
  if (c >= inner) { return; }

  let m0 = select(0.0, 1.0, gu.inDocPos >= 3u);
  let m1 = select(0.0, 1.0, gu.inDocPos >= 2u);
  let m2 = select(0.0, 1.0, gu.inDocPos >= 1u);

  let w0 = winBuf[c];
  let w1 = winBuf[inner + c];
  let w2 = winBuf[2u * inner + c];
  let xCur = projIn[c];

  let cw = c * 4u;
  let conv = w0 * convW[cw] * m0
           + w1 * convW[cw + 1u] * m1
           + w2 * convW[cw + 2u] * m2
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

// Pass 2: fp32 log_decay = clamp_floor(-exp(A_log + log(softplus(f + dt_bias))), -20.0)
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

// Pass 3: Coalesced GDN-2 delta recurrence (4 workgroups = heads, 128 threads = vv column)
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
    if (kk >= hd) { break; }
    let sAddr = sBase + kk * hd + d;
    let sDecayed = state[sAddr] * wg_decay[kk];
    state[sAddr] = sDecayed;
    eraseVal = eraseVal + wg_bk[kk] * sDecayed;
    kk = kk + 1u;
  }

  let wSig = 1.0 / (1.0 + exp(-wRaw[idx]));
  let delta = wSig * vConv[idx] - eraseVal;

  var oVal: f32 = 0.0;
  kk = 0u;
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

// Pass 4: Per-head o_norm * sigmoid(gate + g1_bias)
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

interface KlmGpuAttentionBlock {
  isAttention: true;
  mixerNorm: GPUBuffer;
  ffnNorm: GPUBuffer;
  qProj: GPUBuffer;
  kProj: GPUBuffer;
  vProj: GPUBuffer;
  gateProj: GPUBuffer;
  oProj: GPUBuffer;
  qNorm: GPUBuffer;
  kNorm: GPUBuffer;
  valueMix: GPUBuffer;
  ffnGate: GPUBuffer;
  ffnUp: GPUBuffer;
  ffnDown: GPUBuffer;
  kCache: GPUBuffer;
  vCache: GPUBuffer;
  uAttnStep: GPUBuffer;
  isFirstAttn: boolean;
  bgResMixMixer: GPUBindGroup;
  bgMixerNorm: GPUBindGroup;
  bgQ: GPUBindGroup;
  bgK: GPUBindGroup;
  bgV: GPUBindGroup;
  bgGate: GPUBindGroup;
  bgAttnPrep: GPUBindGroup;
  bgAttnStep: GPUBindGroup;
  bgAttnGate: GPUBindGroup;
  bgOProj: GPUBindGroup;
  bgResMixFfn: GPUBindGroup;
  bgFfnNorm: GPUBindGroup;
  bgFfnGate: GPUBindGroup;
  bgFfnUp: GPUBindGroup;
  bgFfnSwiglu: GPUBindGroup;
  bgFfnDown: GPUBindGroup;
  bgBlockSum: GPUBindGroup;
  bgResAddBlock: GPUBindGroup;
}

interface KlmGpuGdnBlock {
  isAttention: false;
  mixerNorm: GPUBuffer;
  ffnNorm: GPUBuffer;
  qProj: GPUBuffer;
  kProj: GPUBuffer;
  vProj: GPUBuffer;
  bProj: GPUBuffer;
  wProj: GPUBuffer;
  f0Proj: GPUBuffer;
  f1Proj: GPUBuffer;
  g0Proj: GPUBuffer;
  g1Proj: GPUBuffer;
  g1Bias: GPUBuffer;
  qConvW: GPUBuffer;
  kConvW: GPUBuffer;
  vConvW: GPUBuffer;
  aLog: GPUBuffer;
  dtBias: GPUBuffer;
  oNorm: GPUBuffer;
  oProj: GPUBuffer;
  ffnGate: GPUBuffer;
  ffnUp: GPUBuffer;
  ffnDown: GPUBuffer;
  gdnState: GPUBuffer;
  winQ: GPUBuffer;
  winK: GPUBuffer;
  winV: GPUBuffer;
  bgResMixMixer: GPUBindGroup;
  bgMixerNorm: GPUBindGroup;
  bgQ: GPUBindGroup;
  bgK: GPUBindGroup;
  bgV: GPUBindGroup;
  bgB: GPUBindGroup;
  bgW: GPUBindGroup;
  bgF0: GPUBindGroup;
  bgF1: GPUBindGroup;
  bgG0: GPUBindGroup;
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
  bgFfnGate: GPUBindGroup;
  bgFfnUp: GPUBindGroup;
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

  private qAttnBuf: GPUBuffer | null = null;
  private kAttnBuf: GPUBuffer | null = null;
  private vAttnBuf: GPUBuffer | null = null;
  private vFirstBuf: GPUBuffer | null = null;
  private qVecBuf: GPUBuffer | null = null;
  private attnOutBuf: GPUBuffer | null = null;
  private attnGateBuf: GPUBuffer | null = null;

  private gdnQBuf: GPUBuffer | null = null;
  private gdnKBuf: GPUBuffer | null = null;
  private gdnVBuf: GPUBuffer | null = null;
  private gdnQConvBuf: GPUBuffer | null = null;
  private gdnKConvBuf: GPUBuffer | null = null;
  private gdnVConvBuf: GPUBuffer | null = null;
  private gdnBBuf: GPUBuffer | null = null;
  private gdnWBuf: GPUBuffer | null = null;
  private gdnF0Buf: GPUBuffer | null = null;
  private gdnFBuf: GPUBuffer | null = null;
  private gdnGBuf: GPUBuffer | null = null;
  private gdnG0Buf: GPUBuffer | null = null;
  private gdnGateBuf: GPUBuffer | null = null;
  private gdnOBuf: GPUBuffer | null = null;

  private ffnGateBuf: GPUBuffer | null = null;
  private ffnUpBuf: GPUBuffer | null = null;
  private ffnActBuf: GPUBuffer | null = null;
  private ffnDownBuf: GPUBuffer | null = null;

  private logitsBuf: GPUBuffer | null = null;
  private argmaxCandBuf: GPUBuffer | null = null;
  private argmaxOutBuf: GPUBuffer | null = null;
  private argmaxReadBuf: GPUBuffer | null = null;
  private logitsReadBuf: GPUBuffer | null = null;
  private suppressIdsBuf: GPUBuffer | null = null;
  private suppressCount = 0;

  private gdnStepUniformBuf: GPUBuffer | null = null;
  private paramUniforms: GPUBuffer[] = [];

  private bgResAddEmbed: GPUBindGroup | null = null;
  private bgResAddNgram: GPUBindGroup | null = null;
  private bgResMixFinal: GPUBindGroup | null = null;
  private bgFinalRms: GPUBindGroup | null = null;
  private bgLmHead: GPUBindGroup | null = null;
  private bgSuppressLogits: GPUBindGroup | null = null;
  private bgArgmax1: GPUBindGroup | null = null;
  private bgArgmax2: GPUBindGroup | null = null;

  // Pipelines
  private pRmsnorm!: GPUComputePipeline;
  private pMatvec!: GPUComputePipeline;
  private pSwigluSep!: GPUComputePipeline;
  private pAddTwo!: GPUComputePipeline;
  private pMulSigmoidGate!: GPUComputePipeline;
  private pSuppressLogits!: GPUComputePipeline;
  private pArgmax1!: GPUComputePipeline;
  private pArgmax2!: GPUComputePipeline;
  private pResAdd!: GPUComputePipeline;
  private pResMix!: GPUComputePipeline;
  private pAttnPrep!: GPUComputePipeline;
  private pAttnStep!: GPUComputePipeline;
  private pShortConv!: GPUComputePipeline;
  private pGdnLogDecay!: GPUComputePipeline;
  private pGdnRecurrence!: GPUComputePipeline;
  private pGdnONormGate!: GPUComputePipeline;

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

  private createBufferFromU32(data: Uint32Array, usage: GPUBufferUsageFlags): GPUBuffer {
    if (!this.device) throw new Error('No GPUDevice');
    const alignedSize = Math.max(4, (data.byteLength + 3) & ~3);
    const buf = this.device.createBuffer({
      size: alignedSize,
      usage: usage | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    new Uint32Array(buf.getMappedRange()).set(data);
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

    const compileMod = async (code: string, label: string) => {
      const mod = this.device!.createShaderModule({ code });
      const info = await mod.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length > 0) {
        throw new Error(`WGSL ${label} error: ${errs.map((e) => e.message).join('; ')}`);
      }
      return mod;
    };

    const mCommon = await compileMod(WGSL_COMMON, 'common');
    const mArgmax2 = await compileMod(WGSL_ARGMAX2, 'argmax2');
    const mSuppress = await compileMod(WGSL_SUPPRESS, 'suppress');
    const mRes = await compileMod(WGSL_ATTN_RES, 'attn_res');
    const mAttn = await compileMod(WGSL_KLM_ATTN, 'klm_attn');
    const mShortConv = await compileMod(WGSL_SHORT_CONV, 'short_conv');
    const mGdnDecay = await compileMod(WGSL_GDN_DECAY, 'gdn_decay');
    const mGdnRec = await compileMod(WGSL_GDN_RECURRENCE, 'gdn_recurrence');
    const mGdnONorm = await compileMod(WGSL_GDN_ONORM, 'gdn_onorm');

    this.pRmsnorm = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mCommon, entryPoint: 'rmsnorm_weighted' },
    });
    this.pMatvec = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mCommon, entryPoint: 'matvec' },
    });
    this.pSwigluSep = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mCommon, entryPoint: 'swiglu_sep' },
    });
    this.pAddTwo = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mCommon, entryPoint: 'add_two' },
    });
    this.pMulSigmoidGate = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mCommon, entryPoint: 'mul_sigmoid_gate' },
    });
    this.pSuppressLogits = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mSuppress, entryPoint: 'suppress_logits' },
    });
    this.pArgmax1 = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mCommon, entryPoint: 'argmax_stage1' },
    });
    this.pArgmax2 = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mArgmax2, entryPoint: 'argmax_stage2' },
    });
    this.pResAdd = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mRes, entryPoint: 'attn_res_add' },
    });
    this.pResMix = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mRes, entryPoint: 'attn_res_mix' },
    });
    this.pAttnPrep = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mAttn, entryPoint: 'klm_attn_prep' },
    });
    this.pAttnStep = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mAttn, entryPoint: 'klm_attention_step' },
    });
    this.pShortConv = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mShortConv, entryPoint: 'short_conv_silu' },
    });
    this.pGdnLogDecay = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mGdnDecay, entryPoint: 'gdn_log_decay' },
    });
    this.pGdnRecurrence = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mGdnRec, entryPoint: 'gdn_recurrence' },
    });
    this.pGdnONormGate = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mGdnONorm, entryPoint: 'gdn_o_norm_gate' },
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

      const minStorage = 8_519_680; // ~8.1 MiB for embed.weight [4160 * 512 * 4]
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

      this.qAttnBuf = this.createEmptyBuffer(qd * 4, S);
      this.kAttnBuf = this.createEmptyBuffer(kd * 4, S);
      this.vAttnBuf = this.createEmptyBuffer(kd * 4, S);
      this.vFirstBuf = this.createEmptyBuffer(kd * 4, S);
      this.qVecBuf = this.createEmptyBuffer(qd * 4, S);
      this.attnOutBuf = this.createEmptyBuffer(qd * 4, S);
      this.attnGateBuf = this.createEmptyBuffer(H * 4, S);

      this.gdnQBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnKBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnVBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnQConvBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnKConvBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnVConvBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnBBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnWBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnF0Buf = this.createEmptyBuffer(cfg.gdnHeadDim * 4, S);
      this.gdnFBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnGBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnG0Buf = this.createEmptyBuffer(cfg.gdnHeadDim * 4, S);
      this.gdnGateBuf = this.createEmptyBuffer(inner * 4, S);
      this.gdnOBuf = this.createEmptyBuffer(inner * 4, S);

      this.ffnGateBuf = this.createEmptyBuffer(inter * 4, S);
      this.ffnUpBuf = this.createEmptyBuffer(inter * 4, S);
      this.ffnActBuf = this.createEmptyBuffer(inter * 4, S);
      this.ffnDownBuf = this.createEmptyBuffer(H * 4, S);

      this.logitsBuf = this.createEmptyBuffer(cfg.vocabSize * 4, S | CS);
      this.argmaxCandBuf = this.createEmptyBuffer(256 * 4, S);
      this.argmaxOutBuf = this.createEmptyBuffer(4, S | CS);
      this.argmaxReadBuf = this.createEmptyBuffer(4, GPUBufferUsage.MAP_READ | CD);
      this.logitsReadBuf = this.createEmptyBuffer(cfg.vocabSize * 4, GPUBufferUsage.MAP_READ | CD);

      const supList = this.manifest.suppressedTokenIds ?? [];
      this.suppressCount = supList.length;
      this.suppressIdsBuf = this.createBufferFromU32(
        new Uint32Array(supList.length > 0 ? supList : [0]),
        S
      );

      this.gdnStepUniformBuf = this.createEmptyBuffer(32, GPUBufferUsage.UNIFORM | CD);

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

      const makeMatvec = (rows: number, cols: number, mat: GPUBuffer, vec: GPUBuffer, dst: GPUBuffer) =>
        dev.createBindGroup({
          layout: this.pMatvec.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: makeUniform(rows, cols, 0, 0) } },
            { binding: 1, resource: { buffer: mat } },
            { binding: 2, resource: { buffer: vec } },
            { binding: 3, resource: { buffer: dst } },
          ],
        });

      const uRmsHidden = makeUniform(H, 0, 0, 0, cfg.rmsNormEps);
      const uAddHidden = makeUniform(H, 0, 0, 0);
      const uGateAttn = makeUniform(H, 0, 0, 0);
      const uSwiglu = makeUniform(inter, 0, 0, 0);
      const uSuppress = makeUniform(this.suppressCount, 0, 0, 0);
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
      this.bgSuppressLogits = dev.createBindGroup({
        layout: this.pSuppressLogits.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uSuppress } },
          { binding: 1, resource: { buffer: this.suppressIdsBuf } },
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

      this.blocks = [];
      let seenFirstAttn = false;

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
        const ffnGate = this.createBufferFromF32(await sf.readFloat32(`${p}.ffn.gate.weight`), S);
        const ffnUp = this.createBufferFromF32(await sf.readFloat32(`${p}.ffn.up.weight`), S);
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
        const bgFfnGate = makeMatvec(inter, H, ffnGate, this.normBuf, this.ffnGateBuf);
        const bgFfnUp = makeMatvec(inter, H, ffnUp, this.normBuf, this.ffnUpBuf);
        const bgFfnSwiglu = dev.createBindGroup({
          layout: this.pSwigluSep.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uSwiglu } },
            { binding: 1, resource: { buffer: this.ffnGateBuf } },
            { binding: 2, resource: { buffer: this.ffnUpBuf } },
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
          const qProj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.q_proj.weight`),
            S
          );
          const kProj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.k_proj.weight`),
            S
          );
          const vProj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.v_proj.weight`),
            S
          );
          const gateProj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.gate_proj.weight`),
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
          const uAttnStep = this.createEmptyBuffer(64, GPUBufferUsage.UNIFORM | CD);

          this.blocks.push({
            isAttention: true,
            mixerNorm,
            ffnNorm,
            qProj,
            kProj,
            vProj,
            gateProj,
            oProj,
            qNorm,
            kNorm,
            valueMix,
            ffnGate,
            ffnUp,
            ffnDown,
            kCache,
            vCache,
            uAttnStep,
            isFirstAttn,
            bgResMixMixer,
            bgMixerNorm,
            bgQ: makeMatvec(qd, H, qProj, this.normBuf, this.qAttnBuf),
            bgK: makeMatvec(kd, H, kProj, this.normBuf, this.kAttnBuf),
            bgV: makeMatvec(kd, H, vProj, this.normBuf, this.vAttnBuf),
            bgGate: makeMatvec(H, H, gateProj, this.normBuf, this.attnGateBuf),
            bgAttnPrep: dev.createBindGroup({
              layout: this.pAttnPrep.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uAttnStep } },
                { binding: 1, resource: { buffer: this.qAttnBuf } },
                { binding: 2, resource: { buffer: this.kAttnBuf } },
                { binding: 3, resource: { buffer: this.vAttnBuf } },
                { binding: 4, resource: { buffer: qNorm } },
                { binding: 5, resource: { buffer: kNorm } },
                { binding: 6, resource: { buffer: valueMix } },
                { binding: 7, resource: { buffer: this.vFirstBuf } },
                { binding: 8, resource: { buffer: this.qVecBuf } },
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
                { binding: 1, resource: { buffer: this.attnGateBuf } },
                { binding: 2, resource: { buffer: this.attnGateBuf } },
                { binding: 3, resource: { buffer: this.attnOutBuf } },
              ],
            }),
            bgOProj: makeMatvec(H, H, oProj, this.attnOutBuf, this.mixerOutBuf),
            bgResMixFfn,
            bgFfnNorm,
            bgFfnGate,
            bgFfnUp,
            bgFfnSwiglu,
            bgFfnDown,
            bgBlockSum,
            bgResAddBlock,
          });
        } else {
          const qProj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.q_proj.weight`),
            S
          );
          const kProj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.k_proj.weight`),
            S
          );
          const vProj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.v_proj.weight`),
            S
          );
          const bProj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.b_proj.weight`),
            S
          );
          const wProj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.w_proj.weight`),
            S
          );
          const f0Proj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.f_proj.0.weight`),
            S
          );
          const f1Proj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.f_proj.1.weight`),
            S
          );
          const g0Proj = this.createBufferFromF32(
            await sf.readFloat32(`${p}.mixer.g_proj.0.weight`),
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
          const gdnState = this.createEmptyBuffer(gdnStateBytes, S);
          const winQ = this.createEmptyBuffer(gdnWinBytes, S);
          const winK = this.createEmptyBuffer(gdnWinBytes, S);
          const winV = this.createEmptyBuffer(gdnWinBytes, S);

          const makeConvBg = (
            projBuf: GPUBuffer,
            weightBuf: GPUBuffer,
            winBuf: GPUBuffer,
            outBuf: GPUBuffer
          ) =>
            dev.createBindGroup({
              layout: this.pShortConv.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.gdnStepUniformBuf! } },
                { binding: 1, resource: { buffer: projBuf } },
                { binding: 2, resource: { buffer: weightBuf } },
                { binding: 3, resource: { buffer: winBuf } },
                { binding: 4, resource: { buffer: outBuf } },
              ],
            });

          this.blocks.push({
            isAttention: false,
            mixerNorm,
            ffnNorm,
            qProj,
            kProj,
            vProj,
            bProj,
            wProj,
            f0Proj,
            f1Proj,
            g0Proj,
            g1Proj,
            g1Bias,
            qConvW,
            kConvW,
            vConvW,
            aLog,
            dtBias,
            oNorm,
            oProj,
            ffnGate,
            ffnUp,
            ffnDown,
            gdnState,
            winQ,
            winK,
            winV,
            bgResMixMixer,
            bgMixerNorm,
            bgQ: makeMatvec(inner, H, qProj, this.normBuf, this.gdnQBuf),
            bgK: makeMatvec(inner, H, kProj, this.normBuf, this.gdnKBuf),
            bgV: makeMatvec(inner, H, vProj, this.normBuf, this.gdnVBuf),
            bgB: makeMatvec(inner, H, bProj, this.normBuf, this.gdnBBuf),
            bgW: makeMatvec(inner, H, wProj, this.normBuf, this.gdnWBuf),
            bgF0: makeMatvec(cfg.gdnHeadDim, H, f0Proj, this.normBuf, this.gdnF0Buf),
            bgF1: makeMatvec(inner, cfg.gdnHeadDim, f1Proj, this.gdnF0Buf, this.gdnFBuf),
            bgG0: makeMatvec(cfg.gdnHeadDim, H, g0Proj, this.normBuf, this.gdnG0Buf),
            bgG1: makeMatvec(inner, cfg.gdnHeadDim, g1Proj, this.gdnG0Buf, this.gdnGateBuf),
            bgConvQ: makeConvBg(this.gdnQBuf, qConvW, winQ, this.gdnQConvBuf),
            bgConvK: makeConvBg(this.gdnKBuf, kConvW, winK, this.gdnKConvBuf),
            bgConvV: makeConvBg(this.gdnVBuf, vConvW, winV, this.gdnVConvBuf),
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
                { binding: 5, resource: { buffer: this.gdnBBuf } },
                { binding: 6, resource: { buffer: this.gdnWBuf } },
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
            bgFfnGate,
            bgFfnUp,
            bgFfnSwiglu,
            bgFfnDown,
            bgBlockSum,
            bgResAddBlock,
          });
        }
        report(`block ${i + 1}/${cfg.numHiddenLayers}`);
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
    const out = new Float32Array(cfg.hiddenSize);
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
    const kd = this.cfg.numKeyValueHeads * this.cfg.headDim;
    const clampedTarget = Math.min(this.cfg.maxPositionEmbeddings, neededLen);
    if (clampedTarget <= this.kvCacheCapacity) return;

    const newCap = Math.min(
      this.cfg.maxPositionEmbeddings,
      Math.max(clampedTarget, Math.max(4096, this.kvCacheCapacity * 2))
    );
    const oldBytes = this.kvCacheCapacity * kd * 4;
    const newBytes = newCap * kd * 4;
    const S = GPUBufferUsage.STORAGE;
    const CD = GPUBufferUsage.COPY_DST;
    const CS = GPUBufferUsage.COPY_SRC;

    const oldBuffers: GPUBuffer[] = [];
    const enc = dev.createCommandEncoder();

    for (const blk of this.blocks) {
      if (!blk.isAttention) continue;
      const newK = this.createEmptyBuffer(newBytes, S | CS | CD);
      const newV = this.createEmptyBuffer(newBytes, S | CS | CD);
      if (oldBytes > 0) {
        enc.copyBufferToBuffer(blk.kCache, 0, newK, 0, oldBytes);
        enc.copyBufferToBuffer(blk.vCache, 0, newV, 0, oldBytes);
      }
      oldBuffers.push(blk.kCache, blk.vCache);
      blk.kCache = newK;
      blk.vCache = newV;
      blk.bgAttnPrep = dev.createBindGroup({
        layout: this.pAttnPrep.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: blk.uAttnStep } },
          { binding: 1, resource: { buffer: this.qAttnBuf! } },
          { binding: 2, resource: { buffer: this.kAttnBuf! } },
          { binding: 3, resource: { buffer: this.vAttnBuf! } },
          { binding: 4, resource: { buffer: blk.qNorm } },
          { binding: 5, resource: { buffer: blk.kNorm } },
          { binding: 6, resource: { buffer: blk.valueMix } },
          { binding: 7, resource: { buffer: this.vFirstBuf! } },
          { binding: 8, resource: { buffer: this.qVecBuf! } },
          { binding: 9, resource: { buffer: newK } },
          { binding: 10, resource: { buffer: newV } },
        ],
      });
      blk.bgAttnStep = dev.createBindGroup({
        layout: this.pAttnStep.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: blk.uAttnStep } },
          { binding: 8, resource: { buffer: this.qVecBuf! } },
          { binding: 9, resource: { buffer: newK } },
          { binding: 10, resource: { buffer: newV } },
          { binding: 11, resource: { buffer: this.attnOutBuf! } },
        ],
      });
    }

    dev.queue.submit([enc.finish()]);
    await dev.queue.onSubmittedWorkDone();
    for (const b of oldBuffers) b.destroy();
    this.kvCacheCapacity = newCap;
  }

  private writeStepUniforms(t: number, docStart: number): void {
    const dev = this.device!;
    const cfg = this.cfg;
    const inDocPos = t - docStart;
    const isDocStart = t === 0 || inDocPos === 0 ? 1 : 0;

    // GDN step uniform (32 bytes)
    const gdnAb = new ArrayBuffer(32);
    const gu32 = new Uint32Array(gdnAb);
    const gf32 = new Float32Array(gdnAb);
    gu32[0] = inDocPos;
    gu32[1] = isDocStart;
    gu32[2] = cfg.gdnHeads * cfg.gdnHeadDim;
    gu32[3] = cfg.gdnHeads;
    gu32[4] = cfg.gdnHeadDim;
    gf32[5] = cfg.decayFloor;
    gf32[6] = cfg.gdnNormEps;
    gf32[7] = 1.0 / Math.sqrt(cfg.gdnHeadDim);
    dev.queue.writeBuffer(this.gdnStepUniformBuf!, 0, gdnAb);

    // Attention step uniforms (64 bytes per attention layer)
    const yarnFactor = cfg.yarnFactor ?? 1.0;
    const yarnOrigMaxPos = cfg.yarnOriginalMaxPositionEmbeddings ?? 2048;
    const yarnMscale = yarnFactor > 1.0 ? 0.1 * Math.log(yarnFactor) + 1.0 : 1.0;
    const attnAb = new ArrayBuffer(64);
    const au32 = new Uint32Array(attnAb);
    const af32 = new Float32Array(attnAb);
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

    for (const blk of this.blocks) {
      if (blk.isAttention) {
        au32[9] = blk.isFirstAttn ? 1 : 0;
        dev.queue.writeBuffer(blk.uAttnStep, 0, attnAb);
      }
    }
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
    if (!dev || !this.embedInBuf || !this.ngramInBuf || !this.embedTokensCpu) {
      throw new Error('KLM WebGPU engine not loaded');
    }
    if (t >= this.kvCacheCapacity) {
      await this.ensureKvCacheCapacity(t + 1);
    }
    const cfg = this.cfg;
    const H = cfg.hiddenSize;
    const qd = cfg.numAttentionHeads * cfg.headDim;
    const kd = cfg.numKeyValueHeads * cfg.headDim;
    const inner = cfg.gdnHeads * cfg.gdnHeadDim;
    const inter = cfg.intermediateSize;
    const tokenId = ids[t];
    if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= cfg.vocabSize) {
      throw new Error(`Token ID out of range (${tokenId}) for vocabSize ${cfg.vocabSize}`);
    }

    const embSlice = this.embedTokensCpu.subarray(tokenId * H, (tokenId + 1) * H);
    dev.queue.writeBuffer(this.embedInBuf, 0, embSlice.buffer, embSlice.byteOffset, embSlice.byteLength);
    const ngVec = this.computeNgramVector(
      tokenId,
      t >= 1 ? ids[t - 1] : 0,
      t >= 2 ? ids[t - 2] : 0
    );
    dev.queue.writeBuffer(this.ngramInBuf, 0, ngVec.buffer, ngVec.byteOffset, ngVec.byteLength);
    this.writeStepUniforms(t, docStart);

    const enc = dev.createCommandEncoder();
    this.encodeOp(enc, this.pResAdd, this.bgResAddEmbed!, 1);
    this.encodeOp(enc, this.pResAdd, this.bgResAddNgram!, 1);

    const hWg = Math.ceil(H / 256);
    const innerWg = Math.ceil(inner / 256);
    const interWg = Math.ceil(inter / 256);

    for (const blk of this.blocks) {
      this.encodeOp(enc, this.pResMix, blk.bgResMixMixer, 1);
      this.encodeOp(enc, this.pRmsnorm, blk.bgMixerNorm, 1);

      if (blk.isAttention) {
        this.encodeOp(enc, this.pMatvec, blk.bgQ, qd);
        this.encodeOp(enc, this.pMatvec, blk.bgK, kd);
        this.encodeOp(enc, this.pMatvec, blk.bgV, kd);
        this.encodeOp(enc, this.pMatvec, blk.bgGate, H);
        this.encodeOp(enc, this.pAttnPrep, blk.bgAttnPrep, cfg.numAttentionHeads + cfg.numKeyValueHeads);
        this.encodeOp(enc, this.pAttnStep, blk.bgAttnStep, cfg.numAttentionHeads);
        this.encodeOp(enc, this.pMulSigmoidGate, blk.bgAttnGate, hWg);
        this.encodeOp(enc, this.pMatvec, blk.bgOProj, H);
      } else {
        this.encodeOp(enc, this.pMatvec, blk.bgQ, inner);
        this.encodeOp(enc, this.pMatvec, blk.bgK, inner);
        this.encodeOp(enc, this.pMatvec, blk.bgV, inner);
        this.encodeOp(enc, this.pMatvec, blk.bgB, inner);
        this.encodeOp(enc, this.pMatvec, blk.bgW, inner);
        this.encodeOp(enc, this.pMatvec, blk.bgF0, cfg.gdnHeadDim);
        this.encodeOp(enc, this.pMatvec, blk.bgF1, inner);
        this.encodeOp(enc, this.pMatvec, blk.bgG0, cfg.gdnHeadDim);
        this.encodeOp(enc, this.pMatvec, blk.bgG1, inner);

        this.encodeOp(enc, this.pShortConv, blk.bgConvQ, innerWg);
        this.encodeOp(enc, this.pShortConv, blk.bgConvK, innerWg);
        this.encodeOp(enc, this.pShortConv, blk.bgConvV, innerWg);
        this.encodeOp(enc, this.pGdnLogDecay, blk.bgLogDecay, innerWg);
        this.encodeOp(enc, this.pGdnRecurrence, blk.bgRecurrence, cfg.gdnHeads);
        this.encodeOp(enc, this.pGdnONormGate, blk.bgONormGate, cfg.gdnHeads);
        this.encodeOp(enc, this.pMatvec, blk.bgOProj, H);
      }

      this.encodeOp(enc, this.pResMix, blk.bgResMixFfn, 1);
      this.encodeOp(enc, this.pRmsnorm, blk.bgFfnNorm, 1);
      this.encodeOp(enc, this.pMatvec, blk.bgFfnGate, inter);
      this.encodeOp(enc, this.pMatvec, blk.bgFfnUp, inter);
      this.encodeOp(enc, this.pSwigluSep, blk.bgFfnSwiglu, interWg);
      this.encodeOp(enc, this.pMatvec, blk.bgFfnDown, H);
      this.encodeOp(enc, this.pAddTwo, blk.bgBlockSum, hWg);
      this.encodeOp(enc, this.pResAdd, blk.bgResAddBlock, 1);
    }

    if (computeLogits) {
      this.encodeOp(enc, this.pResMix, this.bgResMixFinal!, 1);
      this.encodeOp(enc, this.pRmsnorm, this.bgFinalRms!, 1);
      this.encodeOp(enc, this.pMatvec, this.bgLmHead!, cfg.vocabSize);
    }

    dev.queue.submit([enc.finish()]);
  }

  public async readArgmaxTokenId(applyManifestSuppress: boolean): Promise<number> {
    const dev = this.device;
    const readBuf = this.argmaxReadBuf;
    if (this.unloading || !dev || !this.bgArgmax1 || !this.bgArgmax2 || !this.argmaxOutBuf || !readBuf) {
      throw new Error('KLM WebGPU engine not loaded');
    }
    const enc = dev.createCommandEncoder();
    if (applyManifestSuppress && this.suppressCount > 0 && this.bgSuppressLogits) {
      this.encodeOp(enc, this.pSuppressLogits, this.bgSuppressLogits, Math.ceil(this.suppressCount / 64));
    }
    this.encodeOp(enc, this.pArgmax1, this.bgArgmax1, 128);
    this.encodeOp(enc, this.pArgmax2, this.bgArgmax2, 1);
    enc.copyBufferToBuffer(this.argmaxOutBuf, 0, readBuf, 0, 4);
    dev.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    try {
      if (this.unloading || this.argmaxReadBuf !== readBuf) {
        throw new Error('KLM WebGPU engine unloaded during readback');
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
    const suppressIds =
      req.suppressTokenIds && req.suppressTokenIds.length > 0
        ? req.suppressTokenIds
        : this.manifest.suppressedTokenIds;
    const manifestSuppress = this.manifest.suppressedTokenIds ?? [];
    const usingManifestSuppress =
      !req.suppressTokenIds ||
      req.suppressTokenIds.length === 0 ||
      (req.suppressTokenIds.length === manifestSuppress.length &&
        req.suppressTokenIds.every((id, idx) => id === manifestSuppress[idx]));

    let finishReason: GenerationResult['finishReason'] = 'length';
    let rawText = '';
    let emittedRaw = '';
    let emittedClean = '';
    let docStart = 0;

    try {
      await this.ensureKvCacheCapacity(maxTotal);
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
      const randomFn =
        req.seed != null && Number.isFinite(req.seed)
          ? createSeededRandom(req.seed)
          : Math.random;

      for (let step = 0; step < maxNew && !this.aborted && finishReason !== 'abort'; step++) {
        let nextId: number;
        const hasRepPenalty = (req.repetitionPenalty ?? 1.0) > 1.0;
        const isGreedy =
          req.doSample === false || req.temperature <= 0 || !Number.isFinite(req.temperature);
        if (isGreedy && !hasRepPenalty && usingManifestSuppress) {
          nextId = await this.readArgmaxTokenId(true);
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
        generatedIds.length /
        Math.max(0.001, (totalMs - Math.max(0, ttftMs)) / 1000 || totalMs / 1000);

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
    this.kvCacheCapacity = 0;

    for (const b of this.blocks) {
      b.mixerNorm.destroy();
      b.ffnNorm.destroy();
      b.ffnGate.destroy();
      b.ffnUp.destroy();
      b.ffnDown.destroy();
      b.qProj.destroy();
      b.kProj.destroy();
      b.vProj.destroy();
      b.oProj.destroy();
      if (b.isAttention) {
        b.gateProj.destroy();
        b.qNorm.destroy();
        b.kNorm.destroy();
        b.valueMix.destroy();
        b.kCache.destroy();
        b.vCache.destroy();
        b.uAttnStep.destroy();
      } else {
        b.bProj.destroy();
        b.wProj.destroy();
        b.f0Proj.destroy();
        b.f1Proj.destroy();
        b.g0Proj.destroy();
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
      this.qAttnBuf,
      this.kAttnBuf,
      this.vAttnBuf,
      this.vFirstBuf,
      this.qVecBuf,
      this.attnOutBuf,
      this.attnGateBuf,
      this.gdnQBuf,
      this.gdnKBuf,
      this.gdnVBuf,
      this.gdnQConvBuf,
      this.gdnKConvBuf,
      this.gdnVConvBuf,
      this.gdnBBuf,
      this.gdnWBuf,
      this.gdnF0Buf,
      this.gdnFBuf,
      this.gdnGBuf,
      this.gdnG0Buf,
      this.gdnGateBuf,
      this.gdnOBuf,
      this.ffnGateBuf,
      this.ffnUpBuf,
      this.ffnActBuf,
      this.ffnDownBuf,
      this.logitsBuf,
      this.argmaxCandBuf,
      this.argmaxOutBuf,
      this.argmaxReadBuf,
      this.logitsReadBuf,
      this.suppressIdsBuf,
      this.gdnStepUniformBuf,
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
    this.qAttnBuf = null;
    this.kAttnBuf = null;
    this.vAttnBuf = null;
    this.vFirstBuf = null;
    this.qVecBuf = null;
    this.attnOutBuf = null;
    this.attnGateBuf = null;
    this.gdnQBuf = null;
    this.gdnKBuf = null;
    this.gdnVBuf = null;
    this.gdnQConvBuf = null;
    this.gdnKConvBuf = null;
    this.gdnVConvBuf = null;
    this.gdnBBuf = null;
    this.gdnWBuf = null;
    this.gdnF0Buf = null;
    this.gdnFBuf = null;
    this.gdnGBuf = null;
    this.gdnG0Buf = null;
    this.gdnGateBuf = null;
    this.gdnOBuf = null;
    this.ffnGateBuf = null;
    this.ffnUpBuf = null;
    this.ffnActBuf = null;
    this.ffnDownBuf = null;
    this.logitsBuf = null;
    this.argmaxCandBuf = null;
    this.argmaxOutBuf = null;
    this.argmaxReadBuf = null;
    this.logitsReadBuf = null;
    this.suppressIdsBuf = null;
    this.gdnStepUniformBuf = null;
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
