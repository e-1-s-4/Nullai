# Null AI — Inference Runtime & Model Specifications (`Gate G1 / G2`)

## 1. Supported Models (Exact Pinned Commits)

### 1.1 `opencerebral/Boris-2-Think` (`boris-2-think`)
- **Commit:** `4342d623a1c00fa62fbe86ced96cf384c2b4c876` (Apache-2.0)
- **Role:** 144M-parameter ChatML instruct & `<think>...</think>` reasoning model (`isReasoningModel: true`, `supportsChatML: true`).
- **Files (`580,996,179` bytes total):**
  - `model.safetensors`: `578,671,072` B (`cef4c0e17e5d5d3aca1db7498992887984cab4e366a757509d1ea8bdeb088a4f`)
  - `tokenizer.json`: `2,323,682` B (`161294df90a5bc7449ca9e040bfa1928f5f6a8b4021bf6f042efeada5fc3591b`)
  - `config.json`: `828` B (`2f5a564dfc962d84e0eba44e2cd39858d5723d1037406df0be7ed09f4b626211`)
  - `tokenizer_config.json`: `382` B (`28d766252487e4967c7516480d5b815e8d36aecf6fede2bc27e8edf4a38529a3`)
  - `generation_config.json`: `215` B (`de921794d98098a8dfc912c654c73ad57d7f63ec701e847c2be1e8d5f2433eba`)
- **Default Preset (HF Model Card):** `doSample = false`, `temperature = 0`, `top_p = 1.0`, `top_k = 0`, `repetition_penalty = 1.0`, `max_new_tokens = 200`, `promptMode = 'qa'`, `reasoningEnabled = true`, stop string `['<|im_end|>']`.
- **Optional `generation_config.json` Preset:** `doSample = true`, `temperature = 0.7`, `top_p = 0.9`, `repetition_penalty = 1.1`, `max_new_tokens = 512`.

### 1.2 `opencerebral/Boris-2` (`boris-2`)
- **Commit:** `118661fe24f6234eaaad7b71324cfb146de46764` (Apache-2.0)
- **Role:** 144M-parameter pretrained base continuation model (`isReasoningModel: false`, `supportsChatML: false`).
- **Files (`580,995,964` bytes total):**
  - `model.safetensors`: `578,671,072` B (`69204cf88e2fb1eb004b72f9c6d2dbbc9371d0cf674b0f0890361f8e47d4e4d6`)
  - `tokenizer.json`: `2,323,682` B (`161294df90a5bc7449ca9e040bfa1928f5f6a8b4021bf6f042efeada5fc3591b`)
  - `config.json`: `828` B (`2f5a564dfc962d84e0eba44e2cd39858d5723d1037406df0be7ed09f4b626211`)
  - `tokenizer_config.json`: `194` B (`b02ba3e9c9b655866177c6d4afc15ade0c5d72e02dff585d05988bae8e45995d`)
  - `generation_config.json`: `188` B (`0145b8e6bc5cb4af40c0fbafffcb232b1e4929775bc2aa43e660e15fd6c99701`)
- **Default Preset (HF Model Card):** `doSample = false`, `temperature = 0`, `top_p = 1.0`, `top_k = 0`, `repetition_penalty = 1.0`, `max_new_tokens = 40`, `promptMode = 'completion'`, `reasoningEnabled = false`, stop strings `['<|endoftext|>', '<|im_end|>']`.
- **Optional `generation_config.json` Preset:** `doSample = true`, `temperature = 0.8`, `top_p = 0.95`, `repetition_penalty = 1.0`, `max_new_tokens = 128`.

### 1.3 `MinimaLabs/KLM-1.6` (`klm-1.6`)
- **Commit:** `8fabc98abe194f7450cf19ed743caa7e85a4e5b0` (Apache-2.0)
- **Role:** 99M-parameter hybrid pretrained base continuation model (`isReasoningModel: false`, `supportsChatML: false`, `supportsThinkingTokens: false`).
- **Files (`396,370,780` bytes total):**
  - `model.safetensors`: `396,104,400` B (`a30da057d1eae14194260474215630686f50e63b714b68833854bd6a46edf4be`)
  - `tokenizer.json`: `264,391` B (`ae751ad0bb6c5ace7056bddc8ed00246cf7477583f0ac6b8217fb5f61deac91a`)
  - `config.json`: `773` B (`b656237949276aa56ff7ad6a8902e4037175e52740704d4b02ee839204aa229e`)
  - `tokenizer_config.json`: `418` B (`e95f28f8dd89a2a1fc6efe32546d69666459ab4059b67cc9acbd98a0285574c3`)
  - `generation_config.json`: `798` B (`71a90d83fef081008ff991785f58c4ced3d0eadefdc88986495f94d5885bf2e2`)
- **HF Preset (Model Card & `generation_config.json`):** `doSample = true`, `temperature = 0.7`, `top_p = 0.9`, `top_k = 0`, `repetition_penalty = 1.0`, `max_new_tokens = 200`, `promptMode = 'completion'`, `reasoningEnabled = false`, suppressed token IDs `[0, 1, 4100..4159]`, stop strings `['<eos>', '<|im_end|>']`.

---

## 2. Model Architectures

### 2.1 `boris2` (`Boris-2` & `Boris-2-Think`)
- `31` layers, `H=512`, `intermediate=1664`, `8` attention heads (`head_dim=64`), `vocab=32768` (tied `lm_head`), `max_position_embeddings=2048`, `eos_resets_context=true`, `rmsNormEps=1e-5`, `ropeTheta=10000`.
- **Causal `canon` 3-tap QKV conv:** Fused QKV depthwise convolution across `[t, t-1, t-2]` masked at document boundaries (`2 * 1536 * 4` bytes/layer state ring buffer).
- **`Boris2NGram` before layer 2:** Exact 64-bit `BigInt` binary search over sorted bigram (`210,938`) and trigram (`23,437`) index tables (`F32[234376, 64] -> proj[512, 64]`).

### 2.2 `klm` (`KLM-1.6`)
- `24` hybrid layers (`H=512`, `intermediate=1408`, `vocab=4160` with `4100` active tokens, tied `lm_head`, `max_position_embeddings=2048`, `rmsNormEps=1e-6`, `gdnNormEps=1e-5`, `eos_resets_context=true`):
  - **18 Gated DeltaNet-2 layers (`l % 4 !== 3`):** `4` heads (`head_dim=128`), causal 4-tap depthwise conv1d over concatenated Q|K|V + SiLU, L2-normalized Q/K, softplus + decay gate (`decayFloor=-20.0`), rank-1 delta state update `S[h, i, j]`, and **zero-centered gated RMSNorm (`g1Bias[idx]`)** scaled by `(1 + g1Bias[idx])` across all `512` channels (`WGSL_GDN_ONORM` indexes `g1Bias[idx]`).
  - **6 GQA layers (`l % 4 === 3`):** `8` Q heads / `4` KV heads (`head_dim=64`), RoPE (`theta=10000`), causal SDPA KV cache.
  - **AttnRes + N-gram memory:** Depth-wise attention residuals (`attn_res_q` / `attn_res_k`) over prior layer states plus bigram (`125,000`) and trigram (`38,000`) `dim=32` residual memory.

---

## 3. Runtime Safety, Integrity & Sampling Guards
- **Bounds & Cleanup:** `boris2-*` and `klm-*` validate `tokenId >= 0 && tokenId < vocabSize`, guard against post-unload buffer reads, and wrap WebGPU `mapAsync` reads in `try/finally` `unmap()`.
- **Numeric Safety & Deterministic Seed (`lib/inference/sampling.ts`):** `argmaxLogits` and `sampleFromLogits` ignore non-finite logits (`NaN`, `±Infinity`), enforce `suppressedTokenIds`, apply repetition penalty, `topK` pre-filtering prior to `topP` nucleus cutoff (`p > 0`), handle greedy (`doSample === false || temperature <= 0`), and support Mulberry32 `createSeededRandom(seed)`.
- **Single-Threaded WASM (`wasm-gemv.ts`):** Emits `f32x4` SIMD kernels (`gemv_f32`, `gemm_f32`, `attn_qk_f32`, `attn_v_acc_f32`, `argmax_f32`) with automatic scalar fallback so no `COOP/COEP` headers are needed.
