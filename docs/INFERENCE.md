# Null AI — Inference Runtime & Model Research (`Gate G1 / G2`)

## 1. Inspected Model Specification (`opencerebral/Boris-2-Think`)

- **Pinned Repository:** `opencerebral/Boris-2-Think`
- **Pinned Commit:** `4342d623a1c00fa62fbe86ced96cf384c2b4c876`
- **License:** Apache 2.0
- **Files Pinned in `lib/model/manifest.ts`:**
  - `model.safetensors`: `578,671,072` bytes (~578.7 MB / 551.86 MiB), SHA-256 `cef4c0e17e5d5d3aca1db7498992887984cab4e366a757509d1ea8bdeb088a4f`
  - `tokenizer.json`: `2,323,682` bytes (~2.32 MB), SHA-256 `161294df90a5bc7449ca9e040bfa1928f5f6a8b4021bf6f042efeada5fc3591b`
  - `config.json`: `828` bytes, SHA-256 `2f5a564dfc962d84e0eba44e2cd39858d5723d1037406df0be7ed09f4b626211`
  - `tokenizer_config.json`: `382` bytes, SHA-256 `28d766252487e4967c7516480d5b815e8d36aecf6fede2bc27e8edf4a38529a3`
  - `generation_config.json`: `215` bytes, SHA-256 `de921794d98098a8dfc912c654c73ad57d7f63ec701e847c2be1e8d5f2433eba`
- **Total Download Size:** `580,996,179` bytes (~581.0 MB / 554.08 MiB).

### Verified Architecture (`configuration_boris2.py`, `modeling_boris2.py`, `model.safetensors`)
- `model_type`: `boris2` (`Boris2ForCausalLM`), 144M parameters, native `F32` (plus 4 `I64` n-gram index buffers).
- **Dimensions:** `vocab_size = 32768`, `hidden_size = 512`, `intermediate_size = 1664`, `num_hidden_layers = 31`, `num_attention_heads = 8`, `num_key_value_heads = 8` (`head_dim = 64`), `max_position_embeddings = 2048`.
- **Tied Embeddings:** `tie_word_embeddings = true`. `lm_head.weight` is tied to `model.embed_tokens.weight` (`[32768, 512]` F32 = `67,108,864` bytes = `64.0 MiB`).
- **Norm & MLP:** Pre-norm `RMSNorm` (`eps = 1e-5`), SwiGLU (`gate_up_proj` `[3328, 512]`, `down_proj` `[512, 1664]`), all projections without bias, FP32 residual stream.
- **RoPE:** `rope_theta = 10000.0`, rotate-half layout (`[a * cos - b * sin, a * sin + b * cos]`). Positions reset to `0` at index `0` and after `eos_token_id = 0` (`eos_resets_context = true`).
- **Custom Op 1 — `canon` (Causal 3-tap Depthwise Convolution over Q|K|V):**
  - Each layer stores `self_attn.canon` (`F32[1536, 3]`).
  - `qkv = raw + raw * canon[:, 0] + shift1(raw) * m1 * canon[:, 1] + shift2(raw) * m2 * canon[:, 2]`, masked at document boundaries (`m1`, `m2`).
  - Because it is strictly causal over 3 steps, KV-cached autoregressive decoding only needs a 2-slot ring buffer of `qkv_raw` per layer (`2 * 1536 * 4 = 12,288` bytes/layer = `372 KB` total).
- **Custom Op 2 — `Boris2NGram` (Injected before Layer 2):**
  - The 4 `I64` tensors in `model.safetensors` are `model.ngram.bigram_keys` (`[210938]`), `model.ngram.bigram_rows` (`[210938]`), `model.ngram.trigram_keys` (`[23437]`), and `model.ngram.trigram_rows` (`[23437]`).
  - Keys are sorted `int64` encodings: bigram `i1 * 32768 + i0`, trigram `(i2 * 32768 + i1) * 32768 + i0` (up to `2^45`, requiring 64-bit `BigInt` comparison).
  - Exact `searchsorted` lookup selects a row in `model.ngram.table` (`F32[234376, 64]`, trigram wins over bigram, miss -> OOV row `0`), projects via `model.ngram.proj` (`F32[512, 64]`), and adds to `h` before layer `2`.
- **Tokenizer & Chat Template:**
  - ByteLevel BPE (`add_prefix_space = false`, `use_regex = true`, `32768` vocab, `32511` array-pair merges).
  - Only `<|endoftext|>` (ID `0`) is a special token. `<|im_start|>` and `<|im_end|>` are multi-token plain text strings, so `<|im_end|>` MUST be handled as a streaming stop string.
  - Template: `{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] | trim }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}`.
  - **Template injection mitigation:** User text and replayed answers containing `<|im_start|>`, `<|im_end|>`, or `<|endoftext|>` are neutralized by inserting a zero-width space (`<|\u200Bim_start|>`, etc.) before ChatML serialization.

## 2. Runtime Evaluation (Gate G1)

| Option | Verdict | Evidence / Technical Reason |
|---|---|---|
| 1. Existing runtime as-is (`Transformers.js`, `ORT Web GenAI`, `WebLLM`) | **Rejected** | `model_type: "boris2"` is custom PyTorch (`trust_remote_code`). None of these runtimes support `canon` 3-tap causal QKV convolution or `Boris2NGram` exact `int64` `searchsorted` lookup injected before layer 2. |
| 2. Remap weights to standard family (`Llama`, `GPT-2`, `GPT-NeoX`) | **Rejected** | Pure weight renaming/reshaping cannot express `canon` (`[1536, 3]` conv over fused QKV) or `Boris2NGram` (`234k x 64` bigram/trigram residual injection). Any approximation would break F32 parity. |
| 3. Custom ONNX export of original PyTorch model | **Rejected** | `opencerebral/Boris-2-Think` only hosts `model.safetensors` (`578.67 MB`). Exporting ONNX would require hosting custom 578+ MB ONNX artifacts outside the pinned Hugging Face repo (violating static-only + pinned HF `resolve/<commit>/` download rules), and `int64` `searchsorted` + boundary masks are poorly supported in ONNX WebGPU. |
| 4. Custom WebGPU (WGSL) + WASM/CPU runtime reading `model.safetensors` | **Selected** | Streams `model.safetensors` directly from Hugging Face into OPFS, verifies SHA-256 incrementally (`hash-wasm`), and runs native F32 on both WebGPU (WGSL compute shaders) and WASM/CPU (`gemv_f32` + `argmax_f32`) with KV cache. Every single tensor is ≤ 64 MiB, safely under WebGPU's 128 MiB default `maxStorageBufferBindingSize`. |

## 3. Memory & Precision Plan

- **Precision:** `float32` everywhere (weights, activations, KV cache, accumulation) as the default and sole runtime precision for exact reference parity.
- **Weight Memory Footprint:**
  - `embed_tokens` / `lm_head` (tied): `64.0 MiB`
  - 31 transformer layers: `~426.8 MiB` (`~13.77 MiB/layer`)
  - `ngram` buffers & table (`table` 57.2 MiB + `keys`/`rows` 3.6 MiB + `proj` 0.13 MiB): `~61.0 MiB`
  - KV Cache (at full `2048` context): `31 * 2 * 2048 * 512 * 4` bytes = `248.0 MiB` (`8 MiB/layer`, dynamically allocated up to `maxTotal` on CPU/WASM and `8 MiB/layer` on WebGPU).
  - Peak GPU VRAM estimate: `~770 MiB` (since `ngram` stays on CPU/host RAM and uploads a `2 KB` vector per token).
  - Peak WASM/CPU RAM estimate: `~620–850 MiB` (reading `model.safetensors` incrementally by tensor slice from OPFS `FileSystemSyncAccessHandle`, never loading the full 578.7 MB file as a single JS `ArrayBuffer`).

## 4. Hugging Face CORS, Redirects & Range Verification

Verified via `curl -sIL -r 0-7 -H "Origin: https://example.com" https://huggingface.co/opencerebral/Boris-2-Think/resolve/4342d623a1c00fa62fbe86ced96cf384c2b4c876/model.safetensors`:
- `huggingface.co` returns `HTTP/2 302` with `Access-Control-Allow-Origin: https://example.com` and redirects to `https://us.aws.cdn.hf.co/...` (also `*.hf.co` / `cas-server.xethub.hf.co`).
- CDN responds `HTTP/2 206 Partial Content` with `Accept-Ranges: bytes` and `Access-Control-Expose-Headers: *`, confirming resumable `Range` downloads work cross-origin without requiring `COEP`.
- Note: CDN does not emit `Cross-Origin-Resource-Policy: cross-origin` by default on all hops, so Null AI intentionally avoids `COEP: require-corp` and uses single-threaded WASM + WebGPU (see `docs/DECISIONS.md` D-003).

## 5. Multi-Turn Prior Assistant Replay Verification

Tested against Python FP32 reference on `"If Tom buys 4 more pencils, how many does he have now?"` following the pencil problem (`13`):
- Empty `<think>` replay (`<think>\n</think>\n\nFinal answer: 13`): `<think>\n3 boxes × 6 pencils = 18 pencils total. He gives away 5, leaving 13.\n</think>\n\nFinal answer: 13`
- Final-answer-only replay (`13`): `<think>\n3 boxes × 6 pencils = 18 pencils. He gives away 5, leaving 13.\n</think>\n\nFinal answer: 13`
Both reach the exact same answer (`13`), confirming the Section 9 default `<think>\n</think>\n\nFinal answer: {answer}` replay format.
