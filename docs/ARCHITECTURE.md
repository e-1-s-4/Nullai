# Null AI Architecture

## 1. High-Level Topology
```
Main Thread (React 19 + Zustand + IndexedDB)
  ├── components/ChatWorkspace.tsx     (Streaming chat UI, Compare, Swarm, Quick Tools, Continue)
  ├── components/MessageItem.tsx       (Memoized tree node rendering, <think> drawer, branches, Continue)
  ├── components/SettingsModal.tsx     (Per-model HF preset provenance, backend switcher, decoding controls, Local vs Network tools, storage wipe)
  ├── lib/chat/db.ts                   (IndexedDB schema v4, preferredBackend, non-destructive migrations, crash recovery)
  ├── lib/chat/tree.ts                 (Immutable branch tree, edit/regenerate siblings)
  ├── lib/chat/prompt.ts               (ChatML + /think|/no_think directives, base Continuation / Q&A wrapper, buildContinuePrompt)
  ├── lib/chat/stream-parser.ts        (Incremental <think> / Final answer parser)
  ├── lib/chat/search.ts               (MiniSearch full-text index across titles, prompts, answers)
  ├── lib/tools/*                      (Local Calculator/Clock, multi-</think> tool-parser + opt-in CORS Web/Weather + SSRF guard)
  └── lib/inference/client.ts          (Typed RPC wrapper over Dedicated Worker)
         │
         ▼ (postMessage / Transferable)
Dedicated Web Worker (workers/inference.worker.ts)
  ├── navigator.locks ('null-ai-model-runtime-lock', 'null-ai-opfs-download-*') -> multi-tab safety
  ├── lib/inference/downloader.ts      (Strict HTTP 206 Range resume + OPFS write guard + hash-wasm SHA-256)
  ├── lib/inference/opfs-storage.ts    (OPFS random-access slice source)
  ├── lib/inference/safetensors.ts     (Validated header parser + tensor slicing)
  ├── lib/inference/tokenizer.ts       (ByteLevel BPE & KLM regex BPE tokenizer)
  ├── lib/inference/sampling.ts        (Greedy, top-k, top-p p>0, repetition penalty, Mulberry32 seed)
  ├── lib/inference/boris2-webgpu.ts   (Boris-2 / Boris-2-Think WebGPU F32 WGSL engine + Swarm batching)
  ├── lib/inference/boris2-cpu.ts      (Boris-2 / Boris-2-Think WASM-resident F32 SIMD engine + Swarm batching)
  ├── lib/inference/klm-webgpu.ts      (KLM 1.6 / KLM 1.6 Chat Hybrid GDN-2 + GQA + AttnRes WebGPU F32 engine + Swarm batching)
  └── lib/inference/klm-cpu.ts         (KLM 1.6 / KLM 1.6 Chat Hybrid GDN-2 + GQA + AttnRes WASM-resident F32 SIMD engine + Swarm batching)
```

## 2. Model Manifests & OPFS Layout (`lib/model/manifest.ts`)
- `MODEL_MANIFESTS` pins four Apache-2.0 models:
  - `boris-2-think`: `opencerebral/Boris-2-Think` (`4342d623a1c00fa62fbe86ced96cf384c2b4c876`, `580,996,179` B)
  - `boris-2`: `opencerebral/Boris-2` (`118661fe24f6234eaaad7b71324cfb146de46764`, `580,995,964` B)
  - `klm-1.6`: `MinimaLabs/KLM-1.6` (`8fabc98abe194f7450cf19ed743caa7e85a4e5b0`, `396,370,780` B)
  - `klm-1.6-chat`: `MinimaLabs/KLM-1.6-Chat` (`8fb7672abf4334913d92627c1bd2b568e0c7e5c1`, `396,372,620` B)
- Each manifest encodes `architecture` (including optional YaRN scaling factors), `recommendedSettings` (with per-field `provenance`: `generation_config | model_card | app_default`, plus `generationConfigDefaults`), `limitations`, `isReasoningModel`, `supportsChatML`, `supportsThinkingTokens`, `suppressedTokenIds`, `stopTokenIds`, and exact byte lengths + SHA-256 digests for all 5 HF files (`model.safetensors`, `tokenizer.json`, `config.json`, `tokenizer_config.json`, `generation_config.json`).
- Files are stored in OPFS under `null-ai/models/<modelId>/<commit>/`:
  - Downloads write to `<filename>.partial` under a per-model `navigator.locks` lock (`null-ai-opfs-download-<modelId>`), enforce HTTP `Range: bytes=<offset>-` and strict `206 Content-Range` offset validation, verify `access.write(...)` byte counts against OPFS quota failures, and check `actualSize === spec.sizeBytes` before truncating.
  - Completed files are hashed via streaming `hash-wasm` SHA-256 and recorded in `manifest-verified.json` (lazily invalidated on size/digest mismatch before inference load).

## 3. Inference Backends, Live Switching & KV Cache
- **Backend Selector (`SettingsModal.tsx` + `app-store.ts` `switchBackend()`):**
  - Persists `preferredBackend: 'auto' | 'webgpu' | 'wasm-cpu'` in IndexedDB (`settings`). When both WebGPU and CPU/WASM SIMD are available on the active model, changing the selector immediately reloads cached weights onto the requested backend inside `inference.worker.ts`.
  - WebGPU requires `maxStorageBufferBindingSize >= 64 MiB` for `Boris-2` / `Boris-2-Think` (`>= 8.5 MiB` for `KLM 1.6` / `KLM 1.6 Chat`); unsupported devices automatically fall back to CPU / WASM SIMD in `'auto'` mode or disable the `WebGPU` button with an explanation.
- **Boris-2 / Boris-2-Think (`boris2-webgpu.ts` / `boris2-cpu.ts`):**
  - 31 dense layers, `H=512`, `head_dim=64`, `canon` 3-tap causal QKV depthwise conv (2-slot `qkvHist` ring buffer per layer), and `Boris2NGram` sorted `int64` bigram/trigram lookup before layer 2.
  - Greedy (`!req.doSample || req.temperature <= 0`) uses zero-copy `wasm.argmax(logitsPtr, ...)` (`NaN`/`Infinity` safe) on WASM/CPU and a 2-stage GPU reduction (`4`-byte readback) on WebGPU; sampling applies top-k, top-p (`p > 0`), repetition penalty, and optional Mulberry32 `seed`.
- **KLM 1.6 / KLM 1.6 Chat (`klm-webgpu.ts` / `klm-cpu.ts`):**
  - 24 hybrid layers (`18` Gated DeltaNet-2 linear recurrent layers with 4-tap conv1d state + `4 x 128 x 128` delta memory `S`, plus `6` GQA attention layers at `(l % 4 === 3)` with 8 Q / 4 KV heads).
  - Attention Residuals (`AttnRes`) across layers, `4160` vocab (`[0, 1]` and `[4100..4159]` masked via `suppressedTokenIds`), bigram/trigram memory, and YaRN `16x` 32K RoPE on `KLM 1.6 Chat`.
  - On-GPU buffers and `mapAsync` reads are guarded by `unloading` flags and `try/finally` unmap cleanup.
- **CPU WASM SIMD & WebGPU Performance (`wasm-gemv.ts`, `*-cpu.ts`, `*-webgpu.ts`):**
  - WASM emits `f32x4` SIMD kernels (`gemv_f32` 4-row + 2x K-unrolled, L2-tiled `gemm_f32`, `attn_qk_f32`, `attn_v_acc_f32`, `rmsnorm_f32`, `vec_add_f32`, `vec_add3_f32`, `swiglu_f32`, `mul_sigmoid_f32`, `softmax_f32`, `gdn_recurrence_f32`, `attn_res_mix_f32`, `argmax_f32`), with WASM-resident decode buffers, concatenated weights, and batched Swarm GEMM steps (`forwardSwarmStepBatchBoris2` / `forwardSwarmStepBatchKlm`).
  - WebGPU engines use 4-row `vec4<f32>` `WGSL_MATVEC`, 4-step unrolled attention/GDN/AttnRes loops, fused `swiglu_packed` + concatenated projection buffers (`GPUBufferBinding` slices), pre-allocated host uniform/scratch arrays, and single `beginComputePass()` submission per step/Swarm batch.

## 4. IndexedDB Schema v4, Branching & Crash Recovery (`lib/chat/db.ts`)
- `conversations` store: metadata, `activeNodeId`, `pinned`, `branchSelections`.
- `nodes` store: immutable tree nodes including optional `toolSteps`, `agentSwarm`, `compareBranches`, and `metadata` (recording `doSample`, `topK`, `seed`, `maxNewTokens`, etc., validated strictly by `zod` in `lib/chat/export-import.ts`).
- `settings` store (`DB_VERSION = 4`): stores user preferences (including `preferredBackend`) alongside `modelConfigs: Record<ModelId, ModelGenerationConfig>` (`doSample`, `temperature`, `topP`, `topK`, `repetitionPenalty`, `maxNewTokens`, `seed`, `promptMode`, `reasoningEnabled`) so switching between all 4 models preserves custom overrides cleanly without cross-model leakage.
- Non-destructive `v1 -> v2 -> v3 -> v4` migration preserves existing conversations, nodes, and legacy flat settings.
- Boot-time recovery marks any `status === 'streaming'` node as `'interrupted'`, enabling one-click **Continue** resumption (`buildContinuePrompt`).

## 5. Offline PWA & Service Worker (`public/sw.js`)
- Cache name `null-ai-shell-v11` precaches `/`, `/diagnostics/`, `/about/`, `/404.html`, `/manifest.json`, icons, and `/fixtures/*` (PyTorch FP32 reference bundles and `.bin` logits for `Boris-2-Think`, `Boris-2`, and `KLM 1.6`; `KLM 1.6 Chat` executes native browser ChatML & cache equivalence self-checks in `/diagnostics/`) relative to `self.location.pathname` base path (`/` or `/Nullai/`).
- `next.config.ts` propagates `env: { NEXT_PUBLIC_BASE_PATH: basePath }` so client `withBasePath()` fetches (`/sw.js`, `/fixtures/*`) match GitHub Pages `/Nullai/` builds even when only `GITHUB_PAGES=true` is set.
- Never intercepts cross-origin requests (Hugging Face weights or opt-in tool APIs) or HTTP `Range` requests.

## 6. Static Deployment Guide
```bash
npm run build           # Root deployment -> ./out
npm run build:gh-pages  # GitHub Pages (/Nullai base path) -> ./out
npm start               # Local verification via scripts/serve-static.mjs
```
Deploy `./out` to Cloudflare Pages, Netlify (`public/_headers` enforces HTTP CSP + `frame-ancestors 'none'`, `X-Frame-Options`, `Referrer-Policy`, `X-Content-Type-Options`, and `application/wasm`), or GitHub Pages via `.github/workflows/static.yml` (Node 22 + `npm ci` + `npm run lint` + `npx tsc --noEmit` + `npm test` + `npm run build`; `<meta http-equiv="Content-Security-Policy">` in `app/layout.tsx` enforces CSP on GitHub Pages where `_headers` is ignored).
