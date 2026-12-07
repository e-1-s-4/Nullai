# Null AI Architecture

## 1. High-Level Topology
```
Main Thread (React 19 + Zustand + IndexedDB)
  ├── components/ChatWorkspace.tsx     (Streaming chat UI, Compare, Swarm, Quick Tools, Continue)
  ├── components/MessageItem.tsx       (Memoized tree node rendering, <think> drawer, branches, Continue)
  ├── components/SettingsModal.tsx     (Per-model HF preset provenance, decoding controls, Local vs Network tools, storage wipe)
  ├── lib/chat/db.ts                   (IndexedDB schema v4, non-destructive migrations, crash recovery)
  ├── lib/chat/tree.ts                 (Immutable branch tree, edit/regenerate siblings)
  ├── lib/chat/prompt.ts               (ChatML, base Continuation / Q&A wrapper, buildContinuePrompt)
  ├── lib/chat/stream-parser.ts        (Incremental <think> / Final answer parser)
  ├── lib/chat/search.ts               (MiniSearch full-text index across titles, prompts, answers)
  ├── lib/tools/*                      (Local Calculator/Clock + opt-in CORS Web/Weather + SSRF guard)
  └── lib/inference/client.ts          (Typed RPC wrapper over Dedicated Worker)
         │
         ▼ (postMessage / Transferable)
Dedicated Web Worker (workers/inference.worker.ts)
  ├── navigator.locks ('null-ai-model-runtime-lock', 'null-ai-opfs-download-*') -> multi-tab safety
  ├── lib/inference/downloader.ts      (Strict HTTP 206 Range resume + OPFS write guard + hash-wasm SHA-256)
  ├── lib/inference/opfs-storage.ts    (OPFS random-access slice source)
  ├── lib/inference/safetensors.ts     (Validated header parser + tensor slicing)
  ├── lib/inference/tokenizer.ts       (ByteLevel BPE tokenizer for Boris-2 & KLM 1.6)
  ├── lib/inference/sampling.ts        (Greedy, top-k, top-p p>0, repetition penalty, Mulberry32 seed)
  ├── lib/inference/boris2-webgpu.ts   (Boris-2 / Boris-2-Think WebGPU F32 WGSL engine)
  ├── lib/inference/boris2-cpu.ts      (Boris-2 / Boris-2-Think WASM F32 SIMD engine)
  ├── lib/inference/klm-webgpu.ts      (KLM 1.6 Hybrid GDN-2 + GQA + AttnRes WebGPU F32 engine)
  └── lib/inference/klm-cpu.ts         (KLM 1.6 Hybrid GDN-2 + GQA + AttnRes WASM F32 engine)
```

## 2. Model Manifests & OPFS Layout (`lib/model/manifest.ts`)
- `MODEL_MANIFESTS` pins exactly three Apache-2.0 models:
  - `boris-2-think`: `opencerebral/Boris-2-Think` (`4342d623a1c00fa62fbe86ced96cf384c2b4c876`, `580,996,179` B)
  - `boris-2`: `opencerebral/Boris-2` (`118661fe24f6234eaaad7b71324cfb146de46764`, `580,995,964` B)
  - `klm-1.6`: `MinimaLabs/KLM-1.6` (`8fabc98abe194f7450cf19ed743caa7e85a4e5b0`, `396,370,780` B)
- Each manifest encodes `architecture`, `recommendedSettings` (with per-field `provenance`: `generation_config | model_card | app_default`, plus `generationConfigDefaults`), `limitations`, `isReasoningModel`, `supportsChatML`, `suppressedTokenIds`, and exact byte lengths + SHA-256 digests for all 5 HF files (`model.safetensors`, `tokenizer.json`, `config.json`, `tokenizer_config.json`, `generation_config.json`).
- Files are stored in OPFS under `null-ai/models/<modelId>/<commit>/`:
  - Downloads write to `<filename>.partial` under a per-model `navigator.locks` lock (`null-ai-opfs-download-<modelId>`), enforce HTTP `Range: bytes=<offset>-` and strict `206 Content-Range` offset validation, verify `access.write(...)` byte counts against OPFS quota failures, and check `actualSize === spec.sizeBytes` before truncating.
  - Completed files are hashed via streaming `hash-wasm` SHA-256 and recorded in `manifest-verified.json` (lazily invalidated on size/digest mismatch before inference load).

## 3. Inference Backends & KV Cache
- **Boris-2 / Boris-2-Think (`boris2-webgpu.ts` / `boris2-cpu.ts`):**
  - 31 dense layers, `H=512`, `head_dim=64`, `canon` 3-tap causal QKV depthwise conv (2-slot `qkvHist` ring buffer per layer), and `Boris2NGram` sorted `int64` bigram/trigram lookup before layer 2.
  - Greedy (`!req.doSample || req.temperature <= 0`) uses `argmaxLogits` (`NaN`/`Infinity` safe) on CPU/fallback and a 2-stage GPU reduction on WebGPU; sampling applies top-k, top-p (`p > 0`), repetition penalty, and optional Mulberry32 `seed`.
- **KLM 1.6 (`klm-webgpu.ts` / `klm-cpu.ts`):**
  - 24 hybrid layers (`18` Gated DeltaNet-2 linear recurrent layers with 4-tap conv1d state + `4 x 128 x 128` delta memory `S`, plus `6` GQA attention layers at `(l % 4 === 3)` with 8 Q / 4 KV heads).
  - Attention Residuals (`AttnRes`) across layers, `4160` vocab (`[0, 1]` and `[4100..4159]` masked via `suppressedTokenIds`), and bigram/trigram memory.
  - On-GPU buffers and `mapAsync` reads are guarded by `unloading` flags and `try/finally` unmap cleanup.
- **WASM SIMD Kernels (`lib/inference/wasm-gemv.ts`):**
  - Emits WebAssembly `f32x4` SIMD `gemv_f32`, batched `gemm_f32`, attention dot/accumulate helpers, and `argmax_f32`, with scalar WASM 1.0 fallback.

## 4. IndexedDB Schema v4, Branching & Crash Recovery (`lib/chat/db.ts`)
- `conversations` store: metadata, `activeNodeId`, `pinned`, `branchSelections`.
- `nodes` store: immutable tree nodes including optional `toolSteps`, `agentSwarm`, `compareBranches`, and `metadata` (recording `doSample`, `topK`, `seed`, `maxNewTokens`, etc., validated strictly by `zod` in `lib/chat/export-import.ts`).
- `settings` store (`DB_VERSION = 4`): stores user preferences alongside `modelConfigs: Record<ModelId, ModelGenerationConfig>` (`doSample`, `temperature`, `topP`, `topK`, `repetitionPenalty`, `maxNewTokens`, `seed`, `promptMode`, `reasoningEnabled`) so switching between `Boris-2-Think`, `Boris-2`, and `KLM 1.6` preserves custom overrides cleanly without cross-model leakage.
- Non-destructive `v1 -> v2 -> v3 -> v4` migration preserves existing conversations, nodes, and legacy flat settings.
- Boot-time recovery marks any `status === 'streaming'` node as `'interrupted'`, enabling one-click **Continue** resumption (`buildContinuePrompt`).

## 5. Offline PWA & Service Worker (`public/sw.js`)
- Cache name `null-ai-shell-v9` precaches `/`, `/diagnostics/`, `/about/`, `/404.html`, `/manifest.json`, icons, and `/fixtures/*` (all 3 models' PyTorch FP32 reference bundles and `.bin` logits) relative to `self.location.pathname` base path (`/` or `/Nullai/`).
- `next.config.ts` propagates `env: { NEXT_PUBLIC_BASE_PATH: basePath }` so client `withBasePath()` fetches (`/sw.js`, `/fixtures/*`) match GitHub Pages `/Nullai/` builds even when only `GITHUB_PAGES=true` is set.
- Never intercepts cross-origin requests (Hugging Face weights or opt-in tool APIs) or HTTP `Range` requests.

## 6. Static Deployment Guide
```bash
npm run build           # Root deployment -> ./out
npm run build:gh-pages  # GitHub Pages (/Nullai base path) -> ./out
npm start               # Local verification via scripts/serve-static.mjs
```
Deploy `./out` to Cloudflare Pages, Netlify (`public/_headers` enforces strict CSP and `application/wasm`), or GitHub Pages via `.github/workflows/static.yml` (Node 22 + `npm ci` + `npm run lint` + `npx tsc --noEmit` + `npm test` + `npm run build`).
