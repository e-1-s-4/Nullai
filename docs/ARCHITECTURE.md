# Null AI Architecture

## 1. High-Level Topology
```
Main Thread (React + Zustand + IndexedDB)
  ├── components/ChatWorkspace.tsx     (UI, streaming display, abort/edit/branch)
  ├── lib/chat/db.ts                   (IndexedDB schema v2, streaming->interrupted recovery)
  ├── lib/chat/tree.ts                 (Immutable branch tree, edit/regenerate siblings)
  ├── lib/chat/prompt.ts               (Single-turn default + opt-in N-message multi-turn builder)
  ├── lib/chat/stream-parser.ts        (Incremental <think> / Final answer parser)
  ├── lib/chat/search.ts               (MiniSearch full-text index across titles, prompts, answers)
  └── lib/inference/client.ts          (Typed RPC wrapper over Dedicated Worker)
         │
         ▼ (postMessage / Transferable)
Dedicated Web Worker (workers/inference.worker.ts)
  ├── navigator.locks ('null-ai-model-runtime-lock') -> multi-tab duplicate protection
  ├── lib/inference/downloader.ts      (HTTP Range resume + hash-wasm streaming SHA-256)
  ├── lib/inference/opfs-storage.ts    (OPFS random-access slice source)
  ├── lib/inference/safetensors.ts     (Zero-overhead header parser + tensor slicing)
  ├── lib/inference/tokenizer.ts       (ByteLevel BPE exact parity with HF AutoTokenizer)
  ├── lib/inference/boris2-webgpu.ts   (Primary WebGPU F32 WGSL engine)
  └── lib/inference/boris2-cpu.ts      (Fallback WASM SIMD F32 engine + batched GEMM)
```

## 2. Model Manifest & Storage Layout
- `lib/model/manifest.ts` defines `BORIS2_THINK_MANIFEST` as the single source of truth for:
  - Repo (`opencerebral/Boris-2-Think`) & pinned commit (`4342d623a1c00fa62fbe86ced96cf384c2b4c876`)
  - Exact byte lengths and SHA-256 hashes for all 5 model files (`580,995,829` bytes total)
  - ChatML template (`<|im_start|>system/user/assistant`), stop strings (`["<|im_end|>"]`), `eosTokenId: 0`, and context length (`2048`)
- Files are downloaded into OPFS under `null-ai/models/boris-2-think/<commit>/`:
  - Partial chunks write to `<filename>.part` with HTTP `Range: bytes=<offset>-` resume.
  - Every completed file is hashed via streaming `hash-wasm` SHA-256 and only atomically finalized (and recorded in `manifest-verified.json`) once hashes and sizes match.
  - Note: Firefox Private Browsing disables OPFS; Null AI detects this capability before download and shows an explanatory warning.

## 3. Inference Backends & KV Cache
- **WebGPU Primary (`boris2-webgpu.ts`):**
  - Pure F32 storage & accumulation for reference parity.
  - All Boris-2-Think tensors are `<= 64 MiB` (`embed_tokens.weight` = `67,108,864` bytes), fitting under default 128 MiB `maxStorageBufferBindingSize` without splitting.
  - Per-layer `qkvHist` (2-slot raw QKV ring buffer) maintains exact `canon` 3-tap causal conv state across KV-cached steps while respecting `eos_resets_context` document boundaries.
  - Greedy argmax runs on-GPU (2-stage reduction) reading back only 4 bytes per step.
- **WASM/CPU Fallback (`boris2-cpu.ts` + `wasm-gemv.ts`):**
  - Emits a self-contained WebAssembly module using `f32x4` SIMD instructions (`gemv_f32`, L2-tiled 2-row × 4-token `gemm_f32` for batched prefill, and `argmax_f32`), with automatic scalar WebAssembly 1.0 fallback when SIMD is unavailable.
  - Reads `int64` N-gram keys as `BigInt64Array` for exact 45-bit trigram binary search (`computeNgramResidual`).

## 4. IndexedDB Conversation Tree & Crash Recovery
- `conversations` store: metadata, `activeNodeId`, `pinned`, `branchSelections: Record<parentKey, childId>`.
- `nodes` store: immutable tree nodes (`id`, `parentId`, `role`, `rawContent`, `thinking`, `answer`, `status`, `metadata`).
- Editing a user message or regenerating an assistant response appends a new sibling node and updates `branchSelections[parentKey]` + `activeNodeId`, preserving every prior branch losslessly.
- On boot (`loadAllConversationsAndNodes`), any node left in `status === 'streaming'` (e.g., tab closed mid-generation) is automatically transitioned to `'interrupted'` and persisted.

## 5. Offline PWA & Service Worker (`public/sw.js`)
- Precaches static HTML shell, assets, icons, and diagnostics reference fixtures (`null-ai-shell-v1`), **never** precaching or intercepting cross-origin Hugging Face weight downloads or `Range` requests.
- Network-first for navigation (with offline cached shell fallback); cache-first for static immutable assets (`_next/static/*`, fonts, icons).
- When a new Service Worker is waiting (`registration.waiting`), `ThemeProvider` / `useAppStore` surfaces a one-click **Update available — Reload** banner sending `SKIP_WAITING` and reloading cleanly.

## 6. Static Deployment Guide
Build the static bundle with:
```bash
npm run build
```
This exports static files to `out/`. Deploy `out/` to any static host:
- **Cloudflare Pages:** Build command `npm run build`, output directory `out`. `public/_headers` is copied automatically to `out/_headers` and enforces CSP and `application/wasm` MIME type.
- **Netlify:** Publish directory `out`; `_headers` works natively.
- **GitHub Pages:** Upload `out/` (note: GitHub Pages ignores `_headers`, so serve behind Cloudflare or configure equivalent edge headers if strict CSP enforcement is required; `.wasm` and `.js` MIME types work natively on GitHub Pages).
