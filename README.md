# Null AI

> **Your AI. Your device. Your data.**
> https://e-1-s-4.github.io/Nullai/
> 

**Null AI** is a static, local-first, offline-capable AI chat web application powered exclusively by **[Boris-2-Think](https://huggingface.co/opencerebral/Boris-2-Think)** (`opencerebral/Boris-2-Think`). All tokenization, neural network inference, conversation storage, and search run strictly inside your browser using **WebGPU** (primary) or **WebAssembly F32 SIMD** (CPU fallback) — with no backend, no user accounts, no telemetry, and no cloud inference.

---

## Key Features

- **100% In-Browser Inference (`float32`)**
  - Dedicated Web Worker (`workers/inference.worker.ts`) keeps the UI responsive during model loading and token streaming.
  - **WebGPU Primary (`lib/inference/boris2-webgpu.ts`):** Custom WGSL compute shaders with KV cache, 2-token `canon` ring buffer, and on-GPU greedy argmax.
  - **WASM/CPU Fallback (`lib/inference/boris2-cpu.ts`, `lib/inference/wasm-gemv.ts`):** Self-contained WebAssembly `f32x4` SIMD kernels (`gemv_f32`, batched `gemm_f32`, `attn_qk_f32`, `attn_v_acc_f32`, `argmax_f32`) with automatic scalar fallback.
- **Resumable Cached Model Download & Integrity Verification**
  - Streams the 5 pinned model files (`580,996,179` bytes / `~581.0 MB` / `554.08 MiB`) from Hugging Face directly into the browser's **Origin Private File System (OPFS)**.
  - Supports HTTP `Range` pause/resume and incremental streaming SHA-256 verification via `hash-wasm`.
  - Multi-tab download/load protection via Web Locks (`navigator.locks`).
- **Chat Experience & Conversation Branching**
  - Real-time streaming parser separating `<think>...</think>` reasoning traces (collapsible, with live timer) from the final answer (`lib/chat/stream-parser.ts`).
  - Sanitized Markdown, GFM tables, code highlighting (`highlight.js`), and math typesetting (`KaTeX`) with zero external asset requests (`components/MarkdownContent.tsx`).
  - Stop generation mid-stream, regenerate responses, and edit earlier user prompts with non-destructive sibling branching (`lib/chat/tree.ts`).
  - Single-turn Q&A by default (matching the model's training), plus an opt-in **Experimental Multi-Turn** setting in Settings.
- **Local Persistence, Search & Portability**
  - Versioned IndexedDB persistence (`idb`) with automatic recovery if a tab closes mid-stream (`status: 'interrupted'`).
  - Instant client-side full-text search across conversation titles, prompts, and answers (`Ctrl/Cmd+K`) powered by `MiniSearch`.
  - Export conversations to JSON or Markdown, import JSON backups with `zod` schema validation, pin chats, and wipe model weights or all local data at any time.
- **Offline PWA & Built-in Hardware Diagnostics**
  - Service Worker (`public/sw.js`) caches the static app shell and diagnostics fixtures for offline use after initial setup.
  - `/diagnostics` page runs tokenizer parity, PyTorch FP32 reference logit/greedy comparison across 12 prompt fixtures, stop/abort/context-limit checks, and exports a copyable JSON hardware report.

---

## Model Specification & Limitations

| Property | Value |
|---|---|
| **Model** | `opencerebral/Boris-2-Think` |
| **Pinned Commit** | `4342d623a1c00fa62fbe86ced96cf384c2b4c876` |
| **License** | Apache-2.0 |
| **Parameters / Precision** | 144M parameters, native `float32` (`31` layers, `H=512`, `inter=1664`, `8` heads, `head_dim=64`) |
| **Custom Operators** | `canon` 3-tap causal QKV depthwise conv + `Boris2NGram` sorted `int64` bigram/trigram residual table |
| **Context Length** | `2048` tokens (`eos_resets_context = true`) |
| **Download Size** | `580,996,179` bytes (`~581.0 MB` / `554.08 MiB` across 5 files) |
| **Tokenizer** | ByteLevel BPE (`32,768` vocab; `<\|im_end\|>` handled as a multi-token stop string) |

### Important Model Limitations
- **Boris-2-Think** is a small 144M-parameter research model trained primarily for single-turn reasoning Q&A.
- It is **not** a general-purpose assistant, can make mistakes on logic, math, or factual recall, and has **no safety tuning**.
- On certain prompt types (such as cause-and-effect or reading inference), an empty or omitted `<think>` block is normal behavior from its training distribution.

---

## Privacy & Security Model

- **Zero backend & zero telemetry:** Static export (`output: 'export'`) with no API routes, analytics, or error-reporting SDKs.
- **Network boundary:** Once the 5 pinned files are downloaded from `https://huggingface.co` (and its redirect CDN `https://*.hf.co`) and SHA-256 verified in OPFS, Null AI makes zero network requests during inference, search, or offline sessions.
- **Strict Content Security Policy:** Defined in `public/_headers`, restricting `connect-src` to `'self'`, `https://huggingface.co`, and `https://*.hf.co`, with all fonts, styles, icons, and KaTeX assets self-hosted.
- **Markdown leak protection:** External `<img>` tags in model output are prevented from issuing automatic network requests and instead render as safe links.

See [`docs/PRIVACY.md`](docs/PRIVACY.md) for the complete privacy and security specification.

---

## Getting Started

### Prerequisites
- Node.js 20+ and npm (or Bun)
- Primary target browsers: Desktop **Google Chrome** or **Microsoft Edge** (v113+ recommended for WebGPU; WebAssembly CPU fallback works in modern browsers supporting OPFS and Web Workers; Firefox Private Browsing disables OPFS)

### Local Development

```bash
npm install
npm run dev
```

Open `http://localhost:3000` in your browser.

### Production Static Build

```bash
npm run build
```

This builds the static site into `out/`, including `out/_headers`, `out/sw.js`, `out/manifest.json`, and bundled diagnostics fixtures (`out/fixtures/`).

### Static Hosting
Deploy the generated `out/` directory to any static host:
- **Cloudflare Pages / Netlify:** Publish `out/`. `public/_headers` is copied automatically to enforce CSP and `application/wasm` MIME headers.
- **GitHub Pages:** Upload `out/` (note that GitHub Pages does not read `_headers`; apply equivalent edge headers if strict CSP enforcement is required).

---

## Testing & Verification

### Lint, Typecheck & Build Verification

```bash
npm run lint
npx tsc --noEmit
npm run build
```

### Unit Tests

```bash
npm test
```

Runs all 7 unit test suites (`20` tests across `tests/db-migration.test.ts`, `tests/tokenizer.test.ts`, `tests/wasm-gemv.test.ts`, `tests/prompt-and-stream.test.ts`, `tests/tree.test.ts`, `tests/export-import-search.test.ts`, and `tests/sampling.test.ts`).

### PyTorch FP32 Reference Parity Suite (Gate G2)
Downloads the pinned model files into `.cache/boris2/` (verified against SHA-256) and validates teacher-forced logits, full-vocab logits, greedy token output, stop strings, context-limit behavior, and abort handling against reference fixtures in `fixtures/`:

```bash
npm run test:parity
```

To regenerate reference fixtures from PyTorch in an isolated Python virtual environment using pinned dependencies (`scripts/requirements.lock`):

```bash
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.lock
.venv/bin/python scripts/generate-reference.py
```

### Hardware WebGPU Verification
Headless CI/sandbox environments without physical GPU drivers verify the CPU/WASM runtime and UI, while hardware WebGPU execution must be verified on desktop Chrome or Edge using the built-in `/diagnostics` route and the checklist in [`docs/MANUAL_TESTING.md`](docs/MANUAL_TESTING.md).

---

## Project Structure

```text
app/
  page.tsx                     # Main chat workspace
  diagnostics/page.tsx         # In-browser parity & hardware benchmark suite
  about/page.tsx               # Model notice, limitations & privacy overview
components/                    # Chat UI, thinking trace, Markdown/KaTeX, modals, sidebar
workers/
  inference.worker.ts          # Dedicated Web Worker owning OPFS, download & inference
lib/
  model/manifest.ts            # Single source of truth for pinned Boris-2-Think metadata
  inference/                   # WebGPU WGSL engine, WASM SIMD CPU engine, tokenizer, OPFS, downloader
  chat/                        # Prompt builder, streaming parser, tree branching, idb, search, import/export
  store/app-store.ts           # Zustand client state
public/
  _headers                     # Static host CSP & WASM MIME headers
  sw.js                        # Offline PWA service worker
  manifest.json                # Web App Manifest & bundled icons
  fixtures/                    # Parity fixtures shipped for /diagnostics
tests/                         # Unit & Gate G2 inference parity tests
scripts/                       # Isolated PyTorch reference fixture generator & requirements.lock
docs/                          # Architecture, inference, privacy, decisions & manual testing docs
```

---

## Documentation & Notices

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System topology, OPFS layout, KV cache, IndexedDB schema, and deployment guide
- [`docs/INFERENCE.md`](docs/INFERENCE.md) — Model internals (`canon`, `Boris2NGram`), Gate G1 runtime selection, and memory budget
- [`docs/PRIVACY.md`](docs/PRIVACY.md) — Network boundary disclosure, CSP rationale, and local data deletion
- [`docs/MANUAL_TESTING.md`](docs/MANUAL_TESTING.md) — Desktop Chrome/Edge WebGPU hardware verification steps
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — Engineering decisions log
- [`docs/PLAN.md`](docs/PLAN.md) — Implementation plan & verification gates
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — Hardware record, parity benchmarks & browser measurements
- [`docs/VERIFICATION.md`](docs/VERIFICATION.md) — Requirement-by-requirement verification matrix
- [`NOTICE`](NOTICE) — Model attribution and bundled third-party software licenses
