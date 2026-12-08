# Null AI

> **Your AI. Your device. Your data.**
> https://e-1-s-4.github.io/Nullai/

**Null AI** is a static, local-first, offline-capable AI chat web application powered exclusively by four open-weight models running strictly inside your browser:

1. **[Boris-2-Think](https://huggingface.co/opencerebral/Boris-2-Think)** (`opencerebral/Boris-2-Think`, 144M, ChatML reasoning)
2. **[Boris-2](https://huggingface.co/opencerebral/Boris-2)** (`opencerebral/Boris-2`, 144M, foundation base model)
3. **[KLM 1.6](https://huggingface.co/MinimaLabs/KLM-1.6)** (`MinimaLabs/KLM-1.6`, 99M, Hybrid Gated DeltaNet-2 + GQA + AttnRes base model)
4. **[KLM 1.6 Chat](https://huggingface.co/MinimaLabs/KLM-1.6-Chat)** (`MinimaLabs/KLM-1.6-Chat`, 99M, Hybrid Gated DeltaNet-2 + GQA + AttnRes ChatML reasoning & tool-calling model with YaRN 32K context)

All tokenization, neural network inference (`float32` on **WebGPU** or **WebAssembly F32 SIMD** CPU, switchable in Settings), conversation storage, branching, and search run locally inside your browser — with zero backend, zero accounts, and zero telemetry.

---

## Key Features

- **Four Exact In-Browser `float32` Models & Switchable Compute Backend**
  - Dedicated Web Worker (`workers/inference.worker.ts`) keeps UI streaming responsive across model switching, live backend switching (**Auto**, **WebGPU**, or **CPU / WASM** in Settings when both are supported), side-by-side **Compare Mode**, and **Agent Swarm** multi-draft generation.
  - **Boris-2 / Boris-2-Think (`lib/inference/boris2-webgpu.ts`, `boris2-cpu.ts`):** Custom WGSL & WASM F32 SIMD engines implementing 31 transformer layers, SwiGLU, 3-tap causal `canon` depthwise QKV conv, and `Boris2NGram` sorted `int64` bigram/trigram residual tables.
  - **KLM 1.6 / KLM 1.6 Chat (`lib/inference/klm-webgpu.ts`, `klm-cpu.ts`):** Custom WGSL & WASM F32 SIMD engines implementing 24-layer hybrid Gated DeltaNet-2 (18 linear recurrent layers with 4-tap conv1d + delta rule + zero-centered gated RMSNorm) interleaved with GQA attention (6 layers every 4th block), Attention Residuals (`AttnRes`), bigram/trigram N-gram memory, and **YaRN RoPE (`factor=16.0`)** 32,768-token context scaling on `KLM 1.6 Chat`.
- **High-Throughput CPU/WASM SIMD & WebGPU Decode Optimizations**
  - **CPU / WASM F32 SIMD (`lib/inference/wasm-gemv.ts`):** 4-row + 2x K-unrolled `gemv_f32`, L2-tiled `gemm_f32`, WASM-resident single-step decode buffers (executing RMSNorm, SwiGLU, sigmoid gates, GDN recurrence, AttnRes, attention dot/accumulate, and greedy `argmax_f32` directly in WASM linear memory), concatenated projections (`gate_up`, `qkv_gate`, `gdnInput`), and batched multi-slot Swarm decode (`forwardSwarmStepBatchBoris2` / `forwardSwarmStepBatchKlm`).
  - **WebGPU WGSL (`boris2-webgpu.ts`, `klm-webgpu.ts`):** 4-row-per-workgroup `vec4<f32>` MatVec, 4-step unrolled KV attention & 4x `kk`-unrolled GDN recurrence + 4-source unrolled `AttnRes`, fused `swiglu_packed` + concatenated weight buffers via `GPUBufferBinding` sub-ranges, pre-allocated host uniform/scratch buffers, 4-byte GPU greedy argmax readback, and single `beginComputePass()` command submission per step and Swarm batch.
- **Resumable OPFS Download & Incremental SHA-256 Verification**
  - Streams pinned Hugging Face model files (`resolve/<commit>/...`) directly into the browser's **Origin Private File System (OPFS)**.
  - Enforces strict HTTP `206 Partial Content` `Content-Range` validation for pause/resume (`lib/inference/downloader.ts`), OPFS write-byte verification, streaming `hash-wasm` SHA-256 verification, and multi-tab protection via `navigator.locks`.
- **Chat Experience, Continuation, Branching & Multi-Model Modes**
  - Streaming `<think>...</think>` parser with collapsible reasoning drawer (`lib/chat/stream-parser.ts`) enabled for reasoning models (`Boris-2-Think` and `KLM 1.6 Chat`, which also emits `/think` and `/no_think` directives matching its Hugging Face chat template).
  - Honest **Base Continuation** vs optional **Q&A** prompt framing for `Boris-2` and `KLM 1.6`, plus a **Continue** action on interrupted, length-capped, or completion assistant messages (`buildContinuePrompt`).
  - Per-model Hugging Face preset inheritance (`DB_VERSION = 4` `modelConfigs`) with explicit `do_sample`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `max_new_tokens`, deterministic `seed`, field-level provenance (`HF generation_config`, `HF Model Card`, `App Default`, `Custom`), one-click **Apply HF `generation_config`**, and per-model reset.
  - Side-by-side **Compare** mode and **Agent Swarm** candidate drafting (ChatML-aware LLM router/judge on `Boris-2-Think` & `KLM 1.6 Chat`, deterministic local scoring on base models).
  - Sanitized Markdown, GFM tables, bundled `highlight.js` code blocks, and bundled `KaTeX` math (`components/MarkdownContent.tsx`).
- **Offline-First Local Tools & Opt-In Internet Tools**
  - **Local Offline Tools:** Built-in arbitrary expression `Calculator` (`lib/tools/calculator.ts`) and device `Clock / timezone` helper (`lib/tools/tool-parser.ts`), with multi-`<think>` tool parsing tolerance and truncated `</tool_call>` recovery.
  - **Optional Internet Tools (OFF by default):** `Web search` (Wikipedia / DuckDuckGo Instant Answer), `Read web pages` (Wikipedia / browser direct fetch with `lib/tools/ssrf-guard.ts`), and `Weather forecast` (Open-Meteo) require explicit user opt-in in Settings and are subject to browser CORS rules.
- **Local Persistence, Search, PWA & Diagnostics**
  - Versioned IndexedDB persistence (`DB_VERSION = 4` in `lib/chat/db.ts`) with non-destructive `v1/v2/v3 -> v4` migration, persistent `preferredBackend`, and reload recovery (`streaming -> interrupted`).
  - Instant client-side `MiniSearch` full-text search (`Ctrl/Cmd+K`), JSON (`zod`-validated) & Markdown export/import, and complete local wipe.
  - Offline Service Worker (`public/sw.js`, `null-ai-shell-v11`) with `/Nullai/` GitHub Pages base-path propagation (`next.config.ts`) and `/diagnostics` verification suite (PyTorch FP32 reference fixtures for `Boris-2-Think`, `Boris-2`, and `KLM 1.6`; native browser ChatML & cache equivalence self-check for `KLM 1.6 Chat`).

---

## Supported Model Specifications

| Property | Boris-2-Think | Boris-2 | KLM 1.6 | KLM 1.6 Chat |
|---|---|---|---|---|
| **Repository** | `opencerebral/Boris-2-Think` | `opencerebral/Boris-2` | `MinimaLabs/KLM-1.6` | `MinimaLabs/KLM-1.6-Chat` |
| **Pinned Commit** | `4342d623a1c00fa62fbe86ced96cf384c2b4c876` | `118661fe24f6234eaaad7b71324cfb146de46764` | `8fabc98abe194f7450cf19ed743caa7e85a4e5b0` | `8fb7672abf4334913d92627c1bd2b568e0c7e5c1` |
| **License** | Apache-2.0 | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| **Parameters / Architecture** | 144M · 31L Dense (`H=512`, `canon` + `Boris2NGram`) | 144M · 31L Dense (`H=512`, `canon` + `Boris2NGram`) | 99M · 24L Hybrid (GDN-2 + GQA + AttnRes + N-gram) | 99M · 24L Hybrid (GDN-2 + GQA + AttnRes + N-gram + YaRN) |
| **Role / Prompting** | ChatML Instruct + `<think>` reasoning | Pretrained Base (`Continuation` default, optional Q&A) | Pretrained Base (`Continuation` default, optional Q&A) | ChatML Instruct + `/think` & `/no_think` reasoning + tools |
| **Context / Vocab** | `2048` tokens · `32,768` ByteLevel BPE | `2048` tokens · `32,768` ByteLevel BPE | `2048` tokens · `4,160` (`4,100` active) BPE | `32,768` tokens (YaRN `16x`) · `4,160` (`4,100` active) BPE |
| **Default HF Model Card Preset** | Greedy (`do_sample=False`, `temp=0`, `rep=1.0`, `max=200`) | Greedy (`do_sample=False`, `temp=0`, `rep=1.0`, `max=40`) | Sampling (`do_sample=True`, `temp=0.7`, `top_p=0.9`, `rep=1.0`, `max=200`) | Sampling (`do_sample=True`, `temp=0.7`, `top_p=0.9`, `rep=1.0`, `max=4096`) |
| **HF `generation_config.json` Preset** | Sampling (`temp=0.7`, `top_p=0.9`, `rep=1.1`, `max=512`) | Sampling (`temp=0.8`, `top_p=0.95`, `rep=1.0`, `max=128`) | Sampling (`temp=0.7`, `top_p=0.9`, `rep=1.0`, `max=200`) | Sampling (`temp=0.7`, `top_p=0.9`, `rep=1.0`, `max=4096`) |
| **Download Size (5 files)** | `580,996,179` B (`581.0 MB`) | `580,995,964` B (`581.0 MB`) | `396,370,780` B (`396.4 MB`) | `396,372,620` B (`396.4 MB`) |

### Important Limitations
- **Small parameter budgets (99M–144M):** All four models are compact local models (`2,048` tokens on `Boris-2-Think`, `Boris-2`, and `KLM 1.6`; `32,768` YaRN-scaled context on `KLM 1.6 Chat`). They have no heavy RLHF alignment and can hallucinate facts or arithmetic unless backed by the built-in Calculator, optional search tools, or Agent Swarm consensus.
- **Base models (`Boris-2` and `KLM 1.6`):** Native behavior is raw text continuation; Q&A framing and tool prompts are app-side wrappers, and `<think>` reasoning is disabled because neither base model is reasoning-trained.
- **WebGPU buffer limits:** `Boris-2` / `Boris-2-Think` require a WebGPU adapter with `>= 64 MiB` `maxStorageBufferBindingSize`, whereas `KLM 1.6` / `KLM 1.6 Chat` require `>= 8.5 MiB`. On devices without WebGPU (or `< 64 MiB` for Boris-2), Null AI automatically falls back to CPU / WASM F32 SIMD.

---

## Privacy & Security

- **Zero backend & zero telemetry:** Pure static export (`output: 'export'`).
- **Offline-first network boundary:** Only explicit user-triggered model downloads connect to Hugging Face (`https://huggingface.co`, `https://*.huggingface.co`, `https://*.hf.co`). External web tools (`Wikipedia`, `DuckDuckGo`, `Open-Meteo`) are **off by default** and opt-in only.
- **CSP & Markdown sanitization:** Shipped via `<meta http-equiv="Content-Security-Policy">` in `app/layout.tsx` (active on GitHub Pages, where `public/_headers` is ignored) plus HTTP headers in `public/_headers` (adding `frame-ancestors 'none'`, `X-Frame-Options: DENY`, and `application/wasm` MIME on hosts that honor `_headers`); Markdown blocks external `<img>` auto-fetching and renders unsafe links as inert `<span>` nodes.

See [`docs/PRIVACY.md`](docs/PRIVACY.md) for details.

---

## Getting Started

### Prerequisites
- **Node.js 22+** and **npm**
- Desktop **Google Chrome** or **Microsoft Edge** (v113+ recommended for WebGPU; WASM F32 SIMD fallback runs in modern Chromium/Firefox/Safari browsers supporting OPFS and Web Workers; Firefox Private Browsing disables OPFS).

### Development & Build Commands

```bash
npm ci                 # Install dependencies from package-lock.json
npm run dev            # Local dev server at http://localhost:3000
npm run lint           # ESLint check
npx tsc --noEmit       # TypeScript typecheck
npm test               # Unit test suite (10 suites, 55 tests)
npm run build          # Static production export -> ./out
npm run build:gh-pages # Static export with GITHUB_PAGES=true (/Nullai base path)
npm start              # Serve ./out locally via scripts/serve-static.mjs
```

### PyTorch Reference Parity Suite

```bash
npm run test:parity         # Runs full PyTorch FP32 parity across Boris-2-Think, Boris-2, and KLM 1.6
npm run test:parity:think   # Runs Boris-2-Think parity (12 prompts)
npm run test:parity:boris2  # Runs Boris-2 parity (6 prompts)
npm run test:parity:klm     # Runs KLM 1.6 parity (6 prompts)
```

*(Note: `npm run test:parity*` requires cached model weights under `.cache/`; in `npm test`, 54/55 tests execute offline and 1 optional local HF tokenizer parity check skips cleanly if `.cache/boris2/tokenizer.json` is not present.)*

For real GPU WebGPU verification on desktop Chrome/Edge, follow [`docs/MANUAL_TESTING.md`](docs/MANUAL_TESTING.md) via `/diagnostics`.

---

## Project Structure

```text
app/
  page.tsx                     # Main workspace
  diagnostics/page.tsx         # Tokenizer, PyTorch FP32 parity, self-check & hardware diagnostics suite
  about/page.tsx               # Model manifests, licenses & privacy overview
components/                    # ChatWorkspace, FirstRunScreen, MessageItem, Sidebar, Modals, Markdown
workers/
  inference.worker.ts          # Dedicated Web Worker for OPFS, downloads, backend selection & model execution
lib/
  model/manifest.ts            # Single source of truth for Boris-2-Think, Boris-2, KLM 1.6 & KLM 1.6 Chat
  inference/                   # WebGPU & WASM SIMD CPU engines (boris2-* & klm-*), tokenizer, downloader, swarm
  chat/                        # DB v4 migrations, tree branching, prompt builder, stream parser, search, export/import
  tools/                       # Local calculator/clock & opt-in CORS web/weather tools + SSRF guard
  store/app-store.ts           # Zustand client state & live backend switcher
public/
  _headers                     # Host HTTP headers (CSP, frame-ancestors, X-Frame-Options, WASM MIME for hosts honoring _headers)
  sw.js                        # Offline PWA service worker (null-ai-shell-v11)
  manifest.json                # Web App Manifest & bundled icons
  fixtures/                    # PyTorch FP32 diagnostics reference fixtures for Boris-2-Think, Boris-2 & KLM 1.6
tests/                         # 10 unit test suites (55 tests) + 3-model PyTorch parity suite (11 test files total)
docs/                          # Audit, Architecture, Decisions, Inference, Manual Testing, Privacy, Progress & Verification
```
