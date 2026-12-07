# Null AI

> **Your AI. Your device. Your data.**
> https://e-1-s-4.github.io/Nullai/

**Null AI** is a static, local-first, offline-capable AI chat web application powered exclusively by three small open-weight models running strictly inside your browser:

1. **[Boris-2-Think](https://huggingface.co/opencerebral/Boris-2-Think)** (`opencerebral/Boris-2-Think`, 144M, ChatML reasoning)
2. **[Boris-2](https://huggingface.co/opencerebral/Boris-2)** (`opencerebral/Boris-2`, 144M, foundation base model)
3. **[KLM 1.6](https://huggingface.co/MinimaLabs/KLM-1.6)** (`MinimaLabs/KLM-1.6`, 99M, Hybrid Gated DeltaNet-2 + GQA + AttnRes base model)

All tokenization, neural network inference (`float32` on **WebGPU** primary or **WebAssembly F32 SIMD** CPU fallback), conversation storage, branching, and search run locally inside your browser — with zero backend, zero accounts, and zero telemetry.

---

## Key Features

- **Three Exact In-Browser `float32` Models**
  - Dedicated Web Worker (`workers/inference.worker.ts`) keeps UI streaming responsive across model switching, side-by-side **Compare Mode**, and **Agent Swarm** multi-draft generation.
  - **Boris-2 / Boris-2-Think (`lib/inference/boris2-webgpu.ts`, `boris2-cpu.ts`):** Custom WGSL & WASM F32 engines implementing 31 transformer layers, SwiGLU, 3-tap causal `canon` depthwise QKV conv, and `Boris2NGram` sorted `int64` bigram/trigram residual tables.
  - **KLM 1.6 (`lib/inference/klm-webgpu.ts`, `klm-cpu.ts`):** Custom WGSL & WASM F32 engines implementing 24-layer hybrid Gated DeltaNet-2 (18 linear recurrent layers with 4-tap conv1d + delta rule + gated RMSNorm) interleaved with GQA attention (6 layers every 4th block), Attention Residuals (`AttnRes`), and bigram/trigram N-gram memory.
- **Resumable OPFS Download & Incremental SHA-256 Verification**
  - Streams pinned Hugging Face model files (`resolve/<commit>/...`) directly into the browser's **Origin Private File System (OPFS)**.
  - Enforces strict HTTP `206 Partial Content` `Content-Range` validation for pause/resume (`lib/inference/downloader.ts`), OPFS write-byte verification, streaming `hash-wasm` SHA-256 verification, and multi-tab protection via `navigator.locks`.
- **Chat Experience, Continuation, Branching & Multi-Model Modes**
  - Streaming `<think>...</think>` parser with collapsible reasoning drawer (`lib/chat/stream-parser.ts`) enabled strictly for `Boris-2-Think` (`isReasoningModel: true`).
  - Honest **Base Continuation** vs optional **Q&A** prompt framing for `Boris-2` and `KLM 1.6`, plus a **Continue** action on interrupted, length-capped, or completion assistant messages (`buildContinuePrompt`).
  - Per-model Hugging Face preset inheritance (`DB_VERSION = 4` `modelConfigs`) with explicit `do_sample`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `max_new_tokens`, deterministic `seed`, field-level provenance (`HF generation_config`, `HF Model Card`, `App Default`, `Custom`), one-click **Apply HF `generation_config`**, and per-model reset.
  - Side-by-side **Compare** mode and **Agent Swarm** candidate drafting (ChatML-aware LLM router/judge on `Boris-2-Think`, deterministic local scoring on base models).
  - Sanitized Markdown, GFM tables, bundled `highlight.js` code blocks, and bundled `KaTeX` math (`components/MarkdownContent.tsx`).
- **Offline-First Local Tools & Opt-In Internet Tools**
  - **Local Offline Tools (on by default):** Built-in arbitrary expression `Calculator` (`lib/tools/calculator.ts`) and device `Clock / timezone` helper.
  - **Optional Internet Tools (OFF by default):** `Web search` (Wikipedia / DuckDuckGo Instant Answer), `Read web pages` (Wikipedia / browser direct fetch with `lib/tools/ssrf-guard.ts`), and `Weather forecast` (Open-Meteo) require explicit user opt-in in Settings and are subject to browser CORS rules.
- **Local Persistence, Search, PWA & Diagnostics**
  - Versioned IndexedDB persistence (`DB_VERSION = 4` in `lib/chat/db.ts`) with non-destructive `v1/v2/v3 -> v4` migration and reload recovery (`streaming -> interrupted`).
  - Instant client-side `MiniSearch` full-text search (`Ctrl/Cmd+K`), JSON (`zod`-validated) & Markdown export/import, and complete local wipe.
  - Offline Service Worker (`public/sw.js`, `null-ai-shell-v9`) with `/Nullai/` GitHub Pages base-path propagation (`next.config.ts`) and `/diagnostics` PyTorch FP32 reference parity suite for all three models.

---

## Supported Model Specifications

| Property | Boris-2-Think | Boris-2 | KLM 1.6 |
|---|---|---|---|
| **Repository** | `opencerebral/Boris-2-Think` | `opencerebral/Boris-2` | `MinimaLabs/KLM-1.6` |
| **Pinned Commit** | `4342d623a1c00fa62fbe86ced96cf384c2b4c876` | `118661fe24f6234eaaad7b71324cfb146de46764` | `8fabc98abe194f7450cf19ed743caa7e85a4e5b0` |
| **License** | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| **Parameters / Architecture** | 144M · 31L Dense (`H=512`, `canon` + `Boris2NGram`) | 144M · 31L Dense (`H=512`, `canon` + `Boris2NGram`) | 99M · 24L Hybrid (GDN-2 + GQA + AttnRes + N-gram) |
| **Role / Prompting** | ChatML Instruct + `<think>` reasoning | Pretrained Base (`Continuation` default, optional Q&A) | Pretrained Base (`Continuation` default, optional Q&A) |
| **Context / Vocab** | `2048` tokens · `32,768` ByteLevel BPE | `2048` tokens · `32,768` ByteLevel BPE | `2048` tokens · `4,160` (`4,100` active) BPE |
| **Default HF Model Card Preset** | Greedy (`do_sample=False`, `temp=0`, `rep=1.0`, `max=200`) | Greedy (`do_sample=False`, `temp=0`, `rep=1.0`, `max=40`) | Sampling (`do_sample=True`, `temp=0.7`, `top_p=0.9`, `rep=1.0`, `max=200`) |
| **HF `generation_config.json` Preset** | Sampling (`temp=0.7`, `top_p=0.9`, `rep=1.1`, `max=512`) | Sampling (`temp=0.8`, `top_p=0.95`, `rep=1.0`, `max=128`) | Sampling (`temp=0.7`, `top_p=0.9`, `rep=1.0`, `max=200`) |
| **Download Size (5 files)** | `580,996,179` B (`581.0 MB`) | `580,995,964` B (`581.0 MB`) | `396,370,780` B (`396.4 MB`) |

### Important Limitations
- **Small parameter budgets (99M–144M) and 2,048-token context:** All three models are compact local models suited to short reasoning (`Boris-2-Think`) or continuation/completion experiments (`Boris-2`, `KLM 1.6`); they have no RLHF safety alignment and can hallucinate facts or arithmetic unless backed by the built-in Calculator or optional search tools.
- **Base models (`Boris-2` and `KLM 1.6`):** Native behavior is raw text continuation; Q&A framing and tool prompts are app-side wrappers, and `<think>` reasoning is disabled because neither base model is reasoning-trained.

---

## Privacy & Security

- **Zero backend & zero telemetry:** Pure static export (`output: 'export'`).
- **Offline-first network boundary:** Only explicit user-triggered model downloads connect to Hugging Face (`https://huggingface.co`, `https://*.huggingface.co`, `https://*.hf.co`). External web tools (`Wikipedia`, `DuckDuckGo`, `Open-Meteo`) are **off by default** and opt-in only.
- **Strict CSP & Markdown sanitization:** Defined in `public/_headers`; Markdown blocks external `<img>` auto-fetching and renders unsafe links as inert `<span>` nodes.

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
npm test               # Unit test suite (10 suites, 37 tests)
npm run build          # Static production export -> ./out
npm run build:gh-pages # Static export with GITHUB_PAGES=true (/Nullai base path)
npm start              # Serve ./out locally via scripts/serve-static.mjs
```

### PyTorch Reference Parity Suite (All 3 Models)

```bash
npm run test:parity         # Runs full PyTorch FP32 parity across Boris-2-Think, Boris-2, and KLM 1.6
npm run test:parity:think   # Runs Boris-2-Think parity (12 prompts)
npm run test:parity:boris2  # Runs Boris-2 parity (6 prompts)
npm run test:parity:klm     # Runs KLM 1.6 parity (6 prompts)
```

For real GPU WebGPU verification on desktop Chrome/Edge, follow [`docs/MANUAL_TESTING.md`](docs/MANUAL_TESTING.md) via `/diagnostics`.

---

## Project Structure

```text
app/
  page.tsx                     # Main workspace
  diagnostics/page.tsx         # Tokenizer, PyTorch FP32 parity & hardware diagnostics suite
  about/page.tsx               # Model manifests, licenses & privacy overview
components/                    # ChatWorkspace, FirstRunScreen, MessageItem, Sidebar, Modals, Markdown
workers/
  inference.worker.ts          # Dedicated Web Worker for OPFS, downloads & model execution
lib/
  model/manifest.ts            # Single source of truth for Boris-2-Think, Boris-2, and KLM 1.6
  inference/                   # WebGPU & WASM CPU engines (boris2-* & klm-*), tokenizer, downloader, swarm
  chat/                        # DB v4 migrations, tree branching, prompt builder, stream parser, search, export/import
  tools/                       # Local calculator/clock & opt-in CORS web/weather tools + SSRF guard
  store/app-store.ts           # Zustand client state
public/
  _headers                     # Static host CSP & WASM MIME headers
  sw.js                        # Offline PWA service worker (null-ai-shell-v9)
  manifest.json                # Web App Manifest & bundled icons
  fixtures/                    # PyTorch FP32 diagnostics reference fixtures for all 3 models
tests/                         # 10 unit test suites + 3-model PyTorch parity test
docs/                          # Audit, Architecture, Decisions, Inference, Privacy, Progress & Verification
```
