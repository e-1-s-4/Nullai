# Null AI — Architectural & Engineering Decisions

## D-001: Keep Next.js 15 App Router with Static Export (`output: 'export'`)
- **Context**: The application is built with Next.js 15.4.9, React 19, Tailwind CSS v4, TypeScript 5.9, and `eslint-config-next`.
- **Decision**: Retain Next.js 15 App Router configured with `output: 'export'` and `trailingSlash: true` (pure static HTML/JS/CSS export in `out/`, zero server runtime, zero API routes), supporting optional `NEXT_PUBLIC_BASE_PATH` (`/Nullai` for GitHub Pages via `GITHUB_PAGES=true`).
- **Rationale**: Produces deterministic static artifacts suitable for GitHub Pages, Cloudflare Pages, and Netlify while preserving offline PWA routing (`/`, `/diagnostics/`, `/about/`).
- **Status**: Active.

## D-002: Custom F32 WebGPU (WGSL) + WASM SIMD CPU Runtimes
- **Context**: All three supported models require custom operators not natively covered by off-the-shelf browser LLM runtimes: `Boris-2` / `Boris-2-Think` use 3-tap causal `canon` depthwise QKV conv and `Boris2NGram` `int64` `searchsorted` tables; `KLM 1.6` uses 24-layer hybrid Gated DeltaNet-2 + GQA + AttnRes + bigram/trigram memory.
- **Decision**: Implement dedicated F32 WebGPU (`WGSL`) and WASM `f32x4` SIMD CPU runtimes (`boris2-webgpu.ts`, `boris2-cpu.ts`, `klm-webgpu.ts`, `klm-cpu.ts`) reading `model.safetensors` directly from OPFS.
- **Rationale**: Preserves exact F32 parity with PyTorch, streams directly from pinned Hugging Face commits without third-party weight conversion, and fits within default WebGPU buffer limits (`maxStorageBufferBindingSize`).
- **Status**: Active.

## D-003: Single-Threaded WASM + WebGPU Without Requiring COOP/COEP Headers
- **Context**: Enabling `SharedArrayBuffer` requires `COOP/COEP`, which breaks cross-origin Hugging Face CDN range downloads lacking `CORP: cross-origin` and cannot be configured on GitHub Pages.
- **Decision**: Run WebGPU and single-threaded WASM SIMD (`shared=false`) inside a dedicated Web Worker without requiring `COOP/COEP`.
- **Rationale**: Ensures reliable resumable model downloads from Hugging Face CDN and full compatibility across GitHub Pages, Netlify, and Cloudflare Pages.
- **Status**: Active.

## D-004: Template Injection Mitigation Strategy
- **Context**: `Boris-2-Think` parses ChatML delimiters (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`), and base models also respect `<|im_end|>` / `<eos>` stop strings. User text containing delimiter strings could spoof turns or terminate generation prematurely.
- **Decision**: Neutralize `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, and `<eos>` markers inside user-supplied text and replayed history using a zero-width joiner break (`<|\u200B...>`) in `lib/chat/prompt.ts`.
- **Rationale**: Prevents structural role-injection and false stop triggers while keeping text visually legible.
- **Status**: Active.

## D-005: Separate Reasoning Capability vs Base Model Prompting
- **Context**: Only `opencerebral/Boris-2-Think` is a ChatML reasoning model; `opencerebral/Boris-2` and `MinimaLabs/KLM-1.6` are pretrained base continuation models. Early iterations injected synthetic `<think>` chains or Q&A defaults globally and allowed enabling `<think>` on base models.
- **Decision**: Default base models to HF `promptMode: 'completion'` (raw continuation), keep Q&A wrapping opt-in, clamp `reasoningEnabled = false` whenever `!manifest.isReasoningModel`, never inject synthetic `"Assistant: Let me think step by step."` text, and skip ChatML-dependent LLM Swarm router/judge calls for non-ChatML models.
- **Rationale**: Aligns browser output with each model's actual training distribution and Hugging Face `generation_config.json`, while making app-side wrappers (`Q&A`, `Continue`, `Local Tools`) explicit to the user.
- **Status**: Active.

## D-006: Per-Model Settings Inheritance & IndexedDB v3 Migration
- **Context**: Flat global generation settings caused one model's temperature, `maxNewTokens`, or `promptMode` (e.g., `Boris-2-Think` `max=512`, `temp=0.7`) to leak onto other models (`Boris-2` `max=128`, `temp=0.8`; `KLM 1.6` `max=200`).
- **Decision**: Bump IndexedDB to `DB_VERSION = 3` (`lib/chat/db.ts`), store per-model overrides in `settings.modelConfigs[modelId]`, migrate `v1/v2` records cleanly, track setting provenance (`generation_config | model_card | app_default`), and provide one-click reset to each model's HF preset.
- **Rationale**: Preserves user data across upgrades while guaranteeing accurate HF defaults per model.
- **Status**: Active.

## D-007: Privacy-Preserving Default for Local vs Network Tools
- **Context**: Null AI promises local-first privacy (`Your AI. Your device. Your data.`). Enabling web/weather APIs by default could issue unexpected outbound requests from model-triggered `<tool_call>` tags.
- **Decision**: Enable offline-only tools (`Calculator`, `Clock / timezone`) locally without network requests, keep all network-dependent tools (`Web search`, `Read web pages`, `Weather forecast`) **OFF by default** behind explicit Settings toggles + SSRF URL validation (`lib/tools/ssrf-guard.ts`), and avoid any server-side proxy routes.
- **Rationale**: Guarantees zero silent network traffic after model download while transparently documenting browser-direct CORS behavior for opt-in web tools.
- **Status**: Active.

## D-008: Client-Side Incremental SHA-256 & Strict HTTP 206 Resume
- **Context**: `crypto.subtle.digest` buffers full 396–578 MB payloads in JS memory, and naive `Range` resume can corrupt files if a server ignores `Range` with HTTP `200` or returns a misaligned `Content-Range`.
- **Decision**: Stream into OPFS `FileSystemSyncAccessHandle`, hash incrementally via `hash-wasm`, enforce strict `parseContentRange` checks on HTTP `206` resumes (restarting on `200` or mismatched offsets), and lazily invalidate stale verification markers before load (`lib/inference/downloader.ts`).
- **Rationale**: Constant low memory footprint and zero silent weight corruption on interrupted/resumed downloads.
- **Status**: Active.
