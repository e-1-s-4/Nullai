# Null AI — Engineering Plan

**Tagline:** Your AI. Your device. Your data.  
**Model:** `opencerebral/Boris-2-Think` (pinned commit `4342d623a1c00fa62fbe86ced96cf384c2b4c876`)

## 1. Architecture Overview

Null AI is a 100% client-side, static-export web application that runs `Boris-2-Think` (144M parameters, F32) directly in the browser using a Web Worker for inference and storage, OPFS for weight persistence, IndexedDB for conversation trees and settings, and a Service Worker for offline app-shell caching.

### Layers
1. **Model Manifest (`lib/model/manifest.ts`)**: Single source of truth for the pinned Hugging Face repo, commit hash (`4342d623a1c00fa62fbe86ced96cf384c2b4c876`), file URLs, exact byte sizes, SHA-256 checksums, ChatML prompt template, stop string (`<|im_end|>`), and context length (`2048`).
2. **Inference Core (`lib/inference/`)**:
   - **Tokenizer (`tokenizer.ts`)**: Pure TypeScript ByteLevel BPE matching Hugging Face `tokenizer.json` (`vocab_size = 32768`, `32511` array-pair merges, `<|endoftext|>` special token ID `0`).
   - **Safetensors Reader (`safetensors.ts`)**: Streaming/chunked header parser and tensor extractor reading directly from OPFS `FileSystemSyncAccessHandle` without loading the entire 578.67 MB file into a single JS heap allocation.
   - **WebGPU Engine (`webgpu-engine.ts`)**: Custom WGSL compute shaders for `Boris2ForCausalLM` (`RMSNorm`, `qkv_proj` + 3-tap causal `canon`, `RoPE`, causal MHA, `SwiGLU`, `Boris2NGram` binary-search lookup before block 2, tied `lm_head`, GPU argmax) with KV cache and `canon` 2-token `qkv_raw` ring buffer.
   - **WASM/CPU Fallback Engine (`cpu-engine.ts` + `wasm-kernels.ts`)**: Real F32 CPU execution path powered by a bundled WebAssembly F32 matvec/GEMV kernel (`Float32Array` + `WebAssembly.Memory`) with KV cache, usable whenever WebGPU is unavailable, blocked, or fails.
   - **Web Worker & Protocol (`worker/inference.worker.ts`)**: Owns download, OPFS storage, SHA-256 verification (`hash-wasm`), Web Locks (`navigator.locks`) single-tab guard, model loading, token streaming, cooperative abort, and `device.lost` recovery.
3. **Domain Logic (`lib/chat/`)**:
   - **Prompt Builder & Template Injection Guard (`prompt.ts`)**: Verified ChatML serializer, single-turn default, experimental multi-turn branch traversal with real tokenizer token budgeting, and `<|im_start|>` / `<|im_end|>` neutralization.
   - **Streaming Parser (`stream-parser.ts`)**: Boundary-invariant state machine (`waiting | thinking | answer | done`) plus split-token `<|im_end|>` stop-string hold-back buffer.
   - **Conversation Tree & Persistence (`tree.ts`, `db.ts`)**: Versioned IndexedDB (`idb`) schema with node store (`parentId`, `childIds`), branching, sibling edits/regenerations, interrupted generation persistence, local title heuristics, MiniSearch full-text index, and validated JSON/Markdown import/export.
4. **UI & PWA (`app/`, `components/`)**:
   - Calm, minimal neutral workspace with `∅` brand mark, collapsible sidebar, 720px message stream, auto-growing composer, collapsible Thinking trace with live timer, Settings, Search (`Ctrl/Cmd+K`), Diagnostics (`/diagnostics`), About (`/about`), and Service Worker offline support.

## 2. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Custom `boris2` ops (`canon` 3-tap QKV conv, `Boris2NGram` int64 sorted lookup) unsupported by existing web runtimes | Cannot use Transformers.js / ORT / WebLLM as-is | Build dedicated F32 WebGPU (WGSL) + WASM/CPU engines verified token-for-token and logit-for-logit against PyTorch reference |
| 578.67 MB `model.safetensors` exceeds JS single-buffer limits or causes OOM on load | Crash during download or initialization | Stream download into OPFS via `FileSystemSyncAccessHandle`; verify SHA-256 incrementally (`hash-wasm`); load tensors incrementally from OPFS into GPU buffers / WASM linear memory |
| `BigInt` / 64-bit trigram keys `(i2*V+i1)*V+i0` (up to `32768^3 = 2^45`) exceed 32-bit int | Incorrect n-gram lookup | Use `BigInt64Array` / two-`u32` `(hi, lo)` binary search matching `torch.searchsorted` exactly |
| Template injection via user input containing `<|im_start|>` / `<|im_end|>` | Corrupts ChatML role structure | Neutralize markers in user content (insert zero-width space or escape) and unit-test |
| Cross-origin HF redirects to CDN (`*.cdn.hf.co`) blocked by CSP or COEP | Download fails | Set CSP `connect-src` to exact verified HF hosts (`https://huggingface.co https://*.hf.co`) and avoid COEP unless threads require it (use single-threaded WASM + WebGPU without COEP if COEP blocks CDN) |
| Headless sandbox lacks GPU / WebGPU | Cannot run hardware WebGPU in sandbox | Build and verify WASM/CPU path end-to-end in Chromium, implement full WebGPU engine, provide `/diagnostics` + `docs/MANUAL_TESTING.md` for hardware verification, and report honestly |

## 3. Gates & Milestones

- **Phase 0**: `docs/PLAN.md`, `docs/DECISIONS.md`
- **Phase 1 (Gate G1)**: Inspect model, verify HF CORS/Range/CSP hosts, choose runtime, author `docs/INFERENCE.md`, prove tokenizer + forward pass parity.
- **Phase 2 (Gate G2)**: Run `scripts/generate-reference.py` in isolated venv on 12+ prompts, verify browser engine parity (tokenizer, teacher-forced logits, greedy generation, stop/abort/context-limit, KV cache vs uncached).
- **Phase 3**: Worker, OPFS resumable downloader, incremental SHA-256, Web Locks, device-loss recovery.
- **Phase 4**: Headless data layer (tree, branching, multi-turn, `idb` migrations, search, JSON/MD import/export) + unit tests.
- **Phase 5**: Full UI (first-run, chat, thinking stream, Markdown + KaTeX, sidebar, settings, branch switcher, `/diagnostics`, `/about`).
- **Phase 6**: PWA, offline mode, CSP & zero-request privacy audit.
- **Phase 7**: Accessibility, benchmarks, documentation, production build & verification sign-off.
