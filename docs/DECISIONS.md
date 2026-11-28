# Null AI — Architectural & Engineering Decisions

## D-001: Keep Next.js 15 App Router with Static Export (`output: 'export'`)
- **Context**: The workspace scaffold is pre-configured with Next.js 15.4.9, React 19, Tailwind CSS v4, TypeScript 5.9, and `eslint-config-next`, while the brief lists Vite as the default stack.
- **Decision**: Retain Next.js 15 App Router configured with `output: 'export'` (pure static HTML/JS/CSS export in `out/`, zero server runtime, zero API routes) instead of tearing out the scaffold to install Vite.
- **Rationale**: Keeps the container's build, lint, dev server, and verification pipeline intact with zero friction while meeting every static-deployment requirement (Cloudflare Pages, Netlify, GitHub Pages, offline PWA, no backend).
- **Status**: Active.

## D-002: Custom F32 WebGPU (WGSL) + WASM/CPU Inference Runtime
- **Context**: `opencerebral/Boris-2-Think` (`model_type: "boris2"`) uses a 3-tap causal `canon` depthwise convolution over fused QKV and a `Boris2NGram` exact sorted `int64` bigram/trigram lookup table injected before block 2. Neither Transformers.js, ONNX Runtime Web GenAI, nor WebLLM supports these operators, and only `model.safetensors` is published on Hugging Face.
- **Decision**: Implement a custom dual-backend F32 runtime reading `model.safetensors` directly from OPFS:
  1. Primary: WebGPU compute shader engine (`WGSL`) with KV cache and 2-token `canon` ring buffer.
  2. Fallback: Bundled WebAssembly F32 matrix-vector kernel + TypeScript orchestration with KV cache.
- **Rationale**: Preserves exact F32 parity with the Python reference, streams directly from pinned Hugging Face LFS files without third-party repackaging, and keeps every tensor under 64 MiB (fitting within WebGPU's 128 MiB default `maxStorageBufferBindingSize`).
- **Status**: Active (detailed in `docs/INFERENCE.md`).

## D-003: Single-Threaded WASM + WebGPU Without Requiring COOP/COEP Headers
- **Context**: Cross-Origin-Embedder-Policy (`require-corp`) enables `SharedArrayBuffer` for multi-threaded WASM, but Hugging Face CDN redirects (`*.cdn.hf.co`) may not send `Cross-Origin-Resource-Policy: cross-origin`, and GitHub Pages cannot set custom HTTP headers.
- **Decision**: Avoid requiring `COOP/COEP` headers; run WebGPU (which does not need `SharedArrayBuffer`) and single-threaded WASM inside a dedicated Web Worker. Document optional COOP/COEP headers for static hosts in `docs/ARCHITECTURE.md`.
- **Rationale**: Ensures reliable model downloads from Hugging Face CDN and full compatibility across Cloudflare Pages, Netlify, and GitHub Pages.
- **Status**: Active.

## D-004: Template Injection Mitigation Strategy
- **Context**: `Boris-2-Think` uses plain-text ChatML markers (`<|im_start|>`, `<|im_end|>`) tokenized as ordinary subwords (`add_special_tokens` has only `<|endoftext|>` at ID 0). User text containing `<|im_start|>` or `<|im_end|>` could prematurely terminate a turn or inject fake assistant/system turns.
- **Decision**: Neutralize `<|im_start|>`, `<|im_end|>`, and `<|endoftext|>` inside user-provided text (and replayed prior assistant turns) by inserting a zero-width joiner / breaking the literal marker into `<|\u200Bim_start|>` / `<|\u200Bim_end|>` / `<|\u200Bendoftext|>` before applying the ChatML template.
- **Rationale**: Prevents structural role-injection and premature stop-string triggers while preserving human-readable intent in the UI.
- **Status**: Active.

## D-005: Prior Assistant Turn Replay Format in Experimental Multi-Turn
- **Context**: Section 9 specifies replaying prior assistant turns in experimental multi-turn as `<think>\n</think>\n\nFinal answer: {answer}` by default unless Python reference testing shows final-answer-only is strictly better.
- **Decision**: Follow the specified `<think>\n</think>\n\nFinal answer: {answer}` replay format, verified against the Python reference in `scripts/generate-reference.py` / `docs/INFERENCE.md`.
- **Status**: Active (verified against Python FP32 reference in `docs/INFERENCE.md`).

## D-006: Client-Side Incremental SHA-256 Verification
- **Context**: Web Crypto `crypto.subtle.digest` buffers the entire payload in memory, which would force 578.67 MB into the JS heap.
- **Decision**: Use `hash-wasm` (`createSHA256()`) inside the download worker to incrementally hash streamed chunks as they are written to OPFS `FileSystemSyncAccessHandle`.
- **Rationale**: Constant low memory footprint during download and strict atomic verification against pinned SHA-256 digests before marking a model file complete.
- **Status**: Active.
