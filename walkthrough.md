# Security & Hardening Summary

**Core Hardening Scope:** Markdown sanitization, Safetensors validation, conversation tree import checks, Worker/OPFS concurrency, strict HTTP 206 resume validation, SSRF URL guards, and offline-first tool defaults.

### Safeguards Implemented & Verified

| Area | Files | Protection |
|---|---|---|
| Markdown Link, Image & Sanitization Guard | `components/MarkdownContent.tsx` | Blocks protocol-relative `//` URLs and unsafe schemes (`javascript:`, `data:`), renders rejected links as inert `<span>`, removes inline `style` from `SAFE_SCHEMA.attributes.span`, and replaces remote `<img>` tags with non-fetching links. |
| Safetensors Header & Offset Validation | `lib/inference/safetensors.ts` | Rejects prototype-polluting tensor keys (`__proto__`, `constructor`, `prototype`) and enforces non-negative ascending integer `data_offsets` within payload length. |
| Conversation JSON/Markdown Import Integrity | `lib/chat/export-import.ts` | Strict `JSON.parse` prototype reviver, `zod` schema validation, intra-tree `selectedChildByParent` validation, orphan root rejection, and `MAX_IMPORT_BYTES` / `MAX_IMPORT_NODES` limits. |
| Worker Queue, WebGPU Bounds & OPFS Cleanup | `workers/inference.worker.ts`, `lib/inference/*-webgpu.ts`, `types/webgpu.d.ts` | Serializes worker ops (`enqueueExclusive`), checks `vocabSize` bounds, enforces `GPUBufferBinding` byte offsets/sizes, guards unloaded GPU state, and wraps `mapAsync` reads in `try/finally` `unmap()`. |
| Strict HTTP `206` Resume & Write Bounds | `lib/inference/downloader.ts` | Enforces `parseContentRange` offset/total match on `206` resume, bounds writes to `spec.sizeBytes`, runs abortable incremental SHA-256 (`hash-wasm`), and lazily invalidates stale verification markers. |
| Prompt Delimiter, Budget & Tool-Parser Guards | `lib/chat/prompt.ts`, `lib/tools/tool-parser.ts` | Neutralizes `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, and `<eos>` in user/history strings, reserves at most 50% of context budget for system prompts, handles multi-`</think>` tool extraction safely, and preserves budgets across `buildContinuePrompt`. |
| Offline-First Tools & SSRF Protection | `lib/tools/ssrf-guard.ts`, `lib/chat/db.ts`, `app/layout.tsx`, `public/_headers` | Keeps external web/weather tools OFF by default (`enableWebTools: false`), restricts `connect-src` in both `<meta>` CSP (`app/layout.tsx`, active on GitHub Pages) and `public/_headers`, omits tools on pure-reasoning turns, and blocks private/loopback/IPv4-mapped IPv6 targets on direct fetch tool calls. |
| Dependency Hygiene | `package.json`, `package-lock.json` | Standardized on npm lockfile (`npm ci`) and removed unused `bun.lock`, `.bench-tmp.ts`, `.eslintrc.json`, `tsconfig.tsbuildinfo`, duplicate root `favicon.ico`, and unused `firebase-tools`. |
