# Null AI — Verification Matrix

**Rules:** Every item below reflects actual code inspection and checks executed on branch `overhaul/nullai`. Anything requiring hardware or external caches unavailable inside the build container is marked explicitly as **UNVERIFIED (ENV)**.

---

## 1. Automated Verification (Build Container)

| Area / Check | Status | Evidence |
|---|---|---|
| ESLint (`npm run lint`) | **VERIFIED** | Executed on `overhaul/nullai` (`exit 0`, zero warnings/errors). |
| TypeScript (`npx tsc --noEmit`) | **VERIFIED** | Executed on `overhaul/nullai` (`exit 0`). |
| Unit Test Suite (`npm test`, 9 suites / 35 tests) | **VERIFIED (34 pass, 1 skip)** | `tests/db-migration.test.ts`, `tests/export-import-search.test.ts`, `tests/klm-model.test.ts`, `tests/prompt-and-stream.test.ts`, `tests/sampling.test.ts`, `tests/tokenizer.test.ts` (1 skip: `.cache/boris2/tokenizer.json` absent), `tests/tools-and-swarm.test.ts`, `tests/tree.test.ts`, `tests/wasm-gemv.test.ts`. |
| KLM `WGSL_GDN_ONORM` indexing & CPU forward pass (`tests/klm-model.test.ts`) | **VERIFIED** | Synthetic KLM Safetensors I32/I64/F32 load + cached == uncached equivalence across EOS boundary + shader `g1Bias[idx]` assertion pass. |
| IndexedDB `v1/v2 -> v3` migration & per-model HF presets (`tests/db-migration.test.ts`) | **VERIFIED** | Preserves conversations/nodes, populates `modelConfigs`, resolves HF presets + provenance, keeps `enableWebTools: false` default. |
| Prompt injection guard, Continuation, Tools, SSRF & Swarm (`tests/prompt-and-stream.test.ts`, `tests/tools-and-swarm.test.ts`) | **VERIFIED** | Neutralizes ChatML/EOS delimiters, verifies `buildContinuePrompt`, SSRF IP/host blocks, calculator expressions, `<tool_call>` parsing, and base-model swarm safety. |
| WASM SIMD `f32x4` & `argmaxLogits` (`tests/wasm-gemv.test.ts`, `tests/sampling.test.ts`) | **VERIFIED** | Exact F32 parity vs JS reference and safe handling of `NaN`/`Infinity`/top-p/repetition penalty. |
| HTTP `206 Content-Range` validation (`tests/klm-model.test.ts`) | **VERIFIED** | `parseContentRange` strictly validates offset/total bounds. |
| Static Builds (`npm run build` & `npm run build:gh-pages`) & Static Server (`scripts/serve-static.mjs`) | **VERIFIED** | Both `/` and `/Nullai/` static exports build and serve `/`, `/about/`, `/diagnostics/`, `manifest.json`, and `sw.js` cleanly. |

---

## 2. Environment-Limited Items (Require Desktop Browser / Downloaded Weights)

| Area / Check | Status | Reason / Next Step |
|---|---|---|
| Full `Boris-2-Think` PyTorch Parity (`npm run test:parity`) | **UNVERIFIED (ENV)** | `.cache/boris2/` safetensors weights not downloaded inside container; run `npm run test:parity` in an environment with network/weight cache. |
| Live HF `206` OPFS Download + Multi-Tab `navigator.locks` | **UNVERIFIED (ENV)** | Implemented & static-verified; exercise live HF download + Cancel/Resume in Chrome/Edge via `docs/MANUAL_TESTING.md`. |
| Hardware WebGPU WGSL Execution (`boris2-webgpu.ts`, `klm-webgpu.ts`) | **UNVERIFIED (ENV)** | Container has no GPU (`navigator.gpu` unavailable); verify on desktop Chrome/Edge v113+ via `/diagnostics/`. |
| Live Browser Offline SW Update (`null-ai-shell-v8`) & Mobile Viewport Render | **UNVERIFIED (ENV)** | Responsive Tailwind breakpoints (`360px`/`768px`/`1280px`) and SW fallback implemented; verify live visual layout & DevTools Offline reload in Chrome/Edge. |
