# Null AI — Verification Matrix

**Rules:** Every item below reflects actual code inspection and checks executed against the current codebase (and prior browser E2E checks from the `fix/nullai-overhaul` baseline where noted). Hardware GPU WebGPU execution unavailable inside the headless Linux container is explicitly marked **UNVERIFIED (ENV)**.

---

## 1. Automated Verification (Node CLI & Build)

| Area / Check | Status | Evidence |
|---|---|---|
| TypeScript (`npx tsc --noEmit`) | **VERIFIED** | Executed cleanly (`exit 0`, zero errors, including `GPUBufferBinding` typing and 4-model engine modules). |
| ESLint (`npm run lint`) | **VERIFIED** | Executed cleanly (`exit 0`, zero errors or warnings). |
| Unit Test Suite (`npm test`, 10 suites / 51 tests) | **VERIFIED (50 pass, 0 fail, 1 optional cache skip)** | `db-migration.test.ts`, `export-import-search.test.ts`, `klm-model.test.ts`, `prompt-and-stream.test.ts`, `sampling.test.ts`, `tokenizer.test.ts` (1 test skips cleanly when `.cache/boris2/tokenizer.json` is absent), `tools-and-swarm.test.ts`, `tree.test.ts`, `wasm-gemv.test.ts`, and `webgpu-and-optimizations.test.ts` (covers `KLM 1.6 Chat` manifest/YaRN/Swarm batching, multi-`</think>` `tool-parser.ts`, 13 WASM kernels + zero-copy argmax, and WGSL/WebGPU buffer binding optimizations). |
| Static Export (`npm run build`) | **VERIFIED** | Production Next.js static export builds cleanly with zero errors. |
| PyTorch FP32 Parity — `Boris-2-Think` (`npm run test:parity:think`) | **VERIFIED (baseline `fix/nullai-overhaul`: 12/12 prompts)** | Verified against cached HF weights on `fix/nullai-overhaul`: `220/220` tokenizer cases pass; all 12 prompts match PyTorch FP32 (`tf_max <= 2.25e-4`, `full_max <= 1.47e-4`, `100%` greedy exact token match; stop/length/abort verified). *(Requires `.cache/boris2/` HF weights locally to re-run.)* |
| PyTorch FP32 Parity — `Boris-2` (`npm run test:parity:boris2`) | **VERIFIED (baseline `fix/nullai-overhaul`: 6/6 prompts)** | Verified against cached HF weights on `fix/nullai-overhaul`: `220/220` tokenizer cases pass; all 6 prompts match PyTorch FP32 (`tf_max <= 1.18e-4`, `full_max <= 5.72e-5`, `100%` greedy exact `40/40`, `32/32`, `24/24`; stop/length/abort verified). *(Requires `.cache/boris2-base/` HF weights locally to re-run.)* |
| PyTorch FP32 Parity — `KLM 1.6` (`npm run test:parity:klm`) | **VERIFIED (baseline `fix/nullai-overhaul`: 6/6 prompts)** | Verified against cached HF weights on `fix/nullai-overhaul`: `140/140` tokenizer cases pass; all 6 prompts match PyTorch FP32 (`tf_max <= 6.27e-5`, `full_max <= 4.25e-5`, `100%` greedy exact `40/40`, `24/24`; stop/length/abort verified). *(Requires `.cache/klm-1.6/` HF weights locally to re-run.)* |
| GitHub Pages Export (`npm run build:gh-pages`) | **VERIFIED (baseline `fix/nullai-overhaul`)** | `/Nullai/` static export verified with `NEXT_PUBLIC_BASE_PATH` propagated to client bundles and `/Nullai/sw.js`. |

---

## 2. Live Chromium Browser Verification (`wasm-cpu` Backend, Baseline `fix/nullai-overhaul`)

| Area / Check | Status | Evidence |
|---|---|---|
| GitHub Pages `/Nullai/` Routing, Responsive Viewports & Offline SW Reload | **VERIFIED (baseline)** | Verified `/Nullai/`, `/Nullai/about/`, `/Nullai/diagnostics/` across `1440x900`, `1024x768`, `768x1024`, `390x844` (`scrollWidth <= innerWidth`), active `sw.js` (`null-ai-shell-v9`), and offline page reloads (`context.setOffline(true)`). |
| Settings Persistence (`DB_VERSION = 4`), HF Presets & Themes | **VERIFIED (baseline)** | Verified Light/Dark switching, `Apply HF generation_config` (`Modified`), `seed=42`, per-model persistence across reload (`Boris-2` custom Q&A isolated from `Boris-2-Think` & `KLM 1.6`), and `Reset to HF Model Card`. |
| End-to-End Inference, `<think>`, Branching, Continue & Compare (`wasm-cpu`) | **VERIFIED (baseline)** | Verified OPFS streaming download + SHA-256 verification for the 3 fixture-backed models, `Boris-2-Think` (`10.6 tok/s`, `<think>` accordion + `13`), mobile active chat (`390x844`), Edit/branch/Regenerate, `Boris-2` completion + `Continue`, `Boris-2` vs `Boris-2-Think` side-by-side Compare, and `KLM 1.6` Completion + Q&A. |
| Search (`Ctrl+K`), JSON Export (`zod` schema) & Multi-Tab Lock Alert | **VERIFIED (baseline)** | Verified MiniSearch query highlighting, JSON export (5 convs, 13 nodes with `doSample`/`topK`/`seed` metadata), and `MULTI_TAB_LOCK` alert banner in Tab 2. |
| In-Browser `/diagnostics/` Parity Suite (`KLM 1.6`, `wasm-cpu`) | **VERIFIED (baseline)** | Passed in Chromium against bundled PyTorch FP32 fixtures: `140/140` tokenizer, `TF Max Diff <= 6.27e-5`, `Full Logits <= 4.25e-5`, `Top-1 100.0%`, `Greedy EXACT` across all 6 prompts, `Stop/Abort/Context Limit: PASS` (`11.3–17.1 tok/s`). |
| Visual Inspection (`docs/screenshots/`) | **VERIFIED (baseline)** | `22` screenshots visually inspected via `view_file`; resolved Send/Stop button transition flash, modal contrast separation, and duplicate native search clear button. |

---

## 3. Environment-Limited Items (Require Physical Desktop GPU / Live Browser Re-Run)

| Area / Check | Status | Reason / Next Step |
|---|---|---|
| Hardware WebGPU WGSL Execution (`boris2-webgpu.ts`, `klm-webgpu.ts`) | **UNVERIFIED (ENV)** | Headless Linux container has no physical GPU adapter (`navigator.gpu.requestAdapter() === null`). Verify manually on desktop Chrome/Edge v113+ via Settings backend switch (`WebGPU` vs `CPU / WASM`) and `/diagnostics/` following `docs/MANUAL_TESTING.md`. |
| Live Browser E2E for `KLM 1.6 Chat`, Backend Switcher & New Decode Optimizations | **PENDING LIVE BROWSER CHECK** | Unit-tested in Node (`50/51` pass); verify live OPFS download of `KLM 1.6 Chat`, `/think` vs `/no_think` toggle, Settings backend switch, and `/diagnostics/` native self-check in Chrome/Edge per `docs/MANUAL_TESTING.md`. |
