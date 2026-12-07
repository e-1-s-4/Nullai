# Null AI — Verification Matrix

**Rules:** Every item below reflects actual code inspection and checks executed on branch `fix/nullai-overhaul`. Hardware GPU WebGPU execution unavailable inside the headless Linux container is explicitly marked **UNVERIFIED (ENV)**.

---

## 1. Automated Verification (Node CLI & Build)

| Area / Check | Status | Evidence |
|---|---|---|
| TypeScript (`npx tsc --noEmit`) | **VERIFIED** | Executed on `fix/nullai-overhaul` (`exit 0`, zero errors). |
| ESLint (`npm run lint`) | **VERIFIED** | Executed on `fix/nullai-overhaul` (`exit 0`, zero warnings/errors). |
| Unit Test Suite (`npm test`, 10 suites / 37 tests) | **VERIFIED (37/37 pass)** | `db-migration.test.ts`, `export-import-search.test.ts`, `klm-model.test.ts`, `prompt-and-stream.test.ts`, `sampling.test.ts`, `tokenizer.test.ts` (full `boris2` tokenizer parity included), `tools-and-swarm.test.ts`, `tree.test.ts`, `wasm-gemv.test.ts`. |
| PyTorch FP32 Parity — `Boris-2-Think` (`npm run test:parity:think`) | **VERIFIED (12/12 prompts)** | `220/220` tokenizer cases pass; all 12 prompts match PyTorch FP32 (`tf_max <= 2.25e-4`, `full_max <= 1.47e-4`, `100%` greedy exact token match; stop/length/abort verified). |
| PyTorch FP32 Parity — `Boris-2` (`npm run test:parity:boris2`) | **VERIFIED (6/6 prompts)** | `220/220` tokenizer cases pass; all 6 prompts match PyTorch FP32 (`tf_max <= 1.18e-4`, `full_max <= 5.72e-5`, `100%` greedy exact `40/40`, `32/32`, `24/24`; stop/length/abort verified). |
| PyTorch FP32 Parity — `KLM 1.6` (`npm run test:parity:klm`) | **VERIFIED (6/6 prompts)** | `140/140` tokenizer cases pass; all 6 prompts match PyTorch FP32 (`tf_max <= 6.27e-5`, `full_max <= 4.25e-5`, `100%` greedy exact `40/40`, `24/24`; stop/length/abort verified). |
| Static Exports (`npm run build` & `npm run build:gh-pages`) | **VERIFIED** | Both `/` and `/Nullai/` static exports build cleanly (`NEXT_PUBLIC_BASE_PATH` propagated to client bundles). |

---

## 2. Live Chromium Browser Verification (`wasm-cpu` Backend, Zero Console/Page Errors)

| Area / Check | Status | Evidence |
|---|---|---|
| GitHub Pages `/Nullai/` Routing, Responsive Viewports & Offline SW Reload | **VERIFIED** | Verified `/Nullai/`, `/Nullai/about/`, `/Nullai/diagnostics/` across `1440x900`, `1024x768`, `768x1024`, `390x844` (`scrollWidth <= innerWidth`), active `sw.js` (`null-ai-shell-v9`), and offline page reloads (`context.setOffline(true)`). |
| Settings Persistence (`DB_VERSION = 4`), HF Presets & Themes | **VERIFIED** | Verified Light/Dark switching, `Apply HF generation_config` (`Modified`), `seed=42`, per-model persistence across reload (`Boris-2` custom Q&A isolated from `Boris-2-Think` & `KLM 1.6`), and `Reset to HF Model Card`. |
| End-to-End Inference, `<think>`, Branching, Continue & Compare (`wasm-cpu`) | **VERIFIED** | Verified OPFS streaming download + SHA-256 verification for all 3 pinned models, `Boris-2-Think` (`10.6 tok/s`, `<think>` accordion + `13`), mobile active chat (`390x844`), Edit/branch/Regenerate, `Boris-2` completion + `Continue`, `Boris-2` vs `Boris-2-Think` side-by-side Compare, and `KLM 1.6` Completion + Q&A. |
| Search (`Ctrl+K`), JSON Export (`zod` schema) & Multi-Tab Lock Alert | **VERIFIED** | Verified MiniSearch query highlighting, JSON export (5 convs, 13 nodes with `doSample`/`topK`/`seed` metadata), and `MULTI_TAB_LOCK` alert banner in Tab 2. |
| In-Browser `/diagnostics/` Parity Suite (`KLM 1.6`, `wasm-cpu`) | **VERIFIED** | Passed in Chromium against bundled PyTorch FP32 fixtures: `140/140` tokenizer, `TF Max Diff <= 6.27e-5`, `Full Logits <= 4.25e-5`, `Top-1 100.0%`, `Greedy EXACT` across all 6 prompts, `Stop/Abort/Context Limit: PASS` (`11.3–17.1 tok/s`). |
| Visual Inspection (`docs/screenshots/`) | **VERIFIED** | `22` screenshots visually inspected via `view_file`; resolved Send/Stop button transition flash, modal contrast separation, and duplicate native search clear button. |

---

## 3. Environment-Limited Items (Require Physical Desktop GPU)

| Area / Check | Status | Reason / Next Step |
|---|---|---|
| Hardware WebGPU WGSL Execution (`boris2-webgpu.ts`, `klm-webgpu.ts`) | **UNVERIFIED (ENV)** | Headless Linux container has no physical GPU adapter (`navigator.gpu.requestAdapter() === null`). Verify manually on desktop Chrome/Edge v113+ via `/diagnostics/` following `docs/MANUAL_TESTING.md`. |
