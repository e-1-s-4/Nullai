# Null AI — Verification Matrix

**Rules:** Every item below reflects actual code inspection and checks executed against the current codebase (and prior Chromium browser E2E checks from `fix/nullai-overhaul` where noted). Hardware GPU WebGPU execution unavailable inside the headless Linux container is explicitly marked **UNVERIFIED (ENV)**.

---

## 1. Automated Verification (Node CLI, Static Server & Build)

| Area / Check | Status | Evidence |
|---|---|---|
| TypeScript (`npx tsc --noEmit`) | **VERIFIED** | Executed cleanly (`exit 0`, zero errors across all 4 engines, WebGPU `GPUBufferBinding` / `GPUSupportedLimits` types, and store/UI modules). |
| ESLint (`npm run lint`) | **VERIFIED** | Executed cleanly (`exit 0`, zero errors or warnings). |
| Unit Test Suite (`npm test`, 10 suites / 55 tests) | **VERIFIED (54 pass, 0 fail, 1 optional cache skip; 55/55 cached)** | `db-migration.test.ts`, `export-import-search.test.ts`, `klm-model.test.ts`, `prompt-and-stream.test.ts`, `sampling.test.ts`, `tokenizer.test.ts` (1 test skips cleanly offline when `.cache/boris2/tokenizer.json` is absent; passes `55/55` when cached), `tools-and-swarm.test.ts`, `tree.test.ts`, `wasm-gemv.test.ts`, and `webgpu-and-optimizations.test.ts` (covers 8× doom-loop cutoff, KLM 32K oversized-cache OOM rejection, pure-reasoning tool omission, unknown-tool recovery, `stopReasonDetail` JSON round-trip, `KLM 1.6 Chat` manifest/YaRN/Swarm batching, multi-`</think>` `tool-parser.ts`, 13 WASM kernels + zero-copy argmax, and WGSL/WebGPU bindings). |
| PyTorch FP32 Parity — `Boris-2-Think` (`npm run test:parity:think`) | **VERIFIED (12/12 prompts)** | Verified sequentially against SHA-256 cached HF weights (`220/220` tokenizer cases; 12/12 prompts pass, `tf_max <= 2.60e-4`, `full_max <= 1.63e-4`, `100%` greedy exact match, stop/length/abort verified). *(Temporary `.cache/` weights deleted after verification.)* |
| PyTorch FP32 Parity — `Boris-2` (`npm run test:parity:boris2`) | **VERIFIED (6/6 prompts)** | Verified sequentially against SHA-256 cached HF weights (`220/220` tokenizer cases; 6/6 prompts pass, `tf_max <= 1.60e-4`, `full_max <= 7.96e-5`, `100%` greedy exact match, stop/length/abort verified). *(Temporary `.cache/` weights deleted after verification.)* |
| PyTorch FP32 Parity — `KLM 1.6` (`npm run test:parity:klm`) | **VERIFIED (6/6 prompts)** | Verified sequentially against SHA-256 cached HF weights (`140/140` tokenizer cases; 6/6 prompts pass, `tf_max <= 4.01e-5`, `full_max <= 3.34e-5`, `100%` greedy exact match, stop/length/abort verified). *(Temporary `.cache/` weights deleted after verification.)* |
| `KLM 1.6 Chat` Runtime Equivalence Spot-Check (`KlmCpuEngine`) | **VERIFIED (Node WASM F32 runtime)** | Executed against pinned SHA-256 verified HF weights: config/generation_config/tokenizer_config match `manifest.ts`; cached vs uncached prefill logits `maxDiff = 2.575e-5` (`< 1e-4`); `cloneKlmCpuCache()` preserves full GDN+conv+attention state (`0` diff); YaRN `>2048` step finite; greedy determinism, seeded reproducibility, and `scoreOptions` verified. *(No PyTorch FP32 fixture parity claimed for `KLM 1.6 Chat`.)* |
| Static Exports (`npm run build` & `npm run build:gh-pages`) | **VERIFIED** | Both root (`/`) and GitHub Pages (`/Nullai/`) Next.js static exports compile cleanly (`exit 0`). |
| Static Server & `<meta>` CSP Check (`scripts/serve-static.mjs`, `playwright-cli`) | **VERIFIED** | Served `/Nullai/` export locally: HTTP `200` on `/Nullai/`, `/Nullai/about/`, `/Nullai/diagnostics/`, `/Nullai/404.html`, `/Nullai/sw.js` (`null-ai-shell-v11`), and `/Nullai/manifest.json`; verified `<meta http-equiv="Content-Security-Policy">` in exported HTML and zero CSP or runtime console errors in headless Chromium across `/Nullai/`, `/Nullai/diagnostics/`, and `/Nullai/about/`. |

---

## 2. Live Chromium Browser Verification (`wasm-cpu` Backend, Baseline `fix/nullai-overhaul`)

| Area / Check | Status | Evidence |
|---|---|---|
| GitHub Pages `/Nullai/` Routing, Responsive Viewports & Offline SW Reload | **VERIFIED (baseline; shell refreshed to `v11`)** | Verified `/Nullai/`, `/Nullai/about/`, `/Nullai/diagnostics/` across `1440x900`, `1024x768`, `768x1024`, `390x844` (`scrollWidth <= innerWidth`), active `sw.js`, and offline page reloads (`context.setOffline(true)`). Current pass re-verified `/Nullai/`, `/Nullai/about/`, `/Nullai/diagnostics/` rendering + `<meta>` CSP at `1440x900` (`null-ai-shell-v11`). |
| Settings Persistence (`DB_VERSION = 4`), HF Presets & Themes | **VERIFIED (baseline)** | Verified Light/Dark switching, `Apply HF generation_config` (`Modified`), `seed=42`, per-model persistence across reload (`Boris-2` custom Q&A isolated from `Boris-2-Think` & `KLM 1.6`), and `Reset to HF Model Card`. |
| End-to-End Inference, `<think>`, Branching, Continue & Compare (`wasm-cpu`) | **VERIFIED (baseline)** | Verified OPFS streaming download + SHA-256 verification for the 3 fixture-backed models, `Boris-2-Think` (`10.6 tok/s`, `<think>` accordion), mobile active chat (`390x844`), Edit/branch/Regenerate, `Boris-2` completion + `Continue`, `Boris-2` vs `Boris-2-Think` side-by-side Compare, and `KLM 1.6` Completion + Q&A. |
| Search (`Ctrl+K`), JSON Export (`zod` schema) & Multi-Tab Lock Alert | **VERIFIED (baseline)** | Verified MiniSearch query highlighting, JSON export (5 convs, 13 nodes with `doSample`/`topK`/`seed` metadata), and `MULTI_TAB_LOCK` alert banner in Tab 2. |
| In-Browser `/diagnostics/` Parity Suite (`KLM 1.6`, `wasm-cpu`) | **VERIFIED (baseline)** | Passed in Chromium against bundled PyTorch FP32 fixtures: `140/140` tokenizer, `TF Max Diff <= 6.27e-5`, `Full Logits <= 4.25e-5`, `Top-1 100.0%`, `Greedy EXACT` across all 6 prompts, `Stop/Abort/Context Limit: PASS` (`11.3–17.1 tok/s`). |
| Visual Inspection (`docs/screenshots/`) | **VERIFIED (baseline + current first-run desktop)** | `22` baseline screenshots plus current `/Nullai/` first-run desktop screenshot visually inspected via `playwright-cli`. |

---

## 3. Environment-Limited Items (Require Physical Desktop GPU / Live Browser Re-Run)

| Area / Check | Status | Reason / Next Step |
|---|---|---|
| Hardware WebGPU WGSL Execution (`boris2-webgpu.ts`, `klm-webgpu.ts`) | **UNVERIFIED (ENV)** | Headless Linux container has no physical GPU adapter (`navigator.gpu.requestAdapter() === null`). Verify manually on desktop Chrome/Edge v113+ via Settings backend switch (`WebGPU` vs `CPU / WASM`) and `/diagnostics/` following `docs/MANUAL_TESTING.md`. |
| Interactive Live Browser OPFS/SW Download E2E for `KLM 1.6 Chat` & Final Polish UI Flows | **PENDING LIVE BROWSER CHECK** | Core math/runtime/prompt/memory/doom-loop/tool behaviors are verified via Node (`54/55` offline + `55/55` cached + `KLM 1.6 Chat` runtime check), while live Chrome/Edge interactive OPFS download of `KLM 1.6 Chat`, `/think` vs `/no_think` toggle, Settings backend switch, 8× doom-loop amber UI banner, and `/diagnostics/` native self-check remain to be walked through interactively per `docs/MANUAL_TESTING.md`. |
