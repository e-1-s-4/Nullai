# Null AI Repository Audit

**Branch:** `fix/nullai-overhaul` (branched from `7b6f562`)  
**Previous Pass:** `overhaul/nullai` (`b6cd276` -> `7b6f562`)  
**Supported Models (Fixed):**
1. `MinimaLabs/KLM-1.6` (99M hybrid Gated DeltaNet-2 + GQA + Block AttnRes; commit `8fabc98abe194f7450cf19ed743caa7e85a4e5b0`)
2. `opencerebral/Boris-2-Think` (144M reasoning ChatML LM; commit `4342d623a1c00fa62fbe86ced96cf384c2b4c876`)
3. `opencerebral/Boris-2` (144M base language model; commit `118661fe24f6234eaaad7b71324cfb146de46764`)

---

## Executive Summary

Null AI has a strong local-first foundation (clean TypeScript WebGPU/WASM FP32 backends, full byte-level BPE tokenizer, IndexedDB persistence, OPFS model storage, and offline-first KaTeX/highlight.js/font bundling). Pass 1 (`C1–C3`, `H1–H4`, `M1–M2`, `L1`) resolved WebGPU shader indexing (`g1Bias[idx]`), HTTP `206 Content-Range` validation, out-of-range token guards, Compare mode timing isolation, Zustand selector storms, and base-model continuation mode.

The deep-pass audit (`fix/nullai-overhaul`) uncovered and resolved **six additional high-impact areas (`C4–C5`, `H5–H6`, `M3–M4`, `L2`)** plus four runtime/deployment issues surfaced during live Chromium Playwright E2E and GitHub Pages offline testing (`M5–M8`):

All findings below are tracked by unique ID and severity.

---

## Findings & Remediation Log

### CRITICAL

#### C1. `KLM 1.6` WebGPU GDN Output-Norm Shader Wrong `g1Bias` Indexing *(Resolved in `7b6f562`)*
- **File:** `lib/inference/klm-webgpu.ts` (`WGSL_GDN_ONORM`)
- **Fix Applied:** Indexed `g1Bias[idx]` across all 4 GDN heads and added regression assertion in `tests/klm-model.test.ts`.

#### C2. Misaligned Hugging Face Model Capabilities & Base Continuation Mode *(Resolved in `7b6f562`, extended in `C4`)*
- **Files:** `lib/model/manifest.ts`, `lib/chat/db.ts`

#### C3. Critical Documentation Drift *(Resolved in `7b6f562`, refreshed in `fix/nullai-overhaul`)*
- **Files:** `README.md`, `NOTICE`, `docs/*.md`

#### C4. Model Card vs. `generation_config.json` Decoding Alignment & `topK`/`seed` Metadata *(Resolved in `fix/nullai-overhaul`)*
- **Files:** `lib/model/manifest.ts`, `components/SettingsModal.tsx`, `components/FirstRunScreen.tsx`
- **Fix Applied:**
  - Aligned `BORIS2_THINK_MANIFEST` and `BORIS2_MANIFEST` defaults with Hugging Face Model Card recommended greedy usage (`doSample: false, temperature: 0, topP: 1.0, topK: 0, repetitionPenalty: 1.0, seed: null`, `maxNewTokens: 200` / `40`), while retaining `generationConfigDefaults` (`temp=0.7/512t` and `temp=0.8/128t`) behind a one-click **Apply HF `generation_config`** button in Settings and keeping `KLM_1_6_MANIFEST` on `doSample: true, temp=0.7, top_p=0.9, max=200`.
  - Added per-field `provenance` (`model_card | generation_config | app_default`) and live `"HF Preset"` / `"Modified"` badges.

#### C5. PyTorch FP32 Reference Parity Covered `Boris-2-Think` Only *(Resolved in `fix/nullai-overhaul`)*
- **Files:** `scripts/generate-reference.py`, `workers/inference.worker.ts`, `app/diagnostics/page.tsx`, `tests/inference-parity.test.ts`, `public/sw.js`
- **Fix Applied:**
  - Generated real PyTorch FP32 reference fixtures and full logits binaries for all 3 models (`boris-2-think` 12 prompts, `boris-2` 6 prompts, `klm-1.6` 6 prompts, including `<eos>` boundary reset and near-context-limit prompts).
  - Updated `workers/inference.worker.ts` and `app/diagnostics/page.tsx` to execute PyTorch FP32 parity against all 3 models (fixing `referenceStoppedEarly` token-cap overshoot when PyTorch stopped cleanly at `max_new_tokens`).

---

### HIGH

#### H1. HTTP `206 Partial Content` Resume Corruption & Premature Cache Marker Deletion *(Resolved in `7b6f562`)*
#### H2. WebGPU/CPU Inference Bounds Checking, NaN Argmax & Disposal Safety *(Resolved in `7b6f562`)*
#### H3. Incoherent Base-Model Prompting, Missing "Continue" Action & Silent Swarm Overrides *(Resolved in `7b6f562`)*
#### H4. Compare Mode Shared Timer Bug & Store Subscription Re-Render Storms *(Resolved in `7b6f562`)*

#### H5. Incomplete Decoder (`doSample`, `topK`, Deterministic `seed`, Tail Probability `p > 0`) *(Resolved in `fix/nullai-overhaul`)*
- **Files:** `lib/inference/sampling.ts`, `lib/inference/types.ts`, `lib/inference/boris2-cpu.ts`, `lib/inference/boris2-webgpu.ts`, `lib/inference/klm-cpu.ts`, `lib/inference/klm-webgpu.ts`
- **Fix Applied:** Implemented `doSample`, `topK` pre-filtering prior to `topP` nucleus cutoff, `p > 0` probability support, and deterministic Mulberry32 `createSeededRandom(seed)` initialized per generation across all 4 CPU/WebGPU engines.

#### H6. Flat Single-Model Settings Leak, `40`-Token Stepper & Strict Import Schema *(Resolved in `fix/nullai-overhaul`)*
- **Files:** `lib/chat/db.ts`, `lib/chat/tree.ts`, `lib/chat/export-import.ts`, `lib/store/app-store.ts`, `components/SettingsModal.tsx`, `components/ChatWorkspace.tsx`
- **Fix Applied:**
  - Upgraded IndexedDB to `DB_VERSION = 4` (`modelConfigs: Record<ModelId, ModelGenerationConfig>`), with clean `v1/v2/v3 -> v4` migration and clamping.
  - Adjusted `maxNewTokens` sliders to `min={16} step={8}`, exposed `Greedy / Sampling`, `Top-k`, and `Seed` controls, and extended strict `MetadataSchema` in `export-import.ts`.

---

### MEDIUM

#### M1. UI Copy, Left-Border Stripes, Focus Traps, Tool Attribution & Mobile Overflow *(Resolved in `7b6f562`)*
#### M2. Repository Hygiene, `bun.lock` Cleanup & GitHub Actions Workflow *(Resolved in `7b6f562`)*

#### M3. OPFS Download Concurrency Guard & Agent Swarm Parameter Forwarding *(Resolved in `fix/nullai-overhaul`)*
- **Files:** `lib/inference/downloader.ts`, `lib/inference/agent-swarm.ts`, `workers/inference.worker.ts`
- **Fix Applied:** Added per-model `navigator.locks.request('null-ai-opfs-download-' + manifest.id, { ifAvailable: true })` and forwarded `doSample`, `topK`, and deterministic per-agent seeds (`seed + i * 101`) through `runAgentSwarm()`.

#### M4. Live Browser E2E, Offline SW Reload & Visual Regression Suite *(Resolved in `fix/nullai-overhaul`)*
- **Files:** Playwright E2E checks & `docs/screenshots/`
- **Fix Applied:** Executed Chromium Playwright E2E across all 3 models (`wasm-cpu`), Settings persistence, branching, Continue, Compare mode, Search, JSON export, multi-tab lock warning, responsive viewports (`1440x900`, `1024x768`, `768x1024`, `390x844`), offline SW reload under `/Nullai/`, and `/diagnostics/` in-browser PyTorch FP32 parity (`22` screenshots saved in `docs/screenshots/`). *(Hardware WebGPU remains `UNVERIFIED` due to lack of physical GPU adapter in container.)*

#### M5. GitHub Pages `NEXT_PUBLIC_BASE_PATH` Missing from Client Bundle *(Discovered & Resolved in `fix/nullai-overhaul`)*
- **Files:** `next.config.ts`, `package.json`
- **Root Cause:** Building with `GITHUB_PAGES=true` set Next.js `basePath: '/Nullai'` at build time without exposing `NEXT_PUBLIC_BASE_PATH` to client components, causing `withBasePath('/sw.js')` and `/diagnostics/` fixture fetches to request `/sw.js` (404) instead of `/Nullai/sw.js`.
- **Fix Applied:** Exported `env: { NEXT_PUBLIC_BASE_PATH: basePath }` in `next.config.ts` and updated `package.json` `build:gh-pages`. Verified `/Nullai/sw.js` registration + offline reloads via Playwright.

#### M6. OPFS `FileSystemSyncAccessHandle.write()` Quota / Overflow Handling *(Discovered & Resolved in `fix/nullai-overhaul`)*
- **File:** `lib/inference/downloader.ts`
- **Root Cause:** Under constrained OPFS quota (observed when exceeding ~774 MB in incognito RAM quota), Chromium's `access.write()` returned `0xFFFFFFFF` (`4294967295`) without throwing, and `access.truncate(0)` ran before formatting `Size mismatch: got ${access.getSize()}` (always logging `got 0`).
- **Fix Applied:** Check `written !== byteLength` immediately after `access.write(...)` to raise a clear non-retrying quota error, and capture `actualSize = access.getSize()` before `access.truncate(0)`.

#### M7. Async `selectActiveModel()` vs. `downloadAndStart()` State Race *(Discovered & Resolved in `fix/nullai-overhaul`)*
- **File:** `lib/store/app-store.ts`
- **Root Cause:** Fast `Use` -> `Download` clicks could yield on `saveSettingsToDb` / `unload()` and overwrite `engineStatus` back to `uninitialized`.
- **Fix Applied:** Re-validate `settings.activeModelId === modelId`, `!isDownloadingOrLoading`, and `!isGenerating` after async awaits in `selectActiveModel()`.

#### M8. Send/Stop Button Transition Flash & Modal Contrast Polish *(Discovered & Resolved in `fix/nullai-overhaul`)*
- **Files:** `components/ChatWorkspace.tsx`, `components/SearchModal.tsx`, `components/SettingsModal.tsx`
- **Fix Applied:** Added distinct React `key`s (`stop-generation-btn`, `send-message-btn`) to eliminate the 150ms red-to-slate `transition-colors` flash when generation finishes, strengthened modal backdrop/shadow contrast, and changed `SearchModal` input `type="text"` to remove the duplicate native Chromium search clear icon.

---

### LOW

#### L1. Test Suite Expansion *(Resolved in `fix/nullai-overhaul` — 37/37 unit tests + 24/24 parity prompts across 3 models)*
- **Files:** `tests/*.test.ts`, `package.json`

#### L2. `package-lock.json` Synced with `npm ci` *(Resolved in `fix/nullai-overhaul`)*
- **Files:** `package-lock.json`, `.github/workflows/static.yml`


