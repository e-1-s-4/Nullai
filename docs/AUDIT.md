# Null AI Repository Audit

**Current Pass:** Null AI Enhancement & Inference Optimization Pass  
**Previous Passes:** `fix/nullai-overhaul` (branched from `7b6f562`) & `overhaul/nullai` (`b6cd276` -> `7b6f562`)  
**Supported Models (Pinned):**
1. `opencerebral/Boris-2-Think` (144M reasoning ChatML LM; commit `4342d623a1c00fa62fbe86ced96cf384c2b4c876`)
2. `opencerebral/Boris-2` (144M base language model; commit `118661fe24f6234eaaad7b71324cfb146de46764`)
3. `MinimaLabs/KLM-1.6` (99M hybrid Gated DeltaNet-2 + GQA + Block AttnRes; commit `8fabc98abe194f7450cf19ed743caa7e85a4e5b0`)
4. `MinimaLabs/KLM-1.6-Chat` (99M hybrid Gated DeltaNet-2 + GQA + Block AttnRes ChatML model with YaRN 32K context; commit `8fb7672abf4334913d92627c1bd2b568e0c7e5c1`)

---

## Executive Summary

Null AI has a local-first architecture combining TypeScript WebGPU/WASM FP32 backends, ByteLevel and KLM regex/special BPE tokenizers, IndexedDB persistence (`DB_VERSION = 4`), OPFS model storage, and offline-first KaTeX/highlight.js/font bundling. Across the `overhaul/nullai` (`C1–C3`, `H1–H4`, `M1–M2`, `L1`), `fix/nullai-overhaul` (`C4–C5`, `H5–H6`, `M3–M8`, `L2`), enhancement (`C6`, `H7–H8`, `M9–M10`, `L3`), and final QA/polish (`M11`, `L4`) passes, the codebase expanded to four pinned Hugging Face models, gained a live `Auto | WebGPU | CPU / WASM` backend switch, fixed multi-`</think>` tool-call parsing and WebGPU buffer typing, hardened 32K KV/scratch memory handling and 8× doom-loop termination, shipped `<meta>` CSP + `null-ai-shell-v11`, and underwent extensive CPU/WASM SIMD and WebGPU WGSL decode and Swarm batch optimizations.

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

#### C6. `KLM 1.6 Chat` Integration, YaRN 32K RoPE Scaling & `/think`/`/no_think` Support *(Resolved in Enhancement Pass)*
- **Files:** `lib/model/manifest.ts`, `lib/chat/prompt.ts`, `lib/inference/klm-cpu.ts`, `lib/inference/klm-webgpu.ts`, `workers/inference.worker.ts`, `app/diagnostics/page.tsx`, `NOTICE`
- **Fix Applied:**
  - Pinned `MinimaLabs/KLM-1.6-Chat` (`klm-1.6-chat`, commit `8fb7672abf4334913d92627c1bd2b568e0c7e5c1`) with YaRN `factor = 16.0` (`2048 -> 32768` context), ChatML `/think` and `/no_think` directive toggles, XML `<tool_call>` parsing, `stopTokenIds: [4097, 2]`, and `suppressedTokenIds: [0, 1, 4100..4159]`.
  - Added native browser ChatML/GDN/KV cache equivalence and determinism checks on `/diagnostics/` when a model does not ship bundled PyTorch logits fixtures.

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

#### H7. Multi-`</think>` Tool-Call Truncation & `GPUBufferBinding` Type Safety *(Resolved in Enhancement Pass)*
- **Files:** `lib/tools/tool-parser.ts`, `types/webgpu.d.ts`
- **Fix Applied:**
  - Switched `extractToolCalls()` to locate the final closing tag via `lastIndexOf('</think>')` (`withoutExtraThinking`) so tool calls emitted after repeated or nested `</think>` tags are preserved cleanly.
  - Corrected `GPUBufferBinding` TypeScript interfaces in `types/webgpu.d.ts` to support explicit byte `offset` and `size` sub-range bindings for concatenated WebGPU buffers.

#### H8. CPU/WASM SIMD & WebGPU WGSL Decode + Swarm Throughput Bottlenecks *(Resolved in Enhancement Pass)*
- **Files:** `lib/inference/wasm-gemv.ts`, `lib/inference/boris2-cpu.ts`, `lib/inference/klm-cpu.ts`, `lib/inference/boris2-webgpu.ts`, `lib/inference/klm-webgpu.ts`, `lib/inference/agent-swarm.ts`
- **Fix Applied:**
  - Expanded bundled WASM SIMD kernels to 13 exported functions (14 exports incl. `memory`): 4-row/2x-K `gemv_f32`, 64-token tiled `gemm_f32`, `headDim=64` attention fast paths, `rmsnorm_f32`, `vec_add_f32`, `vec_add3_f32`, `swiglu_f32`, `mul_sigmoid_f32`, `softmax_f32`, `gdn_recurrence_f32`, `attn_res_mix_f32`, zero-copy `argmax_f32`, WASM-resident decode buffers, and concatenated weights (`gate_up`, `qkv_gate`, `gdnInput`).
  - Upgraded WebGPU kernels to 4-row/WG `vec4<f32>` `WGSL_MATVEC`, 4-step unrolled attention/GDN (`kk`)/AttnRes loops, fused `swiglu_packed`, `GPUBufferBinding` sub-range bindings, pre-created `attnStepFirstUniformBuf`/`attnStepOtherUniformBuf`, pre-allocated host buffers, single-`beginComputePass()` decode/argmax passes, and Swarm batch decoding (`forwardSwarmStepBatchBoris2` / `forwardSwarmStepBatchKlm`).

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

#### M9. User-Selectable Compute Backend Switch (`Auto | WebGPU | CPU / WASM`) *(Resolved in Enhancement Pass)*
- **Files:** `components/SettingsModal.tsx`, `lib/store/app-store.ts`, `lib/chat/db.ts`, `app/diagnostics/page.tsx`
- **Fix Applied:** Exposed a live **Compute Backend** selector (`Auto`, `WebGPU`, `CPU / WASM`) in Settings backed by `preferredBackend` in IndexedDB `v4` (`switchBackend()` reloads cached models onto the requested backend, and disables WebGPU clearly when no adapter or `< 64 MiB` storage limit prevents GPU execution).

#### M10. Documentation Sync Across `README.md` & `/docs/*.md` *(Resolved in Enhancement & Final QA Passes)*
- **Files:** `README.md`, `NOTICE`, `walkthrough.md`, `docs/*.md`
- **Fix Applied:** Updated project documentation to match all 4 pinned models, YaRN 32K context, `/think`/`/no_think` prompts, backend switcher, WASM SIMD / WebGPU WGSL decode optimizations, `<meta>` CSP vs `public/_headers`, `null-ai-shell-v11`, and the `10`-suite / `55`-test verification matrix.

#### M11. Final QA Hardening: 8× Doom-Loop Cutoff, 32K Memory Guards, Tool Omission & GitHub Pages CSP *(Resolved in Final QA Pass)*
- **Files:** `lib/inference/sampling.ts`, `lib/inference/boris2-*.ts`, `lib/inference/klm-*.ts`, `lib/inference/agent-swarm.ts`, `lib/store/app-store.ts`, `lib/chat/tree.ts`, `lib/chat/export-import.ts`, `components/MessageItem.tsx`, `app/layout.tsx`, `public/sw.js`, `types/webgpu.d.ts`
- **Fix Applied:** Added `hasRepetitionDoomLoop(..., 8)` with `stopReasonDetail` UI notice, added tight 32K context memory sizing and OOM guards on CPU & WebGPU, omitted tool schemas for pure-reasoning turns without prior tool history, bounded repeated unknown-tool loop retries, added `<meta>` CSP to `app/layout.tsx`, and bumped `public/sw.js` to `null-ai-shell-v11`.

---

### LOW

#### L1. Test Suite Expansion *(Resolved in `fix/nullai-overhaul` — 37/37 unit tests + 24/24 parity prompts across 3 models)*
- **Files:** `tests/*.test.ts`, `package.json`

#### L2. `package-lock.json` Synced with `npm ci` *(Resolved in `fix/nullai-overhaul`)*
- **Files:** `package-lock.json`, `.github/workflows/static.yml`

#### L3. Test Suite Expanded to 10 Unit Suites / 51 Tests *(Resolved in Enhancement Pass)*
- **Files:** `tests/webgpu-and-optimizations.test.ts`, `tests/*.test.ts`, `package.json`
- **Fix Applied:** Added unit regression tests covering `KLM 1.6 Chat`, YaRN 32K scaling, multi-`</think>` tool extraction, Swarm batch forward passes, 13 WASM SIMD kernels, and WebGPU optimization paths (`50` passing offline, `1` optional `.cache/boris2` HF tokenizer test skipped when cache absent).

#### L4. Final QA Regression Tests & Lockfile Cleanup *(Resolved in Final QA Pass)*
- **Files:** `tests/sampling.test.ts`, `tests/tools-and-swarm.test.ts`, `tests/klm-model.test.ts`, `package-lock.json`
- **Fix Applied:** Removed leftover `bun.lock` and `.bench-tmp.ts`, regenerated `package-lock.json` cleanly via `npm ci`, and expanded `npm test` to **10 unit suites / 55 tests** (`54` pass offline / `1` optional `.cache/boris2` skip, `55/55` when cached) covering `hasRepetitionDoomLoop`, `shouldOmitToolsForPureReasoning`, unknown-tool recovery, `stopReasonDetail` JSON round-trip, and KLM 32K oversized-cache OOM rejection.


