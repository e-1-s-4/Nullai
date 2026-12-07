# Null AI — Engineering Progress & Verification Log

## 1. Environment Record

| Property | Value |
|---|---|
| **Branch** | `fix/nullai-overhaul` |
| **OS / Kernel** | Linux `4.19.0-gvisor` (`x64`) |
| **Node.js / npm** | `v22.23.5` / `npm 10.9.9` |
| **Browser Runtime Tested** | Chromium Headless (`chrome-headless-shell`, `wasm-cpu` FP32 backend) |
| **GPU / WebGPU in Container** | No physical GPU adapter (`hasGpu: false`, `navigator.gpu.requestAdapter() === null`) |
| **Local Model Caches (`.cache/`)** | All 3 pinned HF models downloaded & verified (`boris2`, `boris2-base`, `klm-1.6`) |

---

## 2. Milestones Completed (`fix/nullai-overhaul`)

1. **Full Repository Audit (`docs/AUDIT.md`):** Identified and resolved `C4–C5`, `H5–H6`, `M3–M4`, `L1–L2`, plus four live-E2E bugs (`M5–M8`).
2. **HF Model Card Preset & Provenance Alignment (`lib/model/manifest.ts`, `components/SettingsModal.tsx`):**
   - Aligned `BORIS2_THINK_MANIFEST` (`doSample=false, temp=0, max=200`) and `BORIS2_MANIFEST` (`doSample=false, temp=0, max=40`) with HF Model Cards, retained `generation_config.json` profiles behind one-click **Apply HF `generation_config`**, kept `KLM_1_6_MANIFEST` on `doSample=true, temp=0.7, top_p=0.9, max=200`, and updated sliders to `min=16, step=8`.
3. **Full PyTorch FP32 Reference Parity Across All 3 Models (`scripts/generate-reference.py`, `fixtures/`, `public/fixtures/`, `tests/inference-parity.test.ts`, `workers/inference.worker.ts`, `app/diagnostics/page.tsx`):**
   - Generated PyTorch FP32 reference JSON bundles and full-vocab logits binaries for `boris-2-think` (12 prompts), `boris-2` (6 prompts), and `klm-1.6` (6 prompts), including `<eos>` boundary resets and near-2048 context limits.
   - Replaced native self-check fallbacks in `/diagnostics/` and `inference.worker.ts` with real 3-model PyTorch parity checks (including exact length-cap handling via `referenceStoppedEarly`).
4. **Decoder (`sampling.ts`) & IndexedDB `v4` Per-Model Persistence (`lib/chat/db.ts`, `lib/chat/export-import.ts`, `lib/inference/agent-swarm.ts`):**
   - Implemented `doSample`, `topK` pre-filtering prior to `topP`, `p > 0` probability support, and Mulberry32 `createSeededRandom(seed)` across all 4 CPU/WebGPU engines and `runAgentSwarm()`.
   - Upgraded IndexedDB to `DB_VERSION = 4` (`modelConfigs` per model ID, non-destructive `v1/v2/v3 -> v4` migration), fixed async `selectActiveModel()` race vs `downloadAndStart()`, and extended strict `zod` export validation.
5. **OPFS Download Guards, Service Worker & GitHub Pages `/Nullai/` Fixes (`lib/inference/downloader.ts`, `next.config.ts`, `public/sw.js`):**
   - Added per-model `navigator.locks`, `written === byteLength` OPFS write/quota guard (catching Chromium's `0xFFFFFFFF` quota failure cleanly), and pre-truncate `actualSize` reporting.
   - Exported `env: { NEXT_PUBLIC_BASE_PATH: basePath }` in `next.config.ts` so `/Nullai/sw.js` (`null-ai-shell-v9`) and `/Nullai/fixtures/*` resolve properly under GitHub Pages `GITHUB_PAGES=true`.
6. **UI/UX Polish & Visual Inspection (`components/ChatWorkspace.tsx`, `SearchModal.tsx`, `SettingsModal.tsx`):**
   - Fixed Send/Stop button React `key` transition flash, improved modal backdrop/border separation, removed duplicate native Chromium `×` clear button on `SearchModal`, and inspected `22` captured screenshots across viewports and themes (`docs/screenshots/`).

---

## 3. Hardware Environment Scope
- Headless Chromium inside this Linux container exposes no physical WebGPU adapter (`No available adapters` -> `CPU / WASM (no GPU adapter)`). Therefore all browser E2E, Service Worker offline, and `/diagnostics/` runs executed against **real FP32 `wasm-cpu`**, while **`boris2-webgpu.ts` and `klm-webgpu.ts` hardware GPU shader execution remain UNVERIFIED (ENV)** until executed manually on desktop Chrome/Edge (`docs/MANUAL_TESTING.md`).
