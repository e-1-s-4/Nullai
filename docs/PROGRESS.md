# Null AI — Engineering Progress & Benchmarks

## 1. Environment & Hardware Record

| Property | Value |
|---|---|
| **OS / Kernel** | Linux `4.19.0-gvisor` (`x64`) |
| **CPU / RAM** | 4 virtual cores, `12.0 GB` RAM (`cpu` model string masked by sandbox) |
| **GPU / WebGPU** | No physical GPU adapter (`navigator.gpu.requestAdapter()` returns `null`, Chromium logs `No available adapters.`) |
| **Node.js** | `v22.23.5` |
| **Browser Verified** | Headless Chromium (`playwright-cli 0.1.22`) against static production export (`out/` on `127.0.0.1:4173`) |
| **Model & Commit** | `opencerebral/Boris-2-Think` (`4342d623a1c00fa62fbe86ced96cf384c2b4c876`) |
| **Pinned Download Size** | `580,996,179` bytes (`~581.0 MB` / `554.08 MiB` across 5 files) |
| **Active Verified Backend** | `wasm-cpu` (`float32` everywhere, KV cache + 2-slot `canon` history, WebAssembly `f32x4` SIMD) |
| **Hardware WebGPU Status** | **UNVERIFIED** in sandbox (no GPU hardware); see `docs/MANUAL_TESTING.md` and `/diagnostics` |

---

## 2. Gate G2 — PyTorch FP32 Reference Parity (Node `tsx --test`)

Command:
```bash
npm run test:parity
```

Observed results across all 12 reference fixtures (`public/fixtures/diagnostics-fixtures.json` & `public/fixtures/full-logits.bin`, KV cache enabled, greedy `temperature = 0`):

- **Model Load Time (cold from `.cache/boris2/model.safetensors`)**: `1,394 ms`

| Fixture | Teacher-Forced Max Diff | Teacher-Forced Mean Diff | Full-Vocab Max Diff (3 steps) | Greedy Tokens | Speed (`tok/s`) | Status |
|---|---|---|---|---|---|---|
| `acceptance` | `9.20e-5` | `8.89e-6` | `1.40e-4` | `44/44` (EXACT) | `17.0` | PASS |
| `basic_arithmetic` | `8.77e-5` | `1.09e-5` | `9.10e-5` | `28/28` (EXACT) | `15.9` | PASS |
| `multi_step_arithmetic` | `2.14e-4` | `9.54e-6` | — | `56/56` (EXACT) | `13.9` | PASS |
| `word_problem` | `8.01e-5` | `9.67e-6` | — | `56/56` (EXACT) | `12.8` | PASS |
| `simple_logic` | `1.17e-4` | `9.53e-6` | — | `31/31` (EXACT) | `14.5` | PASS |
| `factual` | `1.16e-4` | `1.04e-5` | — | `22/22` (EXACT) | `16.7` | PASS |
| `short_prompt` | `8.96e-5` | `1.04e-5` | — | `28/28` (EXACT) | `17.2` | PASS |
| `long_prompt` | `1.40e-4` | `1.01e-5` | — | `103/103` (EXACT) | `12.3` | PASS |
| `near_context_limit` (`1683` prompt tok) | `1.13e-4` | `3.42e-5` | — | `22/22` (EXACT) | `3.6` | PASS |
| `empty_think_cause_effect` | `8.39e-5` | `8.24e-6` | `6.25e-5` | `37/37` (EXACT) | `15.4` | PASS |
| `empty_think_reading` | `8.96e-5` | `8.14e-6` | — | `37/37` (EXACT) | `17.1` | PASS |
| `stop_behavior` | `9.39e-5` | `1.10e-5` | — | `39/39` (EXACT) | `17.9` | PASS |

- **Additional Parity Checks**:
  - KV-cached vs uncached equivalence (`kvMax < 1e-5`): **PASS** across all fixtures.
  - Stop string `<|im_end|>`, `maxNewTokens = 5` length limit (`finishReason === 'length'`), and cooperative mid-stream abort (`finishReason === 'abort'`): **PASS**.
  - Total parity runtime: `218,903 ms`.

---

## 3. Browser E2E Performance (Headless Chromium, `wasm-cpu` F32, KV Cache Enabled)

Measured in Headless Chromium inside Web Worker (`workers/inference.worker.ts`) reading directly from OPFS (`FileSystemSyncAccessHandle`):

- **Acceptance Prompt** (`"Tom has 3 boxes with 6 pencils each. He gives away 5 pencils. How many are left?"`, 44 generated tokens, output `13`): `15.9–16.4 tok/s` (`~4s` total).
- **Short Arithmetic** (`"What is 15 + 27?"` / `"What is 25 + 17?"`, 28 generated tokens, output `42`): `16.1–17.7 tok/s` (`~3s` total).
- **Multi-turn Prompt** (4-message context, 16 generated tokens): `13.3–14.4 tok/s`.
- **KV Cache Decision**: Enabled by default (`kvCacheEnabled: true`) on both WebGPU and CPU/WASM, maintaining exact equivalence (`< 1e-5` F32 diff vs uncached) and a 2-slot `qkvHist` ring buffer per layer for the 3-tap causal `canon` convolution.

---

## 4. Known Defects Fixed During Verification

1. **Build, CI & Typecheck Fixes (`package.json`, `.github/workflows/static.yml`, `types/webgpu.d.ts`, `tests/inference-parity.test.ts`)**: Set `NODE_ENV=production next build` in `package.json` so static exports succeed reliably regardless of ambient environment `NODE_ENV`; replaced the stray Jekyll Pages workflow with a full Next.js static export CI pipeline (`npm ci`, `npm run lint`, `npx tsc --noEmit`, `npm test`, `npm run build`, `./out` deploy); declared `GPUQueue.onSubmittedWorkDone` and fixed TypeScript narrowing in parity tests.
2. **WebGPU, CPU Engine & Worker Resilience (`lib/inference/boris2-webgpu.ts`, `lib/inference/boris2-cpu.ts`, `workers/inference.worker.ts`)**: Validated required WebGPU adapter limits (`maxStorageBufferBindingSize`, `maxBufferSize`, `maxComputeInvocationsPerWorkgroup`) up front, added GPU prefill `onSubmittedWorkDone()` pacing every 32 tokens, guarded empty prompts, restored `'ready'` engine state after transient non-fatal generation errors, serialized `countTokens` through `enqueueExclusive`, generalized worker re-init recovery, and reported WebGPU diagnostics `kvCacheExact` honestly as `null`.
3. **Downloader, IDB & Import Integrity (`lib/inference/downloader.ts`, `lib/chat/db.ts`, `lib/chat/prompt.ts`, `lib/chat/export-import.ts`, `lib/chat/search.ts`)**: Made 578 MB OPFS SHA-256 verification abortable, fast-retried HTTP `416` range mismatches, enforced strict `spec.sizeBytes` chunk write bounds, cleared stale `dbPromise` on IndexedDB error/blocking/termination, clamped oversized system prompts to `50%` of context budget, rejected orphan root nodes / duplicate `rootNodeIds`, clamped Markdown-imported titles to `300` chars, and sorted search highlight terms longest-first.
4. **Chat Store, Streaming Durability & Conversation Lifecycle (`lib/store/app-store.ts`)**: Added inline conversation rename (`renameConversation`), aborted active generation when deleting the currently streaming conversation, added a `1200ms` timer-backed IDB checkpoint fallback for background tabs, and guaranteed streaming flag cleanup in `finally`.
5. **UI, Accessibility, Motion & Offline PWA (`components/*`, `app/diagnostics/page.tsx`, `app/about/page.tsx`, `public/sw.js`)**: Added `motion/react` transitions on modals, mobile backdrop, and `<think>` drawers; added inline sidebar rename, `"Use CPU / WASM"` & `"Clear incomplete cache"` recovery actions on First-Run, `aria-live="off"` + concise polite status on streaming messages, WAI-ARIA `combobox`/`listbox` semantics on `SearchModal`, `aria-pressed` toggles on `SettingsModal`, `>=36–44px` hit targets and `focus-visible` outlines, and bumped `public/sw.js` to `null-ai-shell-v4` precaching exact static `.html`/`.txt` export files with `.html` offline navigation fallback.
