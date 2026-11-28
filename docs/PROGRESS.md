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
./node_modules/.bin/tsx --test tests/inference-parity.test.ts
```

Observed results across all 12 reference fixtures (`public/fixtures/diagnostics-fixtures.json` & `public/fixtures/full-logits.bin`, KV cache enabled, greedy `temperature = 0`):

- **Model Load Time (cold from `.cache/boris2/model.safetensors`)**: `998 ms`

| Fixture | Teacher-Forced Max Diff | Teacher-Forced Mean Diff | Full-Vocab Max Diff (3 steps) | Greedy Tokens | Speed (`tok/s`) | Status |
|---|---|---|---|---|---|---|
| `acceptance` | `9.20e-5` | `8.89e-6` | `1.40e-4` | `44/44` (EXACT) | `16.7` | PASS |
| `basic_arithmetic` | `8.77e-5` | `1.09e-5` | `9.10e-5` | `28/28` (EXACT) | `18.5` | PASS |
| `multi_step_arithmetic` | `2.14e-4` | `9.54e-6` | — | `56/56` (EXACT) | `17.1` | PASS |
| `word_problem` | `8.01e-5` | `9.67e-6` | — | `56/56` (EXACT) | `16.9` | PASS |
| `simple_logic` | `1.17e-4` | `9.53e-6` | — | `31/31` (EXACT) | `17.0` | PASS |
| `factual` | `1.16e-4` | `1.04e-5` | — | `22/22` (EXACT) | `18.5` | PASS |
| `short_prompt` | `8.96e-5` | `1.04e-5` | — | `28/28` (EXACT) | `18.9` | PASS |
| `long_prompt` | `1.40e-4` | `1.01e-5` | — | `103/103` (EXACT) | `14.2` | PASS |
| `near_context_limit` (`1683` prompt tok) | `1.13e-4` | `3.42e-5` | — | `22/22` (EXACT) | `3.8` | PASS |
| `empty_think_cause_effect` | `8.39e-5` | `8.24e-6` | `6.25e-5` | `37/37` (EXACT) | `18.8` | PASS |
| `empty_think_reading` | `8.96e-5` | `8.14e-6` | — | `37/37` (EXACT) | `17.6` | PASS |
| `stop_behavior` | `9.39e-5` | `1.10e-5` | — | `39/39` (EXACT) | `17.7` | PASS |

- **Additional Parity Checks**:
  - KV-cached vs uncached equivalence (`kvMax < 1e-5`): **PASS** across all fixtures.
  - Stop string `<|im_end|>`, `maxNewTokens = 5` length limit (`finishReason === 'length'`), and cooperative mid-stream abort (`finishReason === 'abort'`): **PASS**.
  - Total parity runtime: `218,463 ms`.

---

## 3. Browser E2E Performance (Headless Chromium, `wasm-cpu` F32, KV Cache Enabled)

Measured in Headless Chromium inside Web Worker (`workers/inference.worker.ts`) reading directly from OPFS (`FileSystemSyncAccessHandle`):

- **Acceptance Prompt** (`"Tom has 3 boxes with 6 pencils each. He gives away 5 pencils. How many are left?"`, 44 generated tokens, output `13`): `15.9–16.4 tok/s` (`~4s` total).
- **Short Arithmetic** (`"What is 15 + 27?"` / `"What is 25 + 17?"`, 28 generated tokens, output `42`): `16.1–17.7 tok/s` (`~3s` total).
- **Multi-turn Prompt** (4-message context, 16 generated tokens): `13.3–14.4 tok/s`.
- **KV Cache Decision**: Enabled by default (`kvCacheEnabled: true`) on both WebGPU and CPU/WASM, maintaining exact equivalence (`< 1e-5` F32 diff vs uncached) and a 2-slot `qkvHist` ring buffer per layer for the 3-tap causal `canon` convolution.

---

## 4. Known Defects Fixed During Verification

1. **WebGPU `device.lost` & Adapter Buffer Limit Guard (`lib/inference/boris2-webgpu.ts`)**: Guarded `device.lost` against normal `unload()` destruction (`reason === 'destroyed'`) and removed `Math.max(128MiB, ...)` clamping on `requestDevice` limits.
2. **Reload Lock & OPFS Sync Handle Race (`lib/inference/client.ts`, `workers/inference.worker.ts`)**: Terminated worker cleanly on `pagehide`/`beforeunload` and added `5 × 200 ms` retry loops around `createSyncAccessHandle()` and `navigator.locks`.
3. **Offline First-Visit Navigation & Font Caching (`public/sw.js`, `components/ChatWorkspace.tsx`)**: Added first-install `skipWaiting()`, precached `/index.txt`, `/diagnostics.txt`, `/about.txt`, added `ignoreSearch: true` offline fallback for Next.js RSC `.txt?_rsc=` fetches, and re-warmed `_next/static/*` resources after `document.fonts.ready`.
4. **Unclosed `<think>` Display Edge Case (`components/MessageItem.tsx`)**: Kept `<think>` expanded by default and rendered a muted status note when generation ends inside `<think>` without a final answer, avoiding passing raw `<think>` tags into `rehype-sanitize`.
5. **Diagnostics Backend-Switch Error Reporting (`lib/store/app-store.ts`, `app/diagnostics/page.tsx`)**: Reset `engineStatus` to `'error'` on load failure and checked `runtimeError` so `"WebGPU only"` accurately surfaces `"No WebGPU adapter found."`.
