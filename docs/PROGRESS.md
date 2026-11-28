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

1. **WebGPU Command Submission & Resource Cleanup (`lib/inference/boris2-webgpu.ts`)**: Pre-baked per-layer/global `GPUBindGroup`s and immutable param uniform buffers to issue 1 command encoder + 1 `queue.submit()` per decoded token, added cooperative yields during long prefills, and ensured full buffer cleanup on load failure and unload.
2. **Worker Queue Serialization, Lock Cleanup & WebGPU Fail-Fast (`workers/inference.worker.ts`, `lib/inference/client.ts`, `app/diagnostics/page.tsx`)**: Serialized worker operations without blocking `abort`/`getStatus`/`countTokens`, prevented tab-lock leaks on load failure, rejected explicit `webgpu` selection before downloading 581 MB when no adapter exists, and preserved browser bfcache on persisted `pagehide`.
3. **Downloader & Parser Resilience (`lib/inference/downloader.ts`, `lib/inference/safetensors.ts`)**: Fast-failed non-416 HTTP 4xx errors, handled HTTP `416` range mismatches cleanly, flushed OPFS handles in `finally`, and rejected negative/inverted/out-of-bounds safetensors `data_offsets` and prototype-pollution tensor keys.
4. **Chat Store, Prompt Error Handling & Streaming Durability (`lib/store/app-store.ts`)**: Added StrictMode-safe bootstrap deduplication, wrapped prompt tokenization in `try/catch` (removing silent fallback shims), serialized streaming node saves, mapped `finishReason === 'error'` to `status: 'error'`, and added inline retry & `<think>` duration formatting (`components/MessageItem.tsx`).
5. **Security, Accessibility & Mobile Polish (`components/MarkdownContent.tsx`, `components/SettingsModal.tsx`, `components/SearchModal.tsx`, `components/Sidebar.tsx`, `public/sw.js`, `public/_headers`)**: Blocked protocol-relative `//` Markdown links and rendered rejected links as inert spans, removed inline `style` from sanitized HTML schema, added Settings focus trapping/restoration and `Ctrl+K` Search keyboard navigation, fixed mobile headers on `/about` and `/diagnostics`, and updated `sw.js` cache versioning (`null-ai-shell-v3`).
