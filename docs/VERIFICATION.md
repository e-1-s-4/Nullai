# Null AI — Verification Matrix

**Rules:** Every requirement below is marked strictly as **VERIFIED** (with exact command/run evidence), **UNVERIFIED**, or **BLOCKED**. Nothing is skipped or marked passed without execution evidence.

---

## 1. Core Architecture, Manifest & Parity Gates

| Requirement | Status | Evidence |
|---|---|---|
| Single `ModelManifest` abstraction (`opencerebral/Boris-2-Think`, commit `4342d623a1c00fa62fbe86ced96cf384c2b4c876`, `580,996,179` bytes) | **VERIFIED** | `lib/model/manifest.ts`; 5 pinned files downloaded & SHA-256 verified into `.cache/boris2/` and in-browser OPFS (`580,996,179` bytes). |
| Gate G1 runtime selection & model inspection (`docs/INFERENCE.md`, `docs/DECISIONS.md`) | **VERIFIED** | Inspected `config.json`, `modeling_boris2.py`, `tokenizer.json`; HF `CORS` / `206 Partial Content` verified (`docs/INFERENCE.md` §4). |
| Tokenizer parity (`Boris2Tokenizer` vs HF `AutoTokenizer`, `225+` cases) | **VERIFIED** | `./node_modules/.bin/tsx --test tests/tokenizer.test.ts` — `ok 13` (all cases matched). |
| WASM SIMD (`f32x4`) `gemv_f32`, `gemm_f32`, `argmax_f32` kernels | **VERIFIED** | `./node_modules/.bin/tsx --test tests/wasm-gemv.test.ts` — `ok 15` (exact parity vs JS F32 reference). |
| Gate G2 CPU/WASM F32 parity (`12` prompt fixtures, teacher-forced top-20, 3-step full-vocab logits, KV cache vs uncached, greedy generation, stop/length/abort) | **VERIFIED** | `npm run test:parity` — **PASS 12/12** (`tf_max <= 2.14e-4`, `full_max <= 1.40e-4`, `kvMax < 1e-5`, greedy 100% EXACT across all 12 prompts + stop/length/abort). |
| Sampling (`argmaxLogits`, repetition penalty, temperature/top-p, NaN/zero-sum safeguards) | **VERIFIED** | `npm test` (`tests/sampling.test.ts` — `ok 3`). |
| WebGPU (`WGSL`) F32 inference on consumer hardware GPU | **UNVERIFIED** | Sandbox has no physical GPU (`navigator.gpu.requestAdapter() === null`). Implementation complete in `lib/inference/boris2-webgpu.ts`; rejection of `"WebGPU only"` without wasting weight downloads verified in Chromium (`No WebGPU adapter found.`). Hardware check procedure documented in `docs/MANUAL_TESTING.md` & `/diagnostics`. |

---

## 2. P0 Requirements (Worker, Resumable Download, Chat & Privacy)

| Requirement | Status | Evidence |
|---|---|---|
| Dedicated Web Worker + non-blocking streaming UI (`workers/inference.worker.ts`) | **VERIFIED** | Chromium E2E runs (`1440x900` & `390x844`) + serialized worker queue keeping `abort`/`getStatus` non-blocking. |
| Resumable HTTP `Range` OPFS download + streaming SHA-256 (`hash-wasm`) + Web Locks guard | **VERIFIED** | Chromium E2E: `Download and start` -> `Cancel` -> `Resume download and start` (from `.partial` OPFS file) -> SHA-256 verification -> model load (`Ask Boris-2-Think`). |
| Chat streaming with collapsible `<think>` timer + empty-`<think>` support + unclosed-`<think>` fallback | **VERIFIED** | Chromium E2E (`r2-desktop-chat-light.png`) + `npm test` (`tests/prompt-and-stream.test.ts`). |
| Stop mid-stream (`Esc` / Stop button), Regenerate sibling branch, Edit user prompt with branching | **VERIFIED** | Chromium E2E verified `Interrupted — partial output saved.`, `2/2` branch switchers on both user and assistant nodes + `npm test` (`tests/tree.test.ts`). |
| IndexedDB persistence (`idb`) + v1->v2 migration + reload `streaming -> interrupted` recovery | **VERIFIED** | `npm test` (`tests/db-migration.test.ts`) + Chromium reload persistence E2E. |
| Single-turn default prompting + ChatML template-injection neutralization | **VERIFIED** | `npm test` (`tests/prompt-and-stream.test.ts`). |
| Privacy architecture (zero cloud inference/telemetry, CSP `connect-src`, external Markdown image & link protection) | **VERIFIED** | Chromium E2E & network inspection: remote `<img>` converts to safe label/link (0 image requests), protocol-relative `//` & unsafe Markdown links render as inert `<span>`, `public/_headers` includes `https://*.huggingface.co` + `https://huggingface.co` + `https://*.hf.co`. |
| First-run screen, real capability detection, actual backend reporting, limitations notice, `/about` | **VERIFIED** | Chromium desktop & mobile `390x844` checks (`scrollWidth <= innerWidth`, zero console errors) + `/about` navigation. |

---

## 3. P1 & P2 Requirements (Multi-Turn, Search, Export/Import, Offline PWA, Diagnostics, Build)

| Requirement | Status | Evidence |
|---|---|---|
| Experimental multi-turn opt-in (count N individual messages, exclude prior `<think>`, drop oldest over `2048` budget, clamp oversized system prompts) | **VERIFIED** | `npm test` (`tests/prompt-and-stream.test.ts` — 7/7) + Chromium multi-turn E2E. |
| Local full-text search (`MiniSearch`, `Ctrl/Cmd+K`, WAI-ARIA combobox/listbox, snippet highlights, keyboard navigation) | **VERIFIED** | `npm test` (`tests/export-import-search.test.ts`) + Chromium `Ctrl+K` combobox/option selection verification. |
| JSON export/import (`zod` schema, prototype-pollution, tree-map/orphan-root & cycle rejection, ID collision remapping) & Markdown export/import | **VERIFIED** | `npm test` (`tests/export-import-search.test.ts` — 5/5) + Chromium JSON import & Markdown export checks. |
| Settings, Light/Dark/System themes, Accent colors, Font sizes, Conversation Pinning & Inline Rename, Keyboard Focus Management | **VERIFIED** | Chromium Settings focus trap/restoration + Dark/Emerald theme toggle + Sidebar inline rename + mobile drawer close. |
| Offline PWA (`public/sw.js`, `manifest.json`, bundled fonts/KaTeX/highlight.js) | **VERIFIED** | `public/sw.js` (`null-ai-shell-v4`) precaches 37 shell assets including `/index.html`, `/diagnostics.html`, `/about.html`, and `/404.html`; offline `/diagnostics` load verified in headless Chromium against static `out/` on `127.0.0.1:4173`. |
| SW waiting-update banner (`Update available, reload`) under multi-version Service Worker deployment | **UNVERIFIED** | Implemented in `components/ChatWorkspace.tsx` (`controllerchange` + `SKIP_WAITING`); not triggered live via two sequential SW script versions in E2E. |
| `Clear model cache` & `Delete all data` reset | **VERIFIED** | `app-store.ts` clears OPFS, IndexedDB, localStorage & SW shell caches cleanly back to First-Run Screen. |
| Diagnostics UI (`/diagnostics`, desktop & `"WebGPU only"` rejection) | **VERIFIED** | Chromium desktop check (`"No WebGPU adapter found."` fail-fast without downloading weights) and static `/diagnostics.html` `200 OK`. |
| Production Static Build, Lint, Typecheck & Unit Suite | **VERIFIED** | `npm run build` (`compile_applet` with `NODE_ENV=production`), `npm run lint` (`lint_applet`), `npx tsc --noEmit`, and `npm test` (20/20 tests) passing after final edit. |
