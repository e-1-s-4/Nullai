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
| Gate G2 CPU/WASM F32 parity (`12` prompt fixtures, teacher-forced top-20, 3-step full-vocab logits, KV cache vs uncached, greedy generation, stop/length/abort) | **VERIFIED** | `./node_modules/.bin/tsx --test tests/inference-parity.test.ts` — **PASS 12/12** (`tf_max <= 2.14e-4`, `full_max <= 1.40e-4`, `kvMax < 1e-5`, greedy 100% EXACT across all 12 prompts + stop/length/abort). |
| WebGPU (`WGSL`) F32 inference on consumer hardware GPU | **UNVERIFIED** | Sandbox has no physical GPU (`navigator.gpu.requestAdapter() === null`). Implementation complete in `lib/inference/boris2-webgpu.ts`; rejection of `"WebGPU only"` verified in Chromium (`No WebGPU adapter found.`). Hardware check procedure documented in `docs/MANUAL_TESTING.md` & `/diagnostics`. |

---

## 2. P0 Requirements (Worker, Resumable Download, Chat & Privacy)

| Requirement | Status | Evidence |
|---|---|---|
| Dedicated Web Worker + non-blocking streaming UI (`workers/inference.worker.ts`) | **VERIFIED** | Chromium E2E runs (`1440x900` & `390x844`): tokens stream smoothly in Worker while UI controls remain responsive. |
| Resumable HTTP `Range` OPFS download + streaming SHA-256 (`hash-wasm`) + Web Locks guard | **VERIFIED** | Chromium E2E: `Download and start` -> `Cancel` -> `Resume download and start` (from `.partial` OPFS file) -> SHA-256 verification -> model load (`Ask Boris-2-Think`). |
| Chat streaming with collapsible `<think>` timer + empty-`<think>` support + unclosed-`<think>` fallback | **VERIFIED** | Chromium E2E (`r3-multiturn-fixed.png`, `e2e-chat-answer-v2.png`) + `./node_modules/.bin/tsx --test tests/prompt-and-stream.test.ts` (`ok 7–12`). |
| Stop mid-stream (`Esc` / Stop button), Regenerate sibling branch, Edit user prompt with branching | **VERIFIED** | Chromium E2E verified `Interrupted — partial output saved.`, `2/2` branch switchers on both user and assistant nodes + `./node_modules/.bin/tsx --test tests/tree.test.ts` (`ok 14`). |
| IndexedDB persistence (`idb`) + v1->v2 migration + reload `streaming -> interrupted` recovery | **VERIFIED** | `./node_modules/.bin/tsx --test tests/db-migration.test.ts` (`ok 1–2`) + Chromium reload persistence E2E (`e2e-offline-chat-v2.png`). |
| Single-turn default prompting + ChatML template-injection neutralization | **VERIFIED** | `./node_modules/.bin/tsx --test tests/prompt-and-stream.test.ts` (`ok 9–12`). |
| Privacy architecture (zero cloud inference/telemetry, CSP `connect-src`, external Markdown image leak protection) | **VERIFIED** | Chromium network log (`out/` with CSP headers): `externalDuringSetupHosts: ["huggingface.co", "us.aws.cdn.hf.co"]`, `externalPostSetup: []`, `offlineExternalRequests: []`; `components/MarkdownContent.tsx` converts remote `<img>` into plain links. |
| First-run screen, real capability detection, actual backend reporting, limitations notice, `/about` | **VERIFIED** | Chromium screenshots (`r1-desktop-home.png`, `r2-mobile-home.png`, `r4-webgpu-alert.png`) + offline `/about` navigation. |

---

## 3. P1 & P2 Requirements (Multi-Turn, Search, Export/Import, Offline PWA, Diagnostics, Build)

| Requirement | Status | Evidence |
|---|---|---|
| Experimental multi-turn opt-in (count N individual messages, exclude prior `<think>`, drop oldest over `2048` budget) | **VERIFIED** | `./node_modules/.bin/tsx --test tests/prompt-and-stream.test.ts` (`ok 11`) + Chromium multi-turn E2E (`r3-multiturn-fixed.png`). |
| Local full-text search (`MiniSearch`, `Ctrl/Cmd+K`, snippet highlights) | **VERIFIED** | `./node_modules/.bin/tsx --test tests/export-import-search.test.ts` (`ok 6`) + Chromium `Ctrl+K` check (`searchHighlightMarks: 6`). |
| JSON export/import (`zod` schema, prototype-pollution & cycle rejection, ID collision remapping) & Markdown export/import | **VERIFIED** | `./node_modules/.bin/tsx --test tests/export-import-search.test.ts` (`ok 3–5`) + Chromium file download & upload round-trip (`exportJsonConvCount: 1`, `importJsonOk: true`, `exportMdValid: true`, `importMdOk: true`). |
| Settings, Light/Dark/System themes, Accent colors, Font sizes, Conversation Pinning | **VERIFIED** | Chromium `SettingsModal` (`r1-desktop-settings.png`), `Sidebar.tsx` pin/delete verified on desktop & mobile. |
| Offline PWA (`public/sw.js`, `manifest.json`, bundled fonts/KaTeX/highlight.js) | **VERIFIED** | Chromium offline reload (`setOffline(true)`): `Offline — Null AI continues running from your local browser cache.`, offline chat (`42` at `16.1 tok/s`), offline `/diagnostics` & `/about` navigation, `consoleErrors: []`. |
| SW waiting-update banner (`Update available, reload`) under multi-version Service Worker deployment | **UNVERIFIED** | Implemented in `components/ChatWorkspace.tsx` (`controllerchange` + `SKIP_WAITING`); not triggered live via two sequential SW script versions in E2E. |
| `Clear model cache` & `Delete all data` reset | **VERIFIED** | Chromium E2E: `clearCacheOnlyOk: true`, `resetComplete: true` (returns cleanly to First-Run Screen). |
| Diagnostics UI (`/diagnostics`, desktop & `"WebGPU only"` rejection) | **VERIFIED** | Chromium `r1-desktop-diagnostics.png`, `r4-webgpu-alert.png` (`"No WebGPU adapter found."`). |
| Production Static Build & Lint | **VERIFIED** | `npm run build` (`compile_applet`) and `npm run lint` (`lint_applet`) after final edit. |
