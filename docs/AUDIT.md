# Null AI Repository Audit

**Branch:** `overhaul/nullai`  
**Audited Baseline:** `main` (`b6cd276`)  
**Supported Models (Fixed):**
1. `MinimaLabs/KLM-1.6` (99M hybrid Gated DeltaNet-2 + GQA + Block AttnRes; commit `8fabc98abe194f7450cf19ed743caa7e85a4e5b0`)
2. `opencerebral/Boris-2-Think` (144M reasoning ChatML LM; commit `4342d623a1c00fa62fbe86ced96cf384c2b4c876`)
3. `opencerebral/Boris-2` (144M base language model; commit `118661fe24f6234eaaad7b71324cfb146de46764`)

---

## Executive Summary

Null AI has a strong local-first foundation (clean TypeScript WebGPU/WASM FP32 backends, full byte-level BPE tokenizer, IndexedDB persistence with migrations, OPFS model storage, and offline-first KaTeX/highlight.js/font bundling). However, the audit uncovered **critical WebGPU shader indexing bugs**, **misaligned HF model preset/capability metadata**, **download resume integrity gaps**, **state timing and whole-store re-render bugs**, **UI accessibility/contrast/callout-style issues**, **stale single-model documentation**, and **CI/build hygiene inconsistencies**.

All findings below are prioritized by severity and organized for systematic remediation on `overhaul/nullai`.

---

## Findings & Remediation Plan

### CRITICAL

#### C1. `KLM 1.6` WebGPU GDN Output-Norm Shader Wrong `g1Bias` Indexing
- **File:** `lib/inference/klm-webgpu.ts` (`WGSL_GDN_ONORM`, line ~814)
- **Root Cause:** `g_proj.1.bias` (`g1Bias`) has shape `[inner]` (`512`, 4 heads × `headDim = 128`). The shader computes `let idx = h * hd + d;` (`0..511`) while `d = lid.x` (`0..127`), yet reads `g1Bias[d]` instead of `g1Bias[idx]`. Heads 1, 2, and 3 silently reuse Head 0's gate bias, diverging from `klm-cpu.ts:1778` and the Hugging Face PyTorch implementation (`modeling_klm.py`).
- **Planned Fix:** Index `g1Bias[idx]` in `WGSL_GDN_ONORM`, verify all other per-head/per-channel WGSL indices across `klm-webgpu.ts` and `boris2-webgpu.ts`, and add regression tests verifying shader source indexing and CPU parity.

#### C2. Misaligned Hugging Face Model Presets, Capabilities & Provenance
- **Files:** `lib/model/manifest.ts`, `lib/chat/db.ts`
- **Root Cause:**
  - `KLM 1.6` is explicitly documented on Hugging Face (`MinimaLabs/KLM-1.6/README.md`) as a **base text-continuation model** (*"KLM 1.6 is a base model. It continues text but has not been trained to follow instructions or chat... The tokenizer already has `<|im_start|>`, `<|im_end|>`, `<think>` and `</think>` as single tokens, so they are ready to use in chat and reasoning fine-tunes."*), yet `manifest.ts` sets `supportsThinkingTokens: true` and `recommendedSettings.promptMode: 'qa'`.
  - `BORIS2_MANIFEST` likewise sets `recommendedSettings.promptMode: 'qa'` despite `opencerebral/Boris-2` being a raw base foundation model without a chat template (`generation_config.json`: `temperature: 0.8`, `top_p: 0.95`, `max_new_tokens: 128`).
  - `klm-1.6/generation_config.json` specifies `temperature: 0.7`, `top_p: 0.9`, `max_new_tokens: 200`, `suppress_tokens: [4100..4159]`; app-level additions (`[0, 1]` for `<pad>`/`<bos>` suppression, `qa` prompt wrapper, repetition penalties) lack explicit provenance metadata distinguishing HF `generation_config.json`, model card text, and app defaults.
  - `resolveGenerationSettings()` in `lib/chat/db.ts` ignores `rec.promptMode` even when `useRecommendedSettings === true`.
- **Planned Fix:**
  - Set `KLM_1_6_MANIFEST.supportsThinkingTokens = false` and `recommendedSettings.promptMode = 'completion'` for both `boris-2` and `klm-1.6`.
  - Add typed per-setting provenance metadata (`'generation_config' | 'model_card' | 'app_default'`) and model limitation summaries to `ModelManifest`.
  - Update `resolveGenerationSettings()` to honor `rec.promptMode` when `useRecommendedSettings` is enabled, add per-model custom preset reset helpers, and create a versioned IndexedDB migration (`DB_VERSION = 3`) with migration tests.

#### C3. Critical Documentation Drift Across `README.md`, `NOTICE`, and `docs/*.md`
- **Files:** `README.md`, `NOTICE`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`, `docs/INFERENCE.md`, `docs/MANUAL_TESTING.md`, `docs/PLAN.md`, `docs/PRIVACY.md`, `docs/PROGRESS.md`, `docs/VERIFICATION.md`
- **Root Cause:** Most markdown files still describe only `Boris-2-Think` and outdated architecture/verification state, omit `KLM-1.6` and `Boris-2` details, or fail to clearly distinguish verified checks from hardware-untested claims.
- **Planned Fix:** Rewrite `README.md`, `NOTICE`, and all `docs/*.md` files to accurately reflect all three models, hybrid KLM math, Compare mode, Agent Swarm, local vs network tools, origins/CSP/headers, and honest verification results.

---

### HIGH

#### H1. HTTP `206 Partial Content` Resume Corruption & Premature Cache Marker Deletion
- **Files:** `lib/inference/downloader.ts`, `lib/inference/opfs-storage.ts`
- **Root Cause:**
  - When resuming a download (`Range: bytes=${downloaded}-`), `downloader.ts` trusts `resp.status === 206` blindly without validating the `Content-Range` response header (`bytes <start>-<end>/<total>`). If a proxy/CDN ignores or shifts the range start, bytes write at `at: downloaded` and corrupt the tensor blob.
  - `ensureModelDownloadedAndVerified()` deletes `manifest-verified.json` **before** verifying existing files, so an abort during routine integrity checking marks an intact OPFS cache as unverified.
- **Planned Fix:** Strictly parse and validate `Content-Range` when `resp.status === 206` (restarting cleanly from byte 0 if offset/total mismatches), validate `manifest-verified.json` non-destructively first (only removing on actual hash/size mismatch or forced redownload), and add unit tests for HTTP 206 `Content-Range` handling.

#### H2. WebGPU/CPU Inference Bounds Checking, NaN Argmax & Disposal Safety
- **Files:** `lib/inference/klm-webgpu.ts`, `lib/inference/boris2-webgpu.ts`, `lib/inference/klm-cpu.ts`, `lib/inference/boris2-cpu.ts`, `workers/inference.worker.ts`
- **Root Cause:**
  - `stepForward(tokenId)` does not validate `0 <= tokenId < vocabSize` before slicing embeddings (`subarray` returns empty or silently misreads if negative/OOB).
  - Greedy JS fallback loops in `klm-webgpu.ts` and `boris2-webgpu.ts` initialize `best = 0` without `Number.isFinite` checks, risking NaN selection if `logits[0]` is non-finite.
  - `readArgmaxTokenId()` and `readLastLogits()` can reject/throw unhandled errors if `unload()` destroys mapped staging buffers while `mapAsync()` is awaiting, or if WebGPU device loss occurs mid-frame.
  - `workers/inference.worker.ts` uses an unguarded naive argmax loop in `runNativeSelfDiagnostics()` and lacks full native sanity coverage cleanly presented alongside HF fixture parity.
- **Planned Fix:** Enforce `tokenId` bounds checks in all 4 CPU/WebGPU backends, route greedy JS fallbacks through shared `argmaxLogits(logits)`, add `unloading`/buffer disposal guards around `mapAsync` reads, and clean up worker diagnostic argmax + native vs fixture reporting.

#### H3. Incoherent Base-Model Prompting, Missing "Continue" Action & Silent Swarm Overrides
- **Files:** `lib/chat/prompt.ts`, `lib/inference/agent-swarm.ts`, `lib/store/app-store.ts`, `components/MessageItem.tsx`
- **Root Cause:**
  - `serializeBoris2Base()` appends `'Assistant: Let me think step by step.'` in Q&A mode whenever `reasoningEnabled` is true, even though `boris-2` and `klm-1.6` are non-reasoning base models.
  - Users have no **Continue generating** action for base-model text completions or `finishReason === 'length'` / interrupted replies.
  - `agent-swarm.ts` silently replaces greedy `params.temperature <= 0` with `manifest.recommendedSettings.temperature`, and sends ChatML-style instruction-judge prompts (`DECIDER_SYSTEM`, `Answer letter:`) even when running unaligned base models (`boris-2`, `klm-1.6`).
- **Planned Fix:**
  - Restrict reasoning prompt cues to models supporting reasoning; keep base models honest (`completion` default, optional `qa` wrapper without fake CoT).
  - Add `buildContinuePrompt()` and `continueAssistantNode(nodeId)` store action + UI button for `interrupted`, `length`-truncated, or base completion replies.
  - In `agent-swarm.ts`, preserve explicit behavior without silent overrides (respect user settings cleanly, document swarm sampling diversity explicitly in `agentMeta`, and skip unreliable instruction-judge LLM scoring on non-ChatML base models in favor of transparent self-consistency/heuristic selection).

#### H4. Compare Mode Shared Timer Bug & Store Subscription Re-Render Storms
- **Files:** `lib/store/app-store.ts`, `components/MessageItem.tsx`, `components/ChatWorkspace.tsx`, `components/FirstRunScreen.tsx`, `components/SettingsModal.tsx`
- **Root Cause:**
  - `app-store.ts` overwrites a single `thinkingStartTimeMs` when Compare streaming starts, corrupting primary column timing or leaving shared timing mismatched.
  - Components destructure the entire Zustand store (`useAppStore()`), causing every 16ms token delta to re-render the full workspace, header, and every historical message card.
- **Planned Fix:** Track separate `primaryStartTimeMs` and `compareStartTimeMs`, wrap `MessageItem` in `React.memo`, convert store consumers to granular selectors (`useShallow` / atomic selectors), and clean up `AssistantColumn` copy timeout refs on unmount.

---

### MEDIUM

#### M1. UI Copy, Left-Border Stripes, Focus Traps, Tool Attribution & Mobile Overflow
- **Files:** `components/FirstRunScreen.tsx`, `components/SettingsModal.tsx`, `components/SearchModal.tsx`, `components/MessageItem.tsx`, `components/ChatWorkspace.tsx`, `components/Sidebar.tsx`, `app/about/page.tsx`, `app/diagnostics/page.tsx`
- **Root Cause:**
  - `FirstRunScreen.tsx:132` contains a typo (`p{rec.topP}` missing space).
  - `FirstRunScreen.tsx` and `MessageItem.tsx` use `border-l-2` accent stripes on callout cards rather than clean hairline borders.
  - `SearchModal.tsx` lacks a `Tab`/`Shift+Tab` keyboard focus trap.
  - `ToolStepCard` needs unmistakable **App Tool Result** vs **Model Answer** visual separation; settings & header need clearer HF provenance badges, per-model reset buttons, base-model Q&A vs Continuation clarity, and internet-tool safety indicators.
  - Narrow mobile (`360px`) tables, model tags, and code/KaTeX containers need responsive wrapping/scroll boundaries so `documentElement.scrollWidth <= window.innerWidth`.
- **Planned Fix:** Fix typography and layout across all components and routes, add focus trapping to `SearchModal`, replace `border-l-2` stripes with clean hairline callouts, surface provenance and reset controls in `SettingsModal`, and add accurate 3-model specs/licenses/diagnostics on `About` and `Diagnostics` pages.

#### M2. Repository Hygiene, `bun.lock` / Legacy Configs & GitHub Actions Workflow
- **Files:** `bun.lock`, `.eslintrc.json`, `tsconfig.tsbuildinfo`, `/favicon.ico`, `.github/workflows/static.yml`, `public/sw.js`, `package-lock.json`
- **Root Cause:**
  - Project ships `bun.lock` alongside npm scripts (`npm` is installed in the environment, not `bun`) and lacks `package-lock.json`.
  - `.eslintrc.json` is redundant alongside `eslint.config.mjs`; `tsconfig.tsbuildinfo` and duplicate root `/favicon.ico` (682 KB alongside `public/favicon.ico`) add repo clutter.
  - `.github/workflows/static.yml` uses `oven-sh/setup-bun` and omits `lint`, `typecheck`, and `npm test` checks.
  - `public/sw.js` cache version should be bumped (`null-ai-shell-v8`) and static subroutes verified under both `/` and `/Nullai/`.
- **Planned Fix:** Standardize on Node 22 + `npm`, generate `package-lock.json`, remove `bun.lock`, `.eslintrc.json`, `tsconfig.tsbuildinfo`, and duplicate root `/favicon.ico` (after verifying `app/layout.tsx` uses `/public/favicon.ico`), update `.github/workflows/static.yml`, and verify static export serving under `/` and `/Nullai/`.

---

### LOW

#### L1. Test Suite Expansion for KLM Parity, Downloader Resume, DB v3 Migration & Swarm/Prompt Logic
- **Files:** `tests/klm-model.test.ts`, `tests/db-migration.test.ts`, `tests/prompt-and-stream.test.ts`, `tests/tools-and-swarm.test.ts`, `tests/export-import-search.test.ts`
- **Root Cause:** Existing tests assert outdated `KLM-1.6` defaults (`supportsThinkingTokens: true`, `promptMode: 'qa'`), omit `klm-webgpu.ts` shader indexing checks, omit HTTP `206` `Content-Range` mismatch tests, and omit `DB_VERSION = 3` migration checks.
- **Planned Fix:** Update tests for aligned HF behavior and add focused unit tests covering all new guards and migrations.
