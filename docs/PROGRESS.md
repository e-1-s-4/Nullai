# Null AI — Engineering Progress & Verification Log

## 1. Environment Record

| Property | Value |
|---|---|
| **OS / Kernel** | Linux `4.19.0-gvisor` (`x64`) |
| **Node.js / npm** | `v22.23.5` / `npm 10.9.9` |
| **GPU / WebGPU in Container** | No physical GPU adapter (`hasGpu: false`) |
| **Container Network Access** | Verification runs performed offline against unit/kernel/build suites; HF safetensors cache `.cache/boris2/` not present in container |

---

## 2. Overhaul Milestones Completed (`overhaul/nullai`)

1. **Repository Audit (`docs/AUDIT.md`):** Cataloged Critical, High, Medium, and Low issues across inference shaders, OPFS range resume, model preset inheritance, prompt engineering, DB migrations, UI selector performance, accessibility, repo hygiene, and documentation.
2. **Inference & Downloader Fixes (`lib/inference/*`, `workers/inference.worker.ts`):**
   - Fixed KLM 1.6 `WGSL_GDN_ONORM` shader (`g1Bias[d]` -> `g1Bias[idx]`) so zero-centered gated RMSNorm scales all 512 channels across all 4 GDN heads (`tests/klm-model.test.ts`).
   - Added `vocabSize` bounds validation, `unloading` guards, and `try/finally` `mapAsync` `unmap()` guards across `klm-webgpu.ts`, `boris2-webgpu.ts`, `klm-cpu.ts`, and `boris2-cpu.ts`.
   - Replaced inline max loops with `NaN`/`Infinity`-safe `argmaxLogits`.
   - Implemented strict HTTP `206` `Content-Range` parsing (`parseContentRange`) and lazy invalidation of stale `manifest-verified.json` markers in `lib/inference/downloader.ts`.
3. **Model Presets, DB v3, Continuation & Swarm (`lib/model/manifest.ts`, `lib/chat/*`, `lib/store/app-store.ts`, `lib/inference/agent-swarm.ts`):**
   - Aligned `boris-2-think`, `boris-2`, and `klm-1.6` HF presets with explicit per-field `provenance` and `limitations`; set `KLM_1_6_MANIFEST.supportsThinkingTokens = false` and defaulted base models to `promptMode: 'completion'`.
   - Removed synthetic `'Assistant: Let me think step by step.'` prompt filler, clamped `reasoningEnabled` on non-reasoning models, and implemented `buildContinuePrompt` + `continueAssistantNode`.
   - Upgraded IndexedDB to `DB_VERSION = 3` (`modelConfigs` per `ModelId`, `defaultSettings.enableWebTools = false`, non-destructive `v1/v2 -> v3` migration) with automated migration tests.
   - Skipped ChatML-dependent Swarm router/judge calls for non-ChatML base models and removed silent `temperature <= 0` overrides.
4. **UI/UX, Selector Hygiene & Accessibility (`components/*`, `app/about/page.tsx`, `app/diagnostics/page.tsx`):**
   - Switched Zustand subscriptions to `useShallow` primitives, memoized `MessageItem`, `MarkdownContent`, `LiveTokensPerSecBadge`, and `LiveContextMeter`, and cleaned up copy timer refs.
   - Added **Continue** button on interrupted/length-capped/completion assistant responses, **HF Preset Provenance** badges and one-click per-model reset in `SettingsModal`, locked `<think>` reasoning toggle on non-reasoning models, separated Local vs Optional Internet Tools, added `SearchModal` keyboard focus trap, removed decorative `border-l-2` stripes, and separated PyTorch Fixture Parity vs Native Browser Self-Check on `/diagnostics`.
5. **Repo Hygiene, CI & PWA (`package-lock.json`, `.github/workflows/static.yml`, `public/sw.js`):**
   - Standardized on Node 22 + `npm` (`package-lock.json`), removed `bun.lock`, `.eslintrc.json`, tracked `tsconfig.tsbuildinfo`, duplicate root `favicon.ico`, and unused `firebase-tools`.
   - Updated `.github/workflows/static.yml` to run `npm ci`, `npm run lint`, `npx tsc --noEmit`, `npm test`, and static export; bumped `public/sw.js` to `null-ai-shell-v8` with trailing-slash offline fallback.

---

## 3. Historical Hardware/Container Limitations
- Container runtime has no WebGPU adapter (`navigator.gpu` hardware execution cannot execute here) and no `.cache/boris2/model.safetensors` PyTorch download cache.
- Previously recorded PyTorch FP32 `boris-2-think` parity (`npm run test:parity` 12/12 fixtures) and desktop WebGPU hardware checks must be re-run in an environment with downloaded weights (`npm run test:parity`) and desktop Chrome/Edge (`/diagnostics`, `docs/MANUAL_TESTING.md`).
