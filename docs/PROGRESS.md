# Null AI — Engineering Progress & Verification Log

## 1. Environment Record

| Property | Value |
|---|---|
| **Active State** | Final QA & polish pass (4 pinned models, npm/CI/CSP/memory hardening) |
| **Previous Baseline** | `fix/nullai-overhaul` |
| **OS / Kernel** | Linux `4.19.0-gvisor` (`x64`) |
| **Node.js / npm** | `v22.23.5` / `npm 10.9.9` |
| **Browser Runtime** | Chromium Headless (`chrome-headless-shell`, `wasm-cpu` FP32 backend) |
| **GPU / WebGPU in Container** | No physical GPU adapter (`hasGpu: false`, `navigator.gpu.requestAdapter() === null`) |

---

## 2. Milestones Completed

### Final QA & Polish Pass (Latest)
1. **Repo & Lockfile Hygiene (`package-lock.json`):**
   - Removed leftover `bun.lock` and `.bench-tmp.ts`, generated clean `package-lock.json`, and verified `npm ci`.
2. **8× Repetition Doom-Loop Cutoff & Message Notice (`lib/inference/sampling.ts`, `boris2-*.ts`, `klm-*.ts`, `lib/chat/tree.ts`, `lib/chat/export-import.ts`, `components/MessageItem.tsx`):**
   - Added `hasRepetitionDoomLoop(ids, 8)` to halt runaway periodic repetition loops cleanly across all four CPU and WebGPU engines, propagate `stopReasonDetail` into `AssistantMetadata` (and strict `zod` export/import schema), and surface an amber notice under the halted assistant message.
3. **KLM 32K Context Memory Guards (`lib/inference/klm-cpu.ts`, `lib/inference/klm-webgpu.ts`, `types/webgpu.d.ts`):**
   - Added tight context growth above 2048/4096 tokens (avoiding eager 384 MiB KV jumps), ordered JS scratch buffer reclamation before reallocation, explicit `GPUSupportedLimits` buffer/binding size checks, and WebGPU `out-of-memory` error-scope rollback with clear, actionable browser memory error messages instead of silent truncation or tab crashes.
4. **KLM 1.6 Chat Tooling & Pure-Reasoning Guards (`lib/inference/agent-swarm.ts`, `lib/store/app-store.ts`):**
   - Added `shouldOmitToolsForPureReasoning()` so ChatML pure-reasoning turns without prior tool context do not inject tool schemas, bounded repeated unknown-tool loop turns while preserving real-tool recovery errors, and broke the tool loop cleanly if doom-loop cutoff fires.
5. **GitHub Pages CSP `<meta>` & SW Shell Bump (`app/layout.tsx`, `public/sw.js`):**
   - Added `<meta http-equiv="Content-Security-Policy">` to `app/layout.tsx` (enforced on GitHub Pages where `public/_headers` is ignored; `frame-ancestors` and security/MIME HTTP headers remain in `public/_headers`), and bumped `public/sw.js` to `null-ai-shell-v11`.
6. **Test & Verification Refresh (`tests/`):**
   - Expanded `npm test` to **10 unit suites / 55 tests** (`54 passed, 0 failed, 1 skipped` offline; `55/55` with `.cache/boris2/tokenizer.json` present) plus **1 PyTorch FP32 parity suite** (`tests/inference-parity.test.ts` — `24` prompts across 3 models, `11` test files total), and executed a `KLM 1.6 Chat` Node runtime equivalence spot-check against pinned HF weights.

### Enhancement & Optimization Pass
1. **Fourth Model Integration (`MinimaLabs/KLM-1.6-Chat`, `lib/model/manifest.ts`, `lib/chat/prompt.ts`, `lib/inference/*`, `app/diagnostics/page.tsx`, `workers/inference.worker.ts`):**
   - Pinned `MinimaLabs/KLM-1.6-Chat` (`klm-1.6-chat`, commit `8fb7672abf4334913d92627c1bd2b568e0c7e5c1`, `396,372,620` B across 5 verified files) with HF `recommendedSettings` (`doSample: true, temperature: 0.7, topP: 0.9, topK: 0, repetitionPenalty: 1.0, maxNewTokens: 4096`), YaRN `factor = 16.0` RoPE scaling (`2048 -> 32768` context), `/think` & `/no_think` prompt directive toggling, XML `<tool_call>` support, stop tokens `[4097, 2]`, and suppressed token IDs `[0, 1, 4100..4159]`.
   - Added native browser ChatML, `/think` / `/no_think`, `<eos>` boundary reset, and deterministic KV/GDN cache equivalence self-diagnostics (`7` tokenizer checks + determinism/stop/abort/context-limit verification) on `/diagnostics/`.
2. **Live Compute Backend Switcher (`components/SettingsModal.tsx`, `lib/store/app-store.ts`, `lib/chat/db.ts`, `app/diagnostics/page.tsx`):**
   - Added **Compute Backend (`Auto | WebGPU | CPU / WASM`)** selection in Settings persisted via `preferredBackend` in IndexedDB `v4` (`switchBackend()` reloads the active cached model live when toggled, and disables WebGPU with clear capability guidance if no adapter exists or if adapter `maxStorageBufferBindingSize < 64 MiB` blocks `Boris-2`).
3. **CPU/WASM SIMD & WebGPU WGSL Decode + Swarm Throughput Optimizations (`lib/inference/wasm-gemv.ts`, `boris2-cpu.ts`, `klm-cpu.ts`, `boris2-webgpu.ts`, `klm-webgpu.ts`, `agent-swarm.ts`, `types/webgpu.d.ts`):**
   - Expanded bundled WASM F32 SIMD module to 13 exported functions (14 exports including `memory`): 4-row / 2x-K-unrolled `gemv_f32`, 64-token tiled `gemm_f32`, `headDim=64` fast paths in `attn_qk_f32` / `attn_v_acc_f32`, `rmsnorm_f32`, `vec_add_f32`, `vec_add3_f32`, `swiglu_f32`, `mul_sigmoid_f32`, `softmax_f32`, `gdn_recurrence_f32`, `attn_res_mix_f32`, and zero-copy `argmax_f32`, backed by WASM-resident decode scratch buffers and concatenated projections (`gate_up`, `qkv_gate`, `gdnInput`).
   - Upgraded WebGPU WGSL kernels to 4-row/WG `vec4<f32>` `WGSL_MATVEC`, 4-step unrolled attention/GDN (`kk`)/AttnRes loops, fused `swiglu_packed`, `GPUBufferBinding` sub-range slicing, pre-created attention step uniform buffers (`attnStepFirstUniformBuf`, `attnStepOtherUniformBuf`), pre-allocated host staging buffers, and single-`beginComputePass()` decode/argmax/Swarm passes.
   - Added `forwardSwarmStepBatchBoris2` and `forwardSwarmStepBatchKlm` (`GEMM_F32` / batched WebGPU forward) to accelerate multi-candidate Swarm decoding (`runAgentSwarm()`).
4. **Bug Fixes & Test Expansion (`lib/tools/tool-parser.ts`, `types/webgpu.d.ts`, `tests/`):**
   - Fixed `extractToolCalls()` in `lib/tools/tool-parser.ts` using `lastIndexOf('</think>')` + `withoutExtraThinking` so nested or repeated `</think>` tags no longer truncate post-thinking tool calls.
   - Fixed WebGPU `GPUBufferBinding` TypeScript definitions (`types/webgpu.d.ts`) for sub-range projection bindings.
   - Expanded `npm test` to **10 suites / 51 tests** (`tests/webgpu-and-optimizations.test.ts` + `KLM-1.6-Chat`, YaRN, tool-parser, and Swarm batch coverage), verifying **50 passed, 0 failed, 1 skipped** offline (when `.cache/boris2/tokenizer.json` is absent).

### Prior Overhaul Baseline (`fix/nullai-overhaul`)
1. **Repository Audit (`docs/AUDIT.md`):** Resolved `C4–C5`, `H5–H6`, `M3–M8`, `L1–L2`.
2. **HF Model Card Presets (`lib/model/manifest.ts`, `components/SettingsModal.tsx`):** Aligned `Boris-2-Think` (`doSample=false, temp=0, max=200`) and `Boris-2` (`doSample=false, temp=0, max=40`) with HF Model Cards, retained `generation_config.json` profiles behind **Apply HF `generation_config`**, kept `KLM 1.6` on `doSample=true, temp=0.7, top_p=0.9, max=200`, and updated sliders to `min=16, step=8`.
3. **PyTorch FP32 Reference Parity (`scripts/generate-reference.py`, `fixtures/`, `public/fixtures/`, `tests/inference-parity.test.ts`, `workers/inference.worker.ts`, `app/diagnostics/page.tsx`):** Generated PyTorch FP32 fixtures and full logits binaries for `boris-2-think` (12 prompts), `boris-2` (6 prompts), and `klm-1.6` (6 prompts), including `<eos>` boundary resets and near-2048 context limits.
4. **Decoder & IndexedDB `v4` (`sampling.ts`, `db.ts`, `export-import.ts`, `agent-swarm.ts`):** Added `doSample`, `topK`, `topP` (`p > 0`), and Mulberry32 `createSeededRandom(seed)`, plus `DB_VERSION = 4` `modelConfigs` isolation and `selectActiveModel()` race protection.
5. **OPFS Guards, SW & GitHub Pages `/Nullai/` (`downloader.ts`, `next.config.ts`, `public/sw.js`):** Added per-model `navigator.locks`, `written === byteLength` quota handling, and `NEXT_PUBLIC_BASE_PATH` static build propagation.
6. **UI/UX Polish (`ChatWorkspace.tsx`, `SearchModal.tsx`, `SettingsModal.tsx`):** Fixed Send/Stop transition flash, improved modal contrast, removed duplicate search clear icon, and captured `22` reference screenshots in `docs/screenshots/`.

---

## 3. Hardware Environment Scope
- Headless Chromium inside this Linux container exposes no physical WebGPU adapter (`No available adapters` -> `CPU / WASM (no GPU adapter)`). Therefore all browser checks executed against **real FP32 `wasm-cpu`**, while **`boris2-webgpu.ts` and `klm-webgpu.ts` hardware GPU shader execution remain UNVERIFIED (ENV)** until executed manually on desktop Chrome/Edge (`docs/MANUAL_TESTING.md`).
