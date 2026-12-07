# Manual Hardware Verification Guide (WebGPU, Backend Switch & All 4 Models)

Because headless CI containers lack physical GPU drivers (`navigator.gpu.requestAdapter() === null`), real WebGPU WGSL shader execution (`boris2-webgpu.ts`, `klm-webgpu.ts`) on desktop hardware must be verified manually in Chrome or Edge.

## 1. Prerequisites
- Desktop **Google Chrome** (v113+) or **Microsoft Edge** (v113+) with WebGPU enabled (`>= 64 MiB` `maxStorageBufferBindingSize` for `Boris-2` / `Boris-2-Think`; `>= 8.5 MiB` default WebGPU limits work for `KLM 1.6` & `KLM 1.6 Chat`).
- ~2.0 GB free disk space for OPFS storage across all four models (`Boris-2-Think` ~581 MB, `Boris-2` ~581 MB, `KLM 1.6` ~396 MB, `KLM 1.6 Chat` ~396 MB).
- Initial internet access to stream model files from Hugging Face (zero internet needed afterward for chat or offline tools).

## 2. Step-by-Step Verification (`/diagnostics`)
1. Open Null AI (`http://localhost:3000` or `https://e-1-s-4.github.io/Nullai/`).
2. Navigate to `/diagnostics/`.
3. Confirm **WebGPU Adapter** reports `Available`.
4. Test all four models (`Boris-2-Think`, `Boris-2`, `KLM 1.6`, `KLM 1.6 Chat`) with both **WebGPU** and **CPU / WASM**:
   - **Boris-2-Think (`12` PyTorch FP32 prompts, `220` tokenizer cases):** Verify `TF Max Diff < 5e-4`, `Top-1 = 100%`, `Greedy = EXACT`, `Tokenizer: 220/220`, and `Stop / Abort / Context Limit: PASS`.
   - **Boris-2 (`6` PyTorch FP32 prompts, `220` tokenizer cases):** Verify `TF Max Diff < 5e-4`, `Top-1 = 100%`, `Greedy = EXACT`, `Tokenizer: 220/220`, and `Stop / Abort / Context Limit: PASS`.
   - **KLM 1.6 (`6` PyTorch FP32 prompts, `140` tokenizer cases):** Verify `TF Max Diff < 5e-4`, `Top-1 = 100%`, `Greedy = EXACT`, `Tokenizer: 140/140`, and `Stop / Abort / Context Limit: PASS`.
   - **KLM 1.6 Chat (native browser ChatML & cache equivalence self-check):** Verify `Tokenizer: 7/7`, `Top-1 = 100%`, `Greedy = EXACT`, `Cache Eq = EXACT` across `/think`, `/no_think`, and `<eos>` document reset prompts, and `Stop / Abort / Context Limit: PASS`.
5. Click **Copy JSON report** to capture real GPU `adapterInfo` and `tok/s` metrics across both backends.

## 3. Backend Switch, Chat, Continuation, Compare & Offline Checks
- **Settings Backend Switch (`Auto | WebGPU | CPU / WASM`):** With a WebGPU-capable browser and a cached model, open **Settings -> Models & Side-by-Side Comparison -> Inference backend**, switch between **WebGPU** and **CPU / WASM**, confirm the active engine reloads onto the selected backend, persists across reload, and completes generation on each backend.
- **Boris-2-Think & KLM 1.6 Chat Reasoning:** Ask a short math/reasoning question with **Enable reasoning** ON (`Boris-2-Think` and `KLM 1.6 Chat`), then toggle reasoning OFF on `KLM 1.6 Chat` to confirm `/no_think` skips lengthy chain-of-thought cleanly.
- **Base Models (`Boris-2` & `KLM 1.6`) Continuation & `generation_config` Preset:** Switch to `Boris-2` or `KLM 1.6`, verify prompt mode defaults to **Continuation**, `<think>` toggle is locked off with explanation, per-model settings persist independently across reloads, clicking **Apply HF `generation_config`** updates sampling parameters (`Modified` badge), **Reset ... to HF Model Card** restores greedy defaults (`40` tokens for `Boris-2`), and **Continue** appends tokens cleanly.
- **Compare Mode & Agent Swarm:** Enable Compare mode (e.g., `KLM 1.6 Chat` vs `Boris-2-Think`) and Agent Swarm (`2–20` candidates) and verify parallel streaming + branch comparison.
- **Local vs Internet Tools:** Confirm `Calculator` and `Clock / timezone` work offline (with network tools OFF by default), and verify optional `Web search` / `Weather forecast` only fire when explicitly enabled in Settings.
- **Offline PWA:** Enable DevTools **Network -> Offline**, reload `/`, `/about/`, and `/diagnostics/` (or `/Nullai/...`), and confirm cached app shell + OPFS weights run cleanly.
