# Manual Hardware Verification Guide (WebGPU & All 3 Models)

Because headless CI containers lack physical GPU drivers (`navigator.gpu.requestAdapter() === null`), real WebGPU WGSL shader execution (`boris2-webgpu.ts`, `klm-webgpu.ts`) on desktop hardware must be verified manually in Chrome or Edge.

## 1. Prerequisites
- Desktop **Google Chrome** (v113+) or **Microsoft Edge** (v113+) with WebGPU enabled (`>= 64 MiB` `maxStorageBufferBindingSize` for `Boris-2` / `Boris-2-Think`; default WebGPU limits work for `KLM 1.6`).
- ~2.0 GB free disk space for OPFS storage across all three models (`Boris-2-Think` ~581 MB, `Boris-2` ~581 MB, `KLM 1.6` ~396 MB).
- Initial internet access to stream model files from Hugging Face (zero internet needed afterward for chat or offline tools).

## 2. Step-by-Step Verification (`/diagnostics`)
1. Open Null AI (`http://localhost:3000` or `https://e-1-s-4.github.io/Nullai/`).
2. Navigate to `/diagnostics/`.
3. Confirm **WebGPU Adapter** reports `Available`.
4. Test each of the three models (`Boris-2-Think`, `Boris-2`, `KLM 1.6`) with **Auto (WebGPU preferred)** and compare against **WASM/CPU**:
   - **Boris-2-Think (`12` PyTorch FP32 prompts, `220` tokenizer cases):** Verify `TF Max Diff < 5e-4`, `Top-1 = 100%`, `Greedy = EXACT`, `Tokenizer: 220/220`, and `Stop / Abort / Context Limit: PASS`.
   - **Boris-2 (`6` PyTorch FP32 prompts, `220` tokenizer cases):** Verify `TF Max Diff < 5e-4`, `Top-1 = 100%`, `Greedy = EXACT`, `Tokenizer: 220/220`, and `Stop / Abort / Context Limit: PASS`.
   - **KLM 1.6 (`6` PyTorch FP32 prompts, `140` tokenizer cases):** Verify `TF Max Diff < 5e-4`, `Top-1 = 100%`, `Greedy = EXACT`, `Tokenizer: 140/140`, and `Stop / Abort / Context Limit: PASS`.
5. Click **Copy JSON report** to capture real GPU `adapterInfo` and `tok/s` metrics.

## 3. Chat, Base Continuation, Compare, Tools & Offline Checks
- **Boris-2-Think Q&A + `<think>`:** Ask `Tom has 3 boxes with 6 pencils each. He gives away 5 pencils. How many are left?`. Verify collapsible `<think>` drawer stops cleanly and final answer outputs `13`.
- **Base Models (`Boris-2` & `KLM 1.6`) Continuation & `generation_config` Preset:** Switch to `Boris-2` or `KLM 1.6`, verify prompt mode defaults to **Continuation**, `<think>` toggle is locked off with explanation, per-model settings persist independently across reloads, clicking **Apply HF `generation_config`** updates sampling parameters (`Modified` badge), **Reset ... to HF Model Card** restores greedy defaults (`40` tokens for `Boris-2`), and **Continue** appends tokens cleanly.
- **Compare Mode & Agent Swarm:** Enable Compare mode (e.g., `Boris-2` vs `Boris-2-Think`) and verify parallel streaming + branch comparison.
- **Local vs Internet Tools:** Confirm `Calculator` works offline (with network tools OFF by default), and verify optional `Web search` / `Weather forecast` only fire when explicitly enabled in Settings.
- **Offline PWA:** Enable DevTools **Network -> Offline**, reload `/`, `/about/`, and `/diagnostics/` (or `/Nullai/...`), and confirm cached app shell + OPFS weights run cleanly.
