# Manual Hardware Verification Guide (WebGPU & All 3 Models)

Because headless CI containers lack physical GPU drivers (`navigator.gpu.requestAdapter() === null`), real WebGPU shader execution and full safetensors runs on desktop hardware must be verified manually in Chrome or Edge.

## 1. Prerequisites
- Desktop **Google Chrome** (v113+) or **Microsoft Edge** (v113+) with WebGPU enabled.
- ~2.0 GB free disk space for OPFS storage across all three models (`Boris-2-Think` ~581 MB, `Boris-2` ~581 MB, `KLM 1.6` ~396 MB).
- Initial internet access to stream model files from Hugging Face (zero internet needed afterward for chat or offline tools).

## 2. Step-by-Step Verification (`/diagnostics`)
1. Open Null AI (`http://localhost:3000` or `https://e-1-s-4.github.io/Nullai/`).
2. Navigate to `/diagnostics/`.
3. Confirm **WebGPU Adapter** reports `Available`.
4. Test each of the three models (`Boris-2-Think`, `Boris-2`, `KLM 1.6`) with **Auto (WebGPU preferred)** and compare against **WASM/CPU**:
   - **Boris-2-Think:** Runs 220+ tokenizer parity cases, 12 PyTorch FP32 reference fixture prompts, KV-cached vs uncached checks, and stop/abort/context-limit assertions. Verify `TF Max Diff < 5e-4`, `Top-1 = 100%`, `Greedy = EXACT`, and `Tokenizer: 220/220`.
   - **Boris-2 & KLM 1.6:** Runs Native Browser Self-Checks verifying tokenizer round-trip, KV-cached vs uncached equivalence (`kvMax < 1e-4`), stop/abort/context-limit behavior, and real `tok/s` throughput on both `webgpu` and `wasm-cpu`.
5. Click **Copy JSON report** to capture adapter info and metrics.

## 3. Chat, Base Continuation, Compare, Tools & Offline Checks
- **Boris-2-Think Q&A + `<think>`:** Ask `Tom has 3 boxes with 6 pencils each. He gives 5 pencils to his friend. How many pencils does Tom have left?`. Verify collapsible `<think>` drawer stops at completion and final answer outputs `13`.
- **Base Models (`Boris-2` & `KLM 1.6`) Continuation & Continue Button:** Switch to `Boris-2` or `KLM 1.6`, verify prompt mode defaults to **Continuation**, `<think>` toggle is locked off with explanation, HF preset values apply (`temp 0.8 / top_p 0.95 / max 128` for Boris-2; `temp 0.7 / top_p 0.9 / max 200` for KLM 1.6), and clicking **Continue** seamlessly appends tokens to completion/truncated responses.
- **Compare Mode & Agent Swarm:** Enable Compare mode (e.g., `Boris-2-Think` vs `KLM 1.6`) and verify parallel streaming + branch comparison.
- **Local vs Internet Tools:** Confirm `Calculator` works offline (with network tools OFF by default), and verify optional `Web search` / `Weather forecast` only fire when explicitly enabled in Settings.
- **Offline PWA:** Enable DevTools **Network -> Offline**, reload `/`, `/about/`, and `/diagnostics/`, and confirm cached app shell + OPFS weights run without network calls.
