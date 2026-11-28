# Manual Hardware Verification Guide (WebGPU)

Because headless sandboxes lack physical GPU drivers (`hasGpu: false`), WebGPU execution on real consumer GPUs must be verified on desktop Chrome or Microsoft Edge.

## 1. Prerequisites
- Desktop **Google Chrome** (v113+) or **Microsoft Edge** (v113+) with WebGPU enabled and a working hardware GPU adapter.
- ~1.5 GB free disk space for browser OPFS storage (`~554 MiB` model files + resume headroom).
- Initial internet access to download `opencerebral/Boris-2-Think` weights from Hugging Face (zero internet needed afterwards).

## 2. Step-by-Step Verification
1. Open the deployed Null AI URL (or `http://localhost:3000` locally).
2. Click **Diagnostics** in the sidebar (or navigate directly to `/diagnostics`).
3. Confirm **WebGPU Adapter** reads `Available`.
4. Leave **Backend** set to `Auto (WebGPU preferred)` (or explicitly choose `WebGPU only`).
5. Click **Download model & run suite** (or **Run full parity suite** if already cached).
   - Observe OPFS download progress (`~554.0 MiB` across 5 files) and SHA-256 verification.
   - Observe weight upload progress into GPU buffers.
   - Wait for all 12 fixture prompts + 220 tokenizer cases + stop/abort/context-limit checks to complete.
6. Verify the report header shows:
   - `Backend: webgpu · Precision: float32`
   - `Adapter info` displays your real GPU (`vendor`, `architecture`, `fallback=false`).
   - `Tokenizer: 220/220`
   - `Stop: PASS · Abort: PASS · Context Limit: PASS`
   - All 12 fixtures show `TF Max Diff < 5e-4`, `Top-1 = 100.0%`, `Full Logits < 5e-4`, and `Greedy = EXACT` (or record exact diverging step + top-1/top-2 margin if FP32 driver rounding causes a tie-break).
7. Click **Copy JSON report** and save the hardware report alongside your test log.

## 3. Additional Real-Hardware Checks
- **Chat acceptance check:** Return to `/`, enter `Tom has 3 boxes with 6 pencils each. He gives 5 pencils to his friend. How many pencils does Tom have left?`, verify streaming `<think>` block auto-collapses when complete, final answer states `13`, and footer shows `WebGPU` + measured `tok/s`.
- **Offline PWA verification:** After initial setup, enable Chrome DevTools **Network -> Offline** (and verify in **Application -> Service Workers**), reload the page, and confirm chat + diagnostics continue working with zero failed weight fetches.
- **Cross-browser sanity check (Firefox / Safari):** Open on Firefox or Safari; confirm capability detection reports accurate WebGPU / OPFS / WASM status without crashing.
