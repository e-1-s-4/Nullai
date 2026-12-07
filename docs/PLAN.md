# Null AI — Engineering Plan

**Tagline:** Your AI. Your device. Your data.  
**Supported Models:**
1. `opencerebral/Boris-2-Think` (`boris-2-think`, commit `4342d623a1c00fa62fbe86ced96cf384c2b4c876`)
2. `opencerebral/Boris-2` (`boris-2`, commit `118661fe24f6234eaaad7b71324cfb146de46764`)
3. `MinimaLabs/KLM-1.6` (`klm-1.6`, commit `8fabc98abe194f7450cf19ed743caa7e85a4e5b0`)

## Architecture Overview
Null AI is a 100% client-side, static-export web application (`output: 'export'`, `trailingSlash: true`) running all inference in a Dedicated Web Worker, caching weights in OPFS, persisting conversations and per-model settings in IndexedDB (`DB_VERSION = 4`), and serving offline routes via Service Worker `null-ai-shell-v9`.

1. **Model Manifest (`lib/model/manifest.ts`)**: Pinned files, byte sizes, SHA-256 checksums, architecture parameters, HF Model Card `recommendedSettings` + `generationConfigDefaults` + field `provenance`, `limitations`, and `suppressedTokenIds`.
2. **Inference Core (`lib/inference/`, `workers/inference.worker.ts`)**:
   - Tokenizers (`tokenizer.ts`) for ByteLevel BPE (`Boris-2` / `Boris-2-Think`) and KLM regex/special BPE (`KLM 1.6`).
   - Strict `SafetensorsFile` validation (`safetensors.ts`), OPFS chunked reads (`opfs-storage.ts`), and strict HTTP `206` Range resume + per-model OPFS download lock + write verification + `hash-wasm` incremental verification (`downloader.ts`).
   - Decoding sampler (`sampling.ts`) with `doSample`, `topK`, `topP` (`p > 0`), `repetitionPenalty`, and Mulberry32 `createSeededRandom(seed)`.
   - WebGPU (`boris2-webgpu.ts`, `klm-webgpu.ts`) and WASM F32 SIMD CPU fallback (`boris2-cpu.ts`, `klm-cpu.ts`, `wasm-gemv.ts`).
   - Multi-candidate Agent Swarm (`agent-swarm.ts`) respecting model capabilities (ChatML vs base deterministic scoring) and forwarding `doSample`, `topK`, and per-agent seeds.
3. **Domain & Tools (`lib/chat/`, `lib/tools/`)**:
   - Prompt builder (`prompt.ts`) supporting ChatML reasoning, base Continuation, optional Q&A wrapping, and `buildContinuePrompt`, with delimiter neutralization.
   - Versioned IndexedDB `v4` (`db.ts`) with non-destructive `v1/v2/v3 -> v4` migrations, `modelConfigs` isolation (`min=16, step=8` sliders), tree branching (`tree.ts`), MiniSearch (`search.ts`), and `zod`-validated JSON/Markdown import/export (`export-import.ts`).
   - Offline-first tools (`calculator.ts`, clock) + opt-in CORS web/weather tools (`execute-tool.ts`) guarded by `ssrf-guard.ts`.
4. **UI & Pages (`app/`, `components/`)**:
   - Responsive workspace (`ChatWorkspace`, `Sidebar`, `FirstRunScreen`, `MessageItem`, `MarkdownContent`, `SettingsModal`, `SearchModal`) with `useShallow` selector hygiene, `React.memo`, keyboard focus traps, and WCAG AA contrast.
   - Static subpages `/about/` and `/diagnostics/` executing full **PyTorch FP32 Reference Fixture Parity** for all three models (`Boris-2-Think`, `Boris-2`, `KLM 1.6`) cleanly under both `/` and `/Nullai/`.
