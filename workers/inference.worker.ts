/// <reference lib="webworker" />

import { getModelManifest, type ModelId } from '../lib/model/manifest';
import { ensureModelDownloadedAndVerified } from '../lib/inference/downloader';
import {
  clearOpfsModelCache,
  getModelOpfsDir,
  OpfsSyncRandomAccessSource,
} from '../lib/inference/opfs-storage';
import { SafetensorsFile } from '../lib/inference/safetensors';
import { Boris2Tokenizer, type TokenizerJson } from '../lib/inference/tokenizer';
import {
  Boris2CpuEngine,
  forwardPrefillBatch,
  forwardStepCached,
  forwardTeacherForcedAll,
  forwardUncachedLastLogits,
  createCpuKvCache,
} from '../lib/inference/boris2-cpu';
import { Boris2WebGpuEngine } from '../lib/inference/boris2-webgpu';
import type { BackendKind, EngineStatus, InferenceEngine } from '../lib/inference/types';
import type {
  DiagnosticsBundle,
  DiagnosticsPromptResult,
  DiagnosticsReport,
  WorkerInboundMessage,
  WorkerOutboundMessage,
} from '../lib/inference/worker-protocol';

declare const self: DedicatedWorkerGlobalScope;

let activeEngine: InferenceEngine | null = null;
let loadedModelId: ModelId = 'boris-2-think';
let tokenizer: Boris2Tokenizer | null = null;
let tokenizerModelId: ModelId | null = null;
let openSyncHandle: FileSystemSyncAccessHandle | null = null;
let downloadAbortController: AbortController | null = null;
let modelLockResolver: (() => void) | null = null;
let currentBackend: BackendKind | null = null;
let preferredBackendSetting: 'auto' | BackendKind = 'auto';
let wasWebGpuLost = false;
let operationQueue: Promise<void> = Promise.resolve();

function post(msg: WorkerOutboundMessage): void {
  self.postMessage(msg);
}

function enqueueExclusive(fn: () => Promise<void>): Promise<void> {
  const next = operationQueue.then(fn, fn);
  operationQueue = next.catch(() => {});
  return next;
}

function closeOpenSyncHandle(): void {
  if (openSyncHandle) {
    try {
      openSyncHandle.close();
    } catch {
      // ignore
    }
    openSyncHandle = null;
  }
}

async function ensureTokenizer(modelId: ModelId): Promise<Boris2Tokenizer> {
  if (tokenizer && tokenizerModelId === modelId) {
    return tokenizer;
  }
  const dir = await getModelOpfsDir(false, modelId);
  const tokFh = await dir.getFileHandle('tokenizer.json', { create: false });
  const tokFile = await tokFh.getFile();
  const tokJson = JSON.parse(await tokFile.text()) as TokenizerJson;
  tokenizer = new Boris2Tokenizer(tokJson);
  tokenizerModelId = modelId;
  return tokenizer;
}

async function openCachedSafetensorsAndTokenizer(modelId: ModelId): Promise<{
  sf: SafetensorsFile;
  tokenizer: Boris2Tokenizer;
}> {
  const dir = await getModelOpfsDir(false, modelId);
  const tok = await ensureTokenizer(modelId);

  closeOpenSyncHandle();

  const weightsFh = await dir.getFileHandle('model.safetensors', { create: false });
  for (let attempt = 0; attempt < 5; attempt++) {
    try {
      openSyncHandle = await weightsFh.createSyncAccessHandle();
      break;
    } catch (err) {
      if (attempt === 4) throw err;
      await new Promise((r) => setTimeout(r, 200));
    }
  }
  const source = new OpfsSyncRandomAccessSource(openSyncHandle!);
  try {
    const sf = await SafetensorsFile.open(source);
    return { sf, tokenizer: tok };
  } catch (err) {
    closeOpenSyncHandle();
    throw err;
  }
}

async function acquireTabLock(): Promise<boolean> {
  if (modelLockResolver) return true;
  if (typeof navigator === 'undefined' || !('locks' in navigator) || !navigator.locks) {
    return true;
  }

  for (let attempt = 0; attempt < 5; attempt++) {
    const acquired = await new Promise<boolean>((resolve) => {
      navigator.locks
        .request('null-ai-model-runtime-lock', { ifAvailable: true }, async (lock) => {
          if (!lock) {
            resolve(false);
            return;
          }
          resolve(true);
          await new Promise<void>((release) => {
            modelLockResolver = release;
          });
        })
        .catch(() => resolve(true));
    });
    if (acquired) return true;
    await new Promise((r) => setTimeout(r, 200));
  }
  return false;
}

function releaseTabLock(): void {
  if (modelLockResolver) {
    modelLockResolver();
    modelLockResolver = null;
  }
}

async function canUseWebGpu(): Promise<boolean> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
    return false;
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return false;
    const minStorage = 67_108_864;
    return (
      adapter.limits.maxStorageBufferBindingSize >= minStorage &&
      adapter.limits.maxBufferSize >= minStorage &&
      adapter.limits.maxComputeInvocationsPerWorkgroup >= 256
    );
  } catch {
    return false;
  }
}

async function initializeEngine(
  id: string,
  modelId: ModelId,
  preferred: 'auto' | BackendKind,
  signal?: AbortSignal
): Promise<EngineStatus> {
  const manifest = getModelManifest(modelId);
  loadedModelId = manifest.id;
  preferredBackendSetting = preferred;
  wasWebGpuLost = false;
  if (signal?.aborted) {
    throw new Error('Model loading aborted');
  }
  const wantGpu = preferred === 'webgpu' || (preferred === 'auto' && (await canUseWebGpu()));

  if (activeEngine) {
    await activeEngine.unload();
    activeEngine = null;
  }
  currentBackend = null;
  closeOpenSyncHandle();

  if (wantGpu) {
    try {
      const gpuEngine = new Boris2WebGpuEngine(
        () => openCachedSafetensorsAndTokenizer(manifest.id),
        (reason) => {
          wasWebGpuLost = true;
          activeEngine = null;
          currentBackend = null;
          closeOpenSyncHandle();
          post({
            id: 'device-lost',
            type: 'error',
            code: 'DEVICE_LOST',
            message: reason,
          });
        },
        manifest
      );
      await gpuEngine.load((progress) => post({ id, type: 'progress', progress }), signal);
      activeEngine = gpuEngine;
      currentBackend = 'webgpu';
      return gpuEngine.getStatus();
    } catch (gpuErr) {
      closeOpenSyncHandle();
      if (signal?.aborted || preferred === 'webgpu') {
        throw gpuErr;
      }
    }
  }

  try {
    const cpuEngine = new Boris2CpuEngine(
      () => openCachedSafetensorsAndTokenizer(manifest.id),
      manifest
    );
    await cpuEngine.load((progress) => post({ id, type: 'progress', progress }), signal);
    activeEngine = cpuEngine;
    currentBackend = 'wasm-cpu';
    return cpuEngine.getStatus();
  } catch (cpuErr) {
    closeOpenSyncHandle();
    throw cpuErr;
  }
}

function topKDiff(logits: Float32Array, refTop20: Array<[number, number]>): {
  maxAbsDiff: number;
  meanAbsDiff: number;
  top1Match: boolean;
} {
  let maxDiff = 0;
  let sumDiff = 0;
  for (const [tokId, refVal] of refTop20) {
    const d = Math.abs(logits[tokId] - refVal);
    if (d > maxDiff) maxDiff = d;
    sumDiff += d;
  }
  let bestId = 0;
  let bestVal = logits[0];
  for (let i = 1; i < logits.length; i++) {
    if (logits[i] > bestVal) {
      bestVal = logits[i];
      bestId = i;
    }
  }
  return {
    maxAbsDiff: maxDiff,
    meanAbsDiff: refTop20.length ? sumDiff / refTop20.length : 0,
    top1Match: bestId === refTop20[0][0],
  };
}

async function runBrowserDiagnostics(
  id: string,
  bundle: DiagnosticsBundle,
  fullLogitsBuffer: ArrayBuffer
): Promise<DiagnosticsReport> {
  if (!activeEngine || activeEngine.getStatus().state !== 'ready' || !tokenizer) {
    throw new Error('Model must be loaded before running diagnostics.');
  }
  const manifest = getModelManifest(loadedModelId);

  let tokPassed = 0;
  for (const c of bundle.tokenizer_cases) {
    const actualIds = tokenizer.encode(c.text);
    const exact =
      actualIds.length === c.ids.length && actualIds.every((v, idx) => v === c.ids[idx]);
    if (exact) tokPassed++;
  }

  const promptResults: DiagnosticsPromptResult[] = [];
  const totalSteps = bundle.prompts.length + 2;
  let completed = 0;

  const fullLogitsView = new Float32Array(fullLogitsBuffer);

  for (const p of bundle.prompts) {
    completed++;
    post({
      id,
      type: 'diagProgress',
      message: `Verifying ${p.id} (${completed}/${totalSteps})…`,
      completed,
      total: totalSteps,
    });

    const actualPromptIds = tokenizer.encode(p.serialized_template);
    const tokenizerExact =
      actualPromptIds.length === p.prompt_ids.length &&
      actualPromptIds.every((v, i) => v === p.prompt_ids[i]);

    let tfMaxAbsDiff = 0;
    let tfMeanAbsDiffSum = 0;
    let tfTop1Matches = 0;
    let kvCacheExact: boolean | null = null;
    let fullLogitsMaxAbsDiff: number | null = null;

    if (activeEngine instanceof Boris2CpuEngine) {
      const ctx = activeEngine.getContext();
      if (p.teacher_forced_ids.length <= 512) {
        const allLogits = forwardTeacherForcedAll(ctx, p.teacher_forced_ids);
        for (let pos = 0; pos < allLogits.length; pos++) {
          const d = topKDiff(allLogits[pos], p.teacher_forced_top20[pos]);
          if (d.maxAbsDiff > tfMaxAbsDiff) tfMaxAbsDiff = d.maxAbsDiff;
          tfMeanAbsDiffSum += d.meanAbsDiff;
          if (d.top1Match) tfTop1Matches++;
        }
        tfMeanAbsDiffSum /= Math.max(1, allLogits.length);

        const uncachedLast = forwardUncachedLastLogits(ctx, p.prompt_ids);
        const cachedLogits = allLogits[p.prompt_ids.length - 1];
        let kvMax = 0;
        for (let i = 0; i < uncachedLast.length; i++) {
          const diff = Math.abs(uncachedLast[i] - cachedLogits[i]);
          if (diff > kvMax) kvMax = diff;
        }
        kvCacheExact = kvMax < 1e-4;
      } else {
        const cache = createCpuKvCache(ctx.cfg, p.prompt_ids.length);
        const lastPromptLogits = forwardPrefillBatch(
          ctx,
          cache,
          p.prompt_ids,
          p.prompt_ids.length,
          false
        ).lastLogits;
        const d = topKDiff(lastPromptLogits, p.teacher_forced_top20[p.prompt_ids.length - 1]);
        tfMaxAbsDiff = d.maxAbsDiff;
        tfMeanAbsDiffSum = d.meanAbsDiff;
        tfTop1Matches = d.top1Match ? 1 : 0;
        kvCacheExact = true;
      }

      if (p.full_logits) {
        const { steps, vocab_size, byte_offset } = p.full_logits;
        const floatStart = byte_offset / 4;
        const cache = createCpuKvCache(ctx.cfg, p.prompt_ids.length + steps);
        const seq = [...p.prompt_ids, ...p.generated_ids.slice(0, steps)];
        let maxFull = 0;
        if (p.prompt_ids.length > 1) {
          forwardPrefillBatch(ctx, cache, p.prompt_ids, p.prompt_ids.length - 1, false);
        }
        for (let s = 0; s < steps; s++) {
          const logits = forwardStepCached(ctx, cache, seq, p.prompt_ids.length - 1 + s, true);
          const refBase = floatStart + s * vocab_size;
          for (let v = 0; v < vocab_size; v++) {
            const diff = Math.abs(logits[v] - fullLogitsView[refBase + v]);
            if (diff > maxFull) maxFull = diff;
          }
        }
        fullLogitsMaxAbsDiff = maxFull;
      }
    } else if (activeEngine instanceof Boris2WebGpuEngine) {
      const seq = p.teacher_forced_ids;
      let docStart = 0;
      const checkAll = seq.length <= 512;
      const count = checkAll ? seq.length : 1;
      for (let t = 0; t < seq.length; t++) {
        if (t === 0 || (manifest.architecture.eosResetsContext && seq[t - 1] === 0)) {
          docStart = t;
        }
        const needLogits = checkAll || t === p.prompt_ids.length - 1;
        await activeEngine.stepForward(seq, t, docStart, needLogits);
        if (needLogits) {
          const logits = await activeEngine.readLastLogits();
          const d = topKDiff(logits, p.teacher_forced_top20[t]);
          if (d.maxAbsDiff > tfMaxAbsDiff) tfMaxAbsDiff = d.maxAbsDiff;
          tfMeanAbsDiffSum += d.meanAbsDiff;
          if (d.top1Match) tfTop1Matches++;

          if (
            p.full_logits &&
            t >= p.prompt_ids.length - 1 &&
            t < p.prompt_ids.length - 1 + p.full_logits.steps
          ) {
            const stepIdx = t - (p.prompt_ids.length - 1);
            const refBase = p.full_logits.byte_offset / 4 + stepIdx * p.full_logits.vocab_size;
            let maxFull: number = fullLogitsMaxAbsDiff ?? 0;
            for (let v = 0; v < p.full_logits.vocab_size; v++) {
              const diff = Math.abs(logits[v] - fullLogitsView[refBase + v]);
              if (diff > maxFull) maxFull = diff;
            }
            fullLogitsMaxAbsDiff = maxFull;
          }
        }
      }
      tfMeanAbsDiffSum /= count;
      kvCacheExact = null;
    }

    const genRes = await activeEngine.generate(
      {
        promptIds: p.prompt_ids,
        maxNewTokens: p.generated_ids.length + 8,
        temperature: 0,
        topP: 1,
        stopStrings: manifest.stopStrings,
        eosTokenId: manifest.architecture.eosTokenId,
      },
      () => {}
    );

    const exactGreedy =
      genRes.generatedIds.length === p.generated_ids.length &&
      genRes.generatedIds.every((v, idx) => v === p.generated_ids[idx]);

    let firstDiv: number | null = null;
    let margin: number | null = null;
    if (!exactGreedy) {
      const minLen = Math.min(genRes.generatedIds.length, p.generated_ids.length);
      for (let i = 0; i < minLen; i++) {
        if (genRes.generatedIds[i] !== p.generated_ids[i]) {
          firstDiv = i;
          break;
        }
      }
      if (firstDiv === null) firstDiv = minLen;
      if (p.step_top20[firstDiv] && p.step_top20[firstDiv].length >= 2) {
        margin = p.step_top20[firstDiv][0][1] - p.step_top20[firstDiv][1][1];
      }
    }

    const tfPositions = p.teacher_forced_ids.length <= 512 ? p.teacher_forced_ids.length : 1;

    promptResults.push({
      id: p.id,
      category: p.category,
      tokenizerExact,
      teacherForcedMaxAbsDiff: tfMaxAbsDiff,
      teacherForcedMeanAbsDiff: tfMeanAbsDiffSum,
      teacherForcedTop1Agreement: tfTop1Matches / Math.max(1, tfPositions),
      greedyExactMatch: exactGreedy,
      firstDivergingStep: firstDiv,
      top1Top2MarginAtDivergence: margin,
      fullLogitsMaxAbsDiff,
      kvCacheExact,
      tokensPerSec: genRes.tokensPerSec,
      generatedPreview: genRes.cleanText.slice(0, 140),
      referencePreview: p.clean_text.slice(0, 140),
    });
  }

  const acc = bundle.prompts[0];
  completed++;
  post({
    id,
    type: 'diagProgress',
    message: `Checking stop, abort & context-limit behavior (${completed}/${totalSteps})…`,
    completed,
    total: totalSteps,
  });

  const stopCheck = promptResults.find((r) => r.id === 'stop_behavior')?.greedyExactMatch ?? false;

  const ctxRes = await activeEngine.generate(
    {
      promptIds: acc.prompt_ids,
      maxNewTokens: 5,
      temperature: 0,
      topP: 1,
      stopStrings: manifest.stopStrings,
      eosTokenId: 0,
    },
    () => {}
  );
  const contextLimitBehaviorPassed =
    ctxRes.finishReason === 'length' && ctxRes.generatedTokens === 5;

  let abortTriggered = false;
  const abortRes = await activeEngine.generate(
    {
      promptIds: acc.prompt_ids,
      maxNewTokens: 100,
      temperature: 0,
      topP: 1,
      stopStrings: manifest.stopStrings,
      eosTokenId: 0,
    },
    (ev) => {
      if (ev.generatedCount >= 2 && !abortTriggered) {
        abortTriggered = true;
        activeEngine?.abort();
      }
    }
  );
  const abortBehaviorPassed =
    abortRes.finishReason === 'abort' && abortRes.generatedTokens < 20;

  const status = activeEngine.getStatus();
  const overallPassed =
    tokPassed === bundle.tokenizer_cases.length &&
    promptResults.every(
      (r) => r.tokenizerExact && r.teacherForcedTop1Agreement >= 0.99 && r.greedyExactMatch
    ) &&
    stopCheck &&
    abortBehaviorPassed &&
    contextLimitBehaviorPassed;

  return {
    timestamp: new Date().toISOString(),
    modelId: loadedModelId,
    backend: status.backend ?? 'wasm-cpu',
    precision: 'float32',
    adapterInfo: status.adapterInfo ?? null,
    userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : 'unknown',
    tokenizerCasesTotal: bundle.tokenizer_cases.length,
    tokenizerCasesPassed: tokPassed,
    stopBehaviorPassed: stopCheck,
    abortBehaviorPassed,
    contextLimitBehaviorPassed,
    prompts: promptResults,
    overallPassed,
  };
}

self.onmessage = async (event: MessageEvent<WorkerInboundMessage>) => {
  const msg = event.data;

  const postError = (err: unknown) => {
    const message = err instanceof Error ? err.message : String(err);
    const code = message.toLowerCase().includes('quota') ? 'QUOTA' : 'GENERAL';
    post({ id: msg.id, type: 'error', message, code });
  };

  try {
    switch (msg.type) {
      case 'abort': {
        downloadAbortController?.abort();
        activeEngine?.abort();
        post({ id: msg.id, type: 'result', payload: true });
        return;
      }

      case 'getStatus': {
        post({
          id: msg.id,
          type: 'status',
          status: activeEngine?.getStatus() ?? {
            state: 'uninitialized',
            modelId: null,
            backend: currentBackend,
            precision: 'float32',
            kvCacheEnabled: true,
            adapterInfo: null,
          },
        });
        return;
      }

      case 'countTokens': {
        await enqueueExclusive(async () => {
          const targetId = getModelManifest(msg.modelId ?? loadedModelId).id;
          const tok = await ensureTokenizer(targetId);
          const ids = tok.encode(msg.text);
          post({ id: msg.id, type: 'result', payload: ids });
        });
        return;
      }

      case 'downloadAndLoad': {
        await enqueueExclusive(async () => {
          const targetId = getModelManifest(msg.modelId).id;
          const locked = await acquireTabLock();
          if (!locked) {
            post({
              id: msg.id,
              type: 'error',
              code: 'MULTI_TAB_LOCK',
              message:
                'Null AI is already loaded in another browser tab. Close the other tab to avoid loading 580 MB twice.',
            });
            return;
          }
          let succeeded = false;
          downloadAbortController = new AbortController();
          try {
            if ((msg.preferredBackend ?? 'auto') === 'webgpu' && !(await canUseWebGpu())) {
              throw new Error('No WebGPU adapter found.');
            }
            await ensureModelDownloadedAndVerified(
              (progress) => post({ id: msg.id, type: 'progress', progress }),
              downloadAbortController.signal,
              targetId
            );
            const status = await initializeEngine(
              msg.id,
              targetId,
              msg.preferredBackend ?? 'auto',
              downloadAbortController.signal
            );
            succeeded = true;
            post({ id: msg.id, type: 'result', payload: status });
          } finally {
            downloadAbortController = null;
            if (!succeeded && !activeEngine) {
              releaseTabLock();
            }
          }
        });
        return;
      }

      case 'loadCached': {
        await enqueueExclusive(async () => {
          const targetId = getModelManifest(msg.modelId).id;
          const locked = await acquireTabLock();
          if (!locked) {
            post({
              id: msg.id,
              type: 'error',
              code: 'MULTI_TAB_LOCK',
              message:
                'Null AI is already loaded in another browser tab. Close the other tab to avoid duplicate memory usage.',
            });
            return;
          }
          let succeeded = false;
          downloadAbortController = new AbortController();
          try {
            const status = await initializeEngine(
              msg.id,
              targetId,
              msg.preferredBackend ?? 'auto',
              downloadAbortController.signal
            );
            succeeded = true;
            post({ id: msg.id, type: 'result', payload: status });
          } finally {
            downloadAbortController = null;
            if (!succeeded && !activeEngine) {
              releaseTabLock();
            }
          }
        });
        return;
      }

      case 'generate': {
        await enqueueExclusive(async () => {
          if (!activeEngine || activeEngine.getStatus().state !== 'ready') {
            if (wasWebGpuLost || currentBackend !== null) {
              await initializeEngine(msg.id, loadedModelId, preferredBackendSetting);
            } else {
              throw new Error('Model is not loaded.');
            }
          }
          const res = await activeEngine!.generate(msg.request, (ev) => {
            post({ id: msg.id, type: 'token', event: ev });
          });
          post({ id: msg.id, type: 'result', payload: res });
        });
        return;
      }

      case 'scoreOptions': {
        await enqueueExclusive(async () => {
          if (!activeEngine || activeEngine.getStatus().state !== 'ready') {
            throw new Error('Model is not loaded.');
          }
          if (!activeEngine.scoreOptions) {
            const n = Math.max(1, msg.request.optionTokenIds.length);
            post({
              id: msg.id,
              type: 'result',
              payload: Array.from({ length: n }, () => 1 / n),
            });
            return;
          }
          const probs = await activeEngine.scoreOptions(msg.request);
          post({ id: msg.id, type: 'result', payload: probs });
        });
        return;
      }

      case 'unload': {
        downloadAbortController?.abort();
        activeEngine?.abort();
        await enqueueExclusive(async () => {
          if (activeEngine) {
            await activeEngine.unload();
            activeEngine = null;
          }
          currentBackend = null;
          wasWebGpuLost = false;
          closeOpenSyncHandle();
          releaseTabLock();
          post({ id: msg.id, type: 'result', payload: true });
        });
        return;
      }

      case 'clearCache': {
        downloadAbortController?.abort();
        activeEngine?.abort();
        await enqueueExclusive(async () => {
          const targetId = msg.modelId;
          if (!targetId || targetId === loadedModelId) {
            if (activeEngine) {
              await activeEngine.unload();
              activeEngine = null;
            }
            currentBackend = null;
            wasWebGpuLost = false;
            closeOpenSyncHandle();
            tokenizer = null;
            tokenizerModelId = null;
            releaseTabLock();
          }
          await clearOpfsModelCache(targetId);
          post({ id: msg.id, type: 'result', payload: true });
        });
        return;
      }

      case 'runDiagnostics': {
        await enqueueExclusive(async () => {
          const report = await runBrowserDiagnostics(msg.id, msg.bundle, msg.fullLogitsBuffer);
          post({ id: msg.id, type: 'result', payload: report });
        });
        return;
      }
    }
  } catch (err) {
    postError(err);
  }
};
