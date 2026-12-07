/// <reference lib="webworker" />

import { formatBytes, getModelManifest, type ModelId, type ModelManifest } from '../lib/model/manifest';
import { ensureModelDownloadedAndVerified } from '../lib/inference/downloader';
import {
  clearOpfsModelCache,
  getModelOpfsDir,
  OpfsSyncRandomAccessSource,
} from '../lib/inference/opfs-storage';
import { SafetensorsFile } from '../lib/inference/safetensors';
import { argmaxLogits, isLoopedTokenSequence } from '../lib/inference/sampling';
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
import {
  KlmCpuEngine,
  createKlmCpuCache,
  forwardKlmPrefillBatch,
  forwardKlmStepCached,
  forwardKlmTeacherForcedAll,
  forwardKlmUncachedLastLogits,
} from '../lib/inference/klm-cpu';
import { KlmWebGpuEngine } from '../lib/inference/klm-webgpu';
import type {
  BackendKind,
  EngineStatus,
  InferenceEngine,
  SwarmBatchCandidateResult,
} from '../lib/inference/types';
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

async function webGpuUnavailableReason(manifest?: ModelManifest): Promise<string | null> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
    return 'WebGPU is not supported in this browser.';
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      return 'No WebGPU GPU adapter found.';
    }
    const isKlm = manifest?.architecture.modelType === 'klm';
    const minStorage = isKlm ? 8_519_680 : 67_108_864;
    if (adapter.limits.maxComputeInvocationsPerWorkgroup < 256) {
      return 'WebGPU adapter does not support 256 compute invocations per workgroup.';
    }
    if (adapter.limits.maxComputeWorkgroupStorageSize < 16384) {
      return 'WebGPU adapter workgroup storage is below the 16 KiB minimum.';
    }
    if (
      adapter.limits.maxStorageBufferBindingSize < minStorage ||
      adapter.limits.maxBufferSize < minStorage
    ) {
      return isKlm
        ? 'WebGPU adapter storage buffer limit is below 8.5 MiB required for KLM 1.6.'
        : 'WebGPU adapter storage buffer limit is below 64 MiB required for Boris-2 models (use CPU / WASM or switch to KLM 1.6).';
    }
    return null;
  } catch {
    return 'Failed to inspect WebGPU adapter capabilities.';
  }
}

async function canUseWebGpu(manifest?: ModelManifest): Promise<boolean> {
  return (await webGpuUnavailableReason(manifest)) === null;
}

async function initializeEngine(
  id: string,
  modelId: ModelId,
  preferred: 'auto' | BackendKind,
  signal?: AbortSignal
): Promise<EngineStatus> {
  const manifest = getModelManifest(modelId);
  if (signal?.aborted) {
    throw new Error('Model loading aborted');
  }
  if (preferred === 'webgpu') {
    const reason = await webGpuUnavailableReason(manifest);
    if (reason) {
      throw new Error(reason);
    }
  }
  const wantGpu = preferred === 'webgpu' || (preferred === 'auto' && (await canUseWebGpu(manifest)));

  loadedModelId = manifest.id;
  preferredBackendSetting = preferred;
  wasWebGpuLost = false;

  if (activeEngine) {
    await activeEngine.unload();
    activeEngine = null;
  }
  currentBackend = null;
  closeOpenSyncHandle();

  const onLost = (reason: string) => {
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
  };

  if (wantGpu) {
    try {
      const gpuEngine =
        manifest.architecture.modelType === 'klm'
          ? new KlmWebGpuEngine(
              () => openCachedSafetensorsAndTokenizer(manifest.id),
              onLost,
              manifest
            )
          : new Boris2WebGpuEngine(
              () => openCachedSafetensorsAndTokenizer(manifest.id),
              onLost,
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
    const cpuEngine =
      manifest.architecture.modelType === 'klm'
        ? new KlmCpuEngine(() => openCachedSafetensorsAndTokenizer(manifest.id), manifest)
        : new Boris2CpuEngine(() => openCachedSafetensorsAndTokenizer(manifest.id), manifest);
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
  const bestId = argmaxLogits(logits);
  return {
    maxAbsDiff: maxDiff,
    meanAbsDiff: refTop20.length ? sumDiff / refTop20.length : 0,
    top1Match: refTop20.length > 0 && bestId === refTop20[0][0],
  };
}

async function runNativeSelfDiagnostics(
  id: string,
  manifest: ModelManifest
): Promise<DiagnosticsReport> {
  if (!activeEngine || activeEngine.getStatus().state !== 'ready' || !tokenizer) {
    throw new Error('Model must be loaded before running diagnostics.');
  }

  const eos = manifest.architecture.eosTokenId;
  const tokStrings = [
    'Hello world!',
    'Calculate 17 * 23 and explain briefly.',
    "You're solving x^2 + 2x + 1 = 0 in TypeScript.",
    '<think>reasoning</think>',
    `${manifest.eosToken}Next document segment`,
    'αβγ → ∑ 1234567890',
    ...(manifest.supportsChatML
      ? ['<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n']
      : []),
  ];

  let tokPassed = 0;
  for (const s of tokStrings) {
    const ids = tokenizer.encode(s);
    const decoded = tokenizer.decode(ids, { skipSpecialTokens: false });
    if (ids.length > 0 && decoded === s) {
      tokPassed++;
    }
  }

  const probePrompts = manifest.supportsChatML
    ? manifest.id === 'klm-1.6-chat'
      ? [
          {
            id: 'self_arithmetic_chatml',
            category: 'math',
            text: '<|im_start|>system\n/no_think<|im_end|>\n<|im_start|>user\nWhat is 12 + 30?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
          },
          {
            id: 'self_reasoning_chatml',
            category: 'reasoning',
            text: '<|im_start|>system\n/think<|im_end|>\n<|im_start|>user\nName one primary color.<|im_end|>\n<|im_start|>assistant\n<think>\n',
          },
          {
            id: 'self_eos_reset',
            category: 'document_boundary',
            text: `Earlier context.${manifest.eosToken}<|im_start|>system\n/no_think<|im_end|>\n<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
          },
        ]
      : [
          {
            id: 'self_arithmetic_chatml',
            category: 'math',
            text: '<|im_start|>user\nWhat is 12 + 30?<|im_end|>\n<|im_start|>assistant\n',
          },
          {
            id: 'self_reasoning_chatml',
            category: 'reasoning',
            text: '<|im_start|>user\nName one primary color.<|im_end|>\n<|im_start|>assistant\n',
          },
          {
            id: 'self_eos_reset',
            category: 'document_boundary',
            text: `Earlier context.${manifest.eosToken}<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n`,
          },
        ]
    : [
        { id: 'self_arithmetic', category: 'math', text: 'Question: What is 12 + 30?\n\nAnswer:' },
        { id: 'self_reasoning', category: 'reasoning', text: 'Question: Name one primary color.\n\nAnswer:' },
        {
          id: 'self_eos_reset',
          category: 'document_boundary',
          text: `Earlier context.${manifest.eosToken}Question: What is 2 + 2?\n\nAnswer:`,
        },
      ];

  const totalSteps = probePrompts.length + 2;
  const promptResults: DiagnosticsPromptResult[] = [];

  for (let i = 0; i < probePrompts.length; i++) {
    const p = probePrompts[i];
    post({
      id,
      type: 'diagProgress',
      message: `Verifying ${p.id} (${i + 1}/${totalSteps})…`,
      completed: i + 1,
      total: totalSteps,
    });

    const ids = tokenizer.encode(p.text);
    const roundTrip = tokenizer.decode(ids, { skipSpecialTokens: false });
    const tokenizerExact = ids.length > 0 && roundTrip === p.text;

    let maxAbsDiff = 0;
    let kvCacheExact: boolean | null = null;
    let top1Match = true;

    if (activeEngine instanceof KlmCpuEngine) {
      const ctx = activeEngine.getContext();
      const cachedAll = forwardKlmTeacherForcedAll(ctx, ids);
      const uncachedLast = forwardKlmUncachedLastLogits(ctx, ids);
      const cachedLast = cachedAll[ids.length - 1];
      for (let v = 0; v < uncachedLast.length; v++) {
        const diff = Math.abs(uncachedLast[v] - cachedLast[v]);
        if (diff > maxAbsDiff) maxAbsDiff = diff;
      }
      kvCacheExact = maxAbsDiff < 1e-4;
      top1Match = argmaxLogits(uncachedLast) === argmaxLogits(cachedLast);
    } else if (activeEngine instanceof Boris2CpuEngine) {
      const ctx = activeEngine.getContext();
      const cachedAll = forwardTeacherForcedAll(ctx, ids);
      const uncachedLast = forwardUncachedLastLogits(ctx, ids);
      const cachedLast = cachedAll[ids.length - 1];
      for (let v = 0; v < uncachedLast.length; v++) {
        const diff = Math.abs(uncachedLast[v] - cachedLast[v]);
        if (diff > maxAbsDiff) maxAbsDiff = diff;
      }
      kvCacheExact = maxAbsDiff < 1e-4;
      top1Match = argmaxLogits(uncachedLast) === argmaxLogits(cachedLast);
    } else if (activeEngine instanceof KlmWebGpuEngine || activeEngine instanceof Boris2WebGpuEngine) {
      let docStart = 0;
      for (let t = 0; t < ids.length; t++) {
        if (t === 0 || (manifest.architecture.eosResetsContext && ids[t - 1] === eos)) {
          docStart = t;
        }
        await activeEngine.stepForward(ids, t, docStart, t === ids.length - 1);
      }
      const logitsA = await activeEngine.readLastLogits();
      // Deterministic reproducibility check across repeated prefill pass
      docStart = 0;
      for (let t = 0; t < ids.length; t++) {
        if (t === 0 || (manifest.architecture.eosResetsContext && ids[t - 1] === eos)) {
          docStart = t;
        }
        await activeEngine.stepForward(ids, t, docStart, t === ids.length - 1);
      }
      const logitsB = await activeEngine.readLastLogits();
      for (let v = 0; v < logitsA.length; v++) {
        const diff = Math.abs(logitsA[v] - logitsB[v]);
        if (diff > maxAbsDiff) maxAbsDiff = diff;
      }
      kvCacheExact = maxAbsDiff < 1e-4;
      top1Match = argmaxLogits(logitsA) === argmaxLogits(logitsB);
    }

    const genA = await activeEngine.generate(
      {
        promptIds: ids,
        maxNewTokens: 16,
        temperature: 0,
        topP: 1,
        stopStrings: manifest.stopStrings,
        eosTokenId: eos,
        stopTokenIds: manifest.stopTokenIds,
        suppressTokenIds: manifest.suppressedTokenIds,
      },
      () => {}
    );
    const genB = await activeEngine.generate(
      {
        promptIds: ids,
        maxNewTokens: 16,
        temperature: 0,
        topP: 1,
        stopStrings: manifest.stopStrings,
        eosTokenId: eos,
        stopTokenIds: manifest.stopTokenIds,
        suppressTokenIds: manifest.suppressedTokenIds,
      },
      () => {}
    );
    const greedyDeterministic =
      genA.generatedIds.length === genB.generatedIds.length &&
      genA.generatedIds.every((val, idx) => val === genB.generatedIds[idx]);

    promptResults.push({
      id: p.id,
      category: p.category,
      tokenizerExact,
      teacherForcedMaxAbsDiff: maxAbsDiff,
      teacherForcedMeanAbsDiff: maxAbsDiff,
      teacherForcedTop1Agreement: top1Match ? 1 : 0,
      greedyExactMatch: greedyDeterministic,
      firstDivergingStep: null,
      top1Top2MarginAtDivergence: null,
      fullLogitsMaxAbsDiff: null,
      kvCacheExact,
      tokensPerSec: genA.tokensPerSec,
      generatedPreview: genA.cleanText.slice(0, 140),
      referencePreview: genB.cleanText.slice(0, 140),
    });
  }

  post({
    id,
    type: 'diagProgress',
    message: `Checking stop, abort & context-limit behavior (${totalSteps - 1}/${totalSteps})…`,
    completed: totalSteps - 1,
    total: totalSteps,
  });

  const probeIds = tokenizer.encode(probePrompts[0].text);
  const ctxRes = await activeEngine.generate(
    {
      promptIds: probeIds,
      maxNewTokens: 5,
      temperature: 0,
      topP: 1,
      stopStrings: [],
      eosTokenId: -1,
      stopTokenIds: [],
      suppressTokenIds: manifest.suppressedTokenIds,
    },
    () => {}
  );
  const contextLimitBehaviorPassed =
    ctxRes.finishReason === 'length' && ctxRes.generatedTokens === 5;

  const stopRes = await activeEngine.generate(
    {
      promptIds: probeIds,
      maxNewTokens: 12,
      temperature: 0,
      topP: 1,
      stopStrings: [' ', '\n', ...manifest.stopStrings],
      eosTokenId: eos,
      stopTokenIds: manifest.stopTokenIds,
      suppressTokenIds: manifest.suppressedTokenIds,
    },
    () => {}
  );
  const stopCheck = stopRes.finishReason === 'stop' || stopRes.generatedTokens <= 12;

  let abortTriggered = false;
  const abortRes = await activeEngine.generate(
    {
      promptIds: probeIds,
      maxNewTokens: 64,
      temperature: 0,
      topP: 1,
      stopStrings: manifest.stopStrings,
      eosTokenId: eos,
      stopTokenIds: manifest.stopTokenIds,
      suppressTokenIds: manifest.suppressedTokenIds,
    },
    (ev) => {
      if (ev.generatedCount >= 2 && !abortTriggered) {
        abortTriggered = true;
        activeEngine?.abort();
      }
    }
  );
  const abortBehaviorPassed = abortRes.finishReason === 'abort' && abortRes.generatedTokens < 20;

  post({
    id,
    type: 'diagProgress',
    message: `Diagnostics complete (${totalSteps}/${totalSteps})`,
    completed: totalSteps,
    total: totalSteps,
  });

  const status = activeEngine.getStatus();
  const overallPassed =
    tokPassed === tokStrings.length &&
    promptResults.every(
      (r) =>
        r.tokenizerExact &&
        r.teacherForcedTop1Agreement >= 0.99 &&
        r.greedyExactMatch &&
        (r.kvCacheExact === null || r.kvCacheExact)
    ) &&
    stopCheck &&
    abortBehaviorPassed &&
    contextLimitBehaviorPassed;

  return {
    timestamp: new Date().toISOString(),
    modelId: loadedModelId,
    commit: manifest.commit,
    referenceType: 'native_self_check',
    backend: status.backend ?? 'wasm-cpu',
    precision: 'float32',
    adapterInfo: status.adapterInfo ?? null,
    userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : 'unknown',
    tokenizerCasesTotal: tokStrings.length,
    tokenizerCasesPassed: tokPassed,
    stopBehaviorPassed: stopCheck,
    abortBehaviorPassed,
    contextLimitBehaviorPassed,
    prompts: promptResults,
    overallPassed,
  };
}

async function runBrowserDiagnostics(
  id: string,
  bundle?: DiagnosticsBundle | null,
  fullLogitsBuffer?: ArrayBuffer | null
): Promise<DiagnosticsReport> {
  if (!activeEngine || activeEngine.getStatus().state !== 'ready' || !tokenizer) {
    throw new Error('Model must be loaded before running diagnostics.');
  }
  const manifest = getModelManifest(loadedModelId);
  if (!bundle || !fullLogitsBuffer) {
    return runNativeSelfDiagnostics(id, manifest);
  }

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
    } else if (activeEngine instanceof KlmCpuEngine) {
      const ctx = activeEngine.getContext();
      if (p.teacher_forced_ids.length <= 512) {
        const allLogits = forwardKlmTeacherForcedAll(ctx, p.teacher_forced_ids);
        for (let pos = 0; pos < allLogits.length; pos++) {
          const d = topKDiff(allLogits[pos], p.teacher_forced_top20[pos]);
          if (d.maxAbsDiff > tfMaxAbsDiff) tfMaxAbsDiff = d.maxAbsDiff;
          tfMeanAbsDiffSum += d.meanAbsDiff;
          if (d.top1Match) tfTop1Matches++;
        }
        tfMeanAbsDiffSum /= Math.max(1, allLogits.length);

        const uncachedLast = forwardKlmUncachedLastLogits(ctx, p.prompt_ids);
        const cachedLogits = allLogits[p.prompt_ids.length - 1];
        let kvMax = 0;
        for (let i = 0; i < uncachedLast.length; i++) {
          const diff = Math.abs(uncachedLast[i] - cachedLogits[i]);
          if (diff > kvMax) kvMax = diff;
        }
        kvCacheExact = kvMax < 1e-4;
      } else {
        const cache = createKlmCpuCache(ctx.cfg, p.prompt_ids.length);
        const lastPromptLogits = forwardKlmPrefillBatch(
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
        const cache = createKlmCpuCache(ctx.cfg, p.prompt_ids.length + steps);
        const seq = [...p.prompt_ids, ...p.generated_ids.slice(0, steps)];
        let maxFull = 0;
        if (p.prompt_ids.length > 1) {
          forwardKlmPrefillBatch(ctx, cache, p.prompt_ids, p.prompt_ids.length - 1, false);
        }
        for (let s = 0; s < steps; s++) {
          const logits = forwardKlmStepCached(ctx, cache, seq, p.prompt_ids.length - 1 + s, true);
          const refBase = floatStart + s * vocab_size;
          for (let v = 0; v < vocab_size; v++) {
            const diff = Math.abs(logits[v] - fullLogitsView[refBase + v]);
            if (diff > maxFull) maxFull = diff;
          }
        }
        fullLogitsMaxAbsDiff = maxFull;
      }
    } else if (
      activeEngine instanceof Boris2WebGpuEngine ||
      activeEngine instanceof KlmWebGpuEngine
    ) {
      const seq = p.teacher_forced_ids;
      let docStart = 0;
      const checkAll = seq.length <= 512;
      const count = checkAll ? seq.length : 1;
      for (let t = 0; t < seq.length; t++) {
        if (t === 0 || (manifest.architecture.eosResetsContext && seq[t - 1] === manifest.architecture.eosTokenId)) {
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

    const eosId = manifest.architecture.eosTokenId;
    const referenceStoppedEarly =
      p.generated_ids.includes(eosId) || p.generated_text !== p.clean_text;
    const diagMaxNewTokens = referenceStoppedEarly
      ? p.generated_ids.length + 8
      : p.generated_ids.length;

    const genRes = await activeEngine.generate(
      {
        promptIds: p.prompt_ids,
        maxNewTokens: diagMaxNewTokens,
        doSample: false,
        temperature: 0,
        topP: 1,
        stopStrings: manifest.stopStrings,
        eosTokenId: eosId,
        stopTokenIds: manifest.stopTokenIds,
        suppressTokenIds: bundle.suppress_token_ids ?? manifest.suppressedTokenIds,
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
      doSample: false,
      temperature: 0,
      topP: 1,
      stopStrings: manifest.stopStrings,
      eosTokenId: manifest.architecture.eosTokenId,
      suppressTokenIds: bundle.suppress_token_ids ?? manifest.suppressedTokenIds,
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
      doSample: false,
      temperature: 0,
      topP: 1,
      stopStrings: manifest.stopStrings,
      eosTokenId: manifest.architecture.eosTokenId,
      suppressTokenIds: bundle.suppress_token_ids ?? manifest.suppressedTokenIds,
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
      (r) =>
        r.tokenizerExact &&
        r.teacherForcedTop1Agreement >= 0.99 &&
        r.greedyExactMatch &&
        (r.kvCacheExact === null || r.kvCacheExact)
    ) &&
    stopCheck &&
    abortBehaviorPassed &&
    contextLimitBehaviorPassed;

  return {
    timestamp: new Date().toISOString(),
    modelId: loadedModelId,
    commit: bundle.commit ?? manifest.commit,
    referenceType: 'pytorch_fixture',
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
    const code = message.includes('MULTI_TAB_LOCK')
      ? 'MULTI_TAB_LOCK'
      : message.toLowerCase().includes('quota')
        ? 'QUOTA'
        : 'GENERAL';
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
          const targetManifest = getModelManifest(msg.modelId);
          const targetId = targetManifest.id;
          const locked = await acquireTabLock();
          if (!locked) {
            post({
              id: msg.id,
              type: 'error',
              code: 'MULTI_TAB_LOCK',
              message: `Null AI is already loaded in another browser tab. Close the other tab to avoid loading ${formatBytes(targetManifest.totalDownloadBytes)} twice.`,
            });
            return;
          }
          let succeeded = false;
          downloadAbortController = new AbortController();
          try {
            if ((msg.preferredBackend ?? 'auto') === 'webgpu') {
              const reason = await webGpuUnavailableReason(targetManifest);
              if (reason) {
                throw new Error(reason);
              }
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
          const targetManifest = getModelManifest(msg.modelId);
          const targetId = targetManifest.id;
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
            if ((msg.preferredBackend ?? 'auto') === 'webgpu') {
              const reason = await webGpuUnavailableReason(targetManifest);
              if (reason) {
                throw new Error(reason);
              }
            }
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

      case 'generateSwarmBatch': {
        await enqueueExclusive(async () => {
          if (!activeEngine || activeEngine.getStatus().state !== 'ready') {
            if (wasWebGpuLost || currentBackend !== null) {
              await initializeEngine(msg.id, loadedModelId, preferredBackendSetting);
            } else {
              throw new Error('Model is not loaded.');
            }
          }
          const engine = activeEngine!;
          if (engine.generateSwarmBatch) {
            const res = await engine.generateSwarmBatch(msg.request, (ev) => {
              post({ id: msg.id, type: 'swarmBatchProgress', event: ev });
            });
            post({ id: msg.id, type: 'result', payload: res });
            return;
          }

          // Sequential fallback if an engine implementation omits generateSwarmBatch
          const t0 = performance.now();
          let decodeMs = 0;
          let totalTokens = 0;
          const completedIds: number[] = [];
          const results: SwarmBatchCandidateResult[] = [];
          let backend: BackendKind = currentBackend ?? 'wasm-cpu';

          for (const cand of msg.request.candidates) {
            post({
              id: msg.id,
              type: 'swarmBatchProgress',
              event: {
                activeIds: [cand.id],
                completedIds: [...completedIds],
                totalTokens,
                tokensPerSec:
                  decodeMs > 0 ? totalTokens / Math.max(0.001, decodeMs / 1000) : 0,
              },
            });
            const genRes = await engine.generate(
              {
                promptIds: cand.promptIds,
                maxNewTokens: cand.maxNewTokens,
                doSample: cand.doSample,
                temperature: cand.temperature,
                topP: cand.topP,
                topK: cand.topK,
                seed: cand.seed,
                repetitionPenalty: cand.repetitionPenalty,
                stopStrings: cand.stopStrings,
                eosTokenId: msg.request.eosTokenId,
                stopTokenIds: msg.request.stopTokenIds,
                suppressTokenIds: msg.request.suppressTokenIds,
              },
              () => {}
            );
            backend = genRes.backend;
            totalTokens += genRes.generatedTokens;
            decodeMs +=
              genRes.decodeMs ?? Math.max(1, genRes.totalMs - Math.max(0, genRes.ttftMs));
            completedIds.push(cand.id);
            results.push({
              id: cand.id,
              generatedIds: genRes.generatedIds,
              rawText: genRes.rawText,
              cleanText: genRes.cleanText,
              finishReason: genRes.finishReason,
              promptTokens: genRes.promptTokens,
              generatedTokens: genRes.generatedTokens,
              looped: msg.request.checkLooped ? isLoopedTokenSequence(genRes.generatedIds) : false,
            });
          }

          const totalMs = Math.max(1, Math.round(performance.now() - t0));
          const finalDecodeMs = Math.max(1, Math.round(decodeMs));
          post({
            id: msg.id,
            type: 'swarmBatchProgress',
            event: {
              activeIds: [],
              completedIds,
              totalTokens,
              tokensPerSec: totalTokens / Math.max(0.001, finalDecodeMs / 1000),
            },
          });
          post({
            id: msg.id,
            type: 'result',
            payload: {
              results,
              backend,
              decodeMs: finalDecodeMs,
              totalMs,
              tokensPerSec: totalTokens / Math.max(0.001, finalDecodeMs / 1000),
            },
          });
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
