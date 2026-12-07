/**
 * Multithreaded WASM GEMV/GEMM worker pool using SharedArrayBuffer + Atomics.
 * Supports both nested browser Web Workers (in cross-origin isolated Web Workers)
 * and Node.js worker_threads (for unit tests and CLI benchmarks), with zero-copy
 * weight sharing via shared WebAssembly.Memory.
 */

export const GEMV_CTRL_GEN = 0;
export const GEMV_CTRL_REMAINING = 1;
export const GEMV_CTRL_OP = 2;
export const GEMV_SLICE_BASE = 8;
export const GEMV_SLICE_STRIDE = 8;
export const GEMV_CTRL_BYTES = 4096;

export interface GemvCoordinatorExports {
  gemv_f32: (wPtr: number, xPtr: number, yPtr: number, rows: number, cols: number) => void;
  gemm_strided_f32: (
    wPtr: number,
    xMatPtr: number,
    yMatPtr: number,
    rows: number,
    cols: number,
    nTokens: number,
    yStrideBytes: number
  ) => void;
}

export interface GemvThreadPool {
  readonly totalThreads: number;
  readonly workerCount: number;
  runParallelGemv(
    wPtr: number,
    xPtr: number,
    yPtr: number,
    rows: number,
    cols: number
  ): void;
  runParallelGemm(
    wPtr: number,
    xMatPtr: number,
    yMatPtr: number,
    rows: number,
    cols: number,
    nTokens: number,
    yStrideBytes: number
  ): void;
  destroy(): Promise<void>;
}

const NODE_WORKER_SCRIPT = `
const { parentPort, workerData } = require('node:worker_threads');
const CTRL_GEN = 0;
const CTRL_REMAINING = 1;
const CTRL_OP = 2;
const SLICE_BASE = 8;
const SLICE_STRIDE = 8;

(async () => {
  try {
    const { module, memory, ctrlSab, workerId } = workerData;
    const instance = await WebAssembly.instantiate(module, { env: { memory } });
    const exports = instance.exports;
    const ctrl = new Int32Array(ctrlSab);
    const myOff = SLICE_BASE + workerId * SLICE_STRIDE;

    parentPort.postMessage({ type: 'ready', workerId });

    let seenGen = 0;
    while (true) {
      const curGen = Atomics.load(ctrl, CTRL_GEN);
      if (curGen < 0) break;
      if (curGen === seenGen) {
        Atomics.wait(ctrl, CTRL_GEN, seenGen);
        continue;
      }
      seenGen = curGen;

      const op = Atomics.load(ctrl, CTRL_OP);
      const wPtr = Atomics.load(ctrl, myOff);
      const xPtr = Atomics.load(ctrl, myOff + 1);
      const yPtr = Atomics.load(ctrl, myOff + 2);
      const rows = Atomics.load(ctrl, myOff + 3);
      const cols = Atomics.load(ctrl, myOff + 4);

      if (rows > 0) {
        if (op === 1) {
          exports.gemv_f32(wPtr, xPtr, yPtr, rows, cols);
        } else if (op === 2) {
          const nTokens = Atomics.load(ctrl, myOff + 5);
          const yStrideBytes = Atomics.load(ctrl, myOff + 6);
          exports.gemm_strided_f32(wPtr, xPtr, yPtr, rows, cols, nTokens, yStrideBytes);
        }
      }

      if (Atomics.sub(ctrl, CTRL_REMAINING, 1) === 1) {
        Atomics.notify(ctrl, CTRL_REMAINING, 1);
      }
    }
  } catch (err) {
    parentPort.postMessage({
      type: 'error',
      workerId: workerData && workerData.workerId,
      message: err && err.message ? err.message : String(err),
    });
  }
})();
`;

export function canAtomicsWaitOnCurrentThread(): boolean {
  if (typeof SharedArrayBuffer === 'undefined' || typeof Atomics === 'undefined') {
    return false;
  }
  try {
    const sab = new SharedArrayBuffer(4);
    const view = new Int32Array(sab);
    Atomics.wait(view, 0, 1, 0);
    return true;
  } catch {
    return false;
  }
}

export async function detectHardwareThreadCount(): Promise<number> {
  if (typeof process !== 'undefined' && process.versions?.node) {
    try {
      const osSpec = 'node:' + 'os';
      const os = (await import(/* webpackIgnore: true */ osSpec)) as { cpus?: () => unknown[] };
      const count = os.cpus?.().length ?? 0;
      if (count > 0) return Math.min(8, count);
    } catch {
      // fall through
    }
  }
  if (typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number') {
    if (navigator.hardwareConcurrency > 0) {
      return Math.min(8, Math.floor(navigator.hardwareConcurrency));
    }
  }
  return 1;
}

export function alignRowSplit(totalRows: number, parts: number, align = 16): Array<[number, number]> {
  const ranges: Array<[number, number]> = [];
  let cursor = 0;
  for (let p = 0; p < parts; p++) {
    if (p === parts - 1) {
      ranges.push([cursor, totalRows - cursor]);
      break;
    }
    const remainingParts = parts - p;
    const remainingRows = totalRows - cursor;
    let chunk = Math.ceil(remainingRows / remainingParts);
    chunk = ((chunk + align - 1) & ~(align - 1));
    if (chunk > remainingRows) chunk = remainingRows;
    ranges.push([cursor, chunk]);
    cursor += chunk;
  }
  return ranges;
}

export async function createGemvThreadPool(
  module: WebAssembly.Module,
  memory: WebAssembly.Memory,
  coordinatorExports: GemvCoordinatorExports,
  requestedTotalThreads?: number
): Promise<GemvThreadPool | null> {
  if (typeof SharedArrayBuffer === 'undefined' || !(memory.buffer instanceof SharedArrayBuffer)) {
    return null;
  }
  if (!canAtomicsWaitOnCurrentThread()) {
    return null;
  }

  const detected = await detectHardwareThreadCount();
  const totalThreads = Math.max(
    1,
    Math.min(8, requestedTotalThreads ? Math.floor(requestedTotalThreads) : detected)
  );
  const workerCount = totalThreads - 1;
  if (workerCount <= 0) {
    return null;
  }

  const ctrlSab = new SharedArrayBuffer(GEMV_CTRL_BYTES);
  const ctrl = new Int32Array(ctrlSab);
  let curGen = 0;
  let destroyed = false;

  const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
  const terminateHandlers: Array<() => Promise<void> | void> = [];

  if (isNode) {
    const wtSpec = 'node:' + 'worker_threads';
    const wt = (await import(/* webpackIgnore: true */ wtSpec)) as typeof import('node:worker_threads');
    const readyPromises: Array<Promise<void>> = [];

    for (let w = 0; w < workerCount; w++) {
      const worker = new wt.Worker(NODE_WORKER_SCRIPT, {
        eval: true,
        workerData: { module, memory, ctrlSab, workerId: w },
      });
      worker.unref?.();
      terminateHandlers.push(async () => {
        await worker.terminate();
      });
      readyPromises.push(
        new Promise<void>((resolve, reject) => {
          const onMsg = (msg: { type?: string; message?: string }) => {
            if (msg?.type === 'ready') {
              worker.off('message', onMsg);
              worker.off('error', onErr);
              resolve();
            } else if (msg?.type === 'error') {
              worker.off('message', onMsg);
              worker.off('error', onErr);
              reject(new Error(msg.message || 'Node GEMV worker failed to initialize'));
            }
          };
          const onErr = (err: Error) => {
            worker.off('message', onMsg);
            reject(err);
          };
          worker.on('message', onMsg);
          worker.once('error', onErr);
        })
      );
    }

    try {
      await Promise.all(readyPromises);
    } catch {
      await Promise.allSettled(terminateHandlers.map((fn) => fn()));
      return null;
    }
  } else if (typeof Worker !== 'undefined') {
    const isCrossOriginIsolated =
      typeof globalThis !== 'undefined' &&
      (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === true;
    if (!isCrossOriginIsolated) {
      return null;
    }

    const readyPromises: Array<Promise<void>> = [];
    for (let w = 0; w < workerCount; w++) {
      const worker = new Worker(new URL('../../workers/gemv.worker.ts', import.meta.url), {
        type: 'module',
      });
      terminateHandlers.push(() => {
        worker.terminate();
      });
      readyPromises.push(
        new Promise<void>((resolve, reject) => {
          worker.onmessage = (ev: MessageEvent<{ type?: string; message?: string }>) => {
            const data = ev.data;
            if (data?.type === 'ready') {
              worker.onerror = null;
              resolve();
            } else if (data?.type === 'error') {
              worker.onerror = null;
              reject(new Error(data.message || 'Web GEMV worker failed to initialize'));
            }
          };
          worker.onerror = (ev) => {
            reject(new Error(ev.message || 'Web GEMV worker error'));
          };
          worker.postMessage({
            type: 'init',
            module,
            memory,
            ctrlSab,
            workerId: w,
          });
        })
      );
    }

    try {
      await Promise.all(readyPromises);
    } catch {
      await Promise.allSettled(terminateHandlers.map((fn) => fn()));
      return null;
    }
  } else {
    return null;
  }

  const dispatchSlices = (
    op: 1 | 2,
    wPtr: number,
    xPtr: number,
    yPtr: number,
    rows: number,
    cols: number,
    nTokens: number,
    yStrideBytes: number
  ) => {
    if (destroyed) {
      if (op === 1) {
        coordinatorExports.gemv_f32(wPtr, xPtr, yPtr, rows, cols);
      } else {
        coordinatorExports.gemm_strided_f32(wPtr, xPtr, yPtr, rows, cols, nTokens, yStrideBytes);
      }
      return;
    }

    const activeThreads = Math.min(totalThreads, Math.max(1, Math.floor(rows / 16)));
    if (activeThreads <= 1) {
      if (op === 1) {
        coordinatorExports.gemv_f32(wPtr, xPtr, yPtr, rows, cols);
      } else {
        coordinatorExports.gemm_strided_f32(wPtr, xPtr, yPtr, rows, cols, nTokens, yStrideBytes);
      }
      return;
    }

    const slices = alignRowSplit(rows, activeThreads, 16);
    const activeWorkers = activeThreads - 1;
    const colsBytes = cols * 4;

    // Coordinator runs slice 0; workers 0..(workerCount - 1) get slices 1..workerCount
    for (let w = 0; w < workerCount; w++) {
      const off = GEMV_SLICE_BASE + w * GEMV_SLICE_STRIDE;
      if (w < activeWorkers) {
        const [startRow, sliceRows] = slices[w + 1];
        Atomics.store(ctrl, off, wPtr + startRow * colsBytes);
        Atomics.store(ctrl, off + 1, xPtr);
        Atomics.store(ctrl, off + 2, yPtr + startRow * 4);
        Atomics.store(ctrl, off + 3, sliceRows);
        Atomics.store(ctrl, off + 4, cols);
        if (op === 2) {
          Atomics.store(ctrl, off + 5, nTokens);
          Atomics.store(ctrl, off + 6, yStrideBytes);
        }
      } else {
        Atomics.store(ctrl, off + 3, 0);
      }
    }

    Atomics.store(ctrl, GEMV_CTRL_OP, op);
    Atomics.store(ctrl, GEMV_CTRL_REMAINING, workerCount);
    curGen = curGen >= 0x3fffffff ? 1 : curGen + 1;
    Atomics.store(ctrl, GEMV_CTRL_GEN, curGen);
    Atomics.notify(ctrl, GEMV_CTRL_GEN);

    // Overlap slice 0 on coordinator thread while workers execute
    const [coordStart, coordRows] = slices[0];
    if (coordRows > 0) {
      if (op === 1) {
        coordinatorExports.gemv_f32(
          wPtr + coordStart * colsBytes,
          xPtr,
          yPtr + coordStart * 4,
          coordRows,
          cols
        );
      } else {
        coordinatorExports.gemm_strided_f32(
          wPtr + coordStart * colsBytes,
          xPtr,
          yPtr + coordStart * 4,
          coordRows,
          cols,
          nTokens,
          yStrideBytes
        );
      }
    }

    let rem = Atomics.load(ctrl, GEMV_CTRL_REMAINING);
    for (let s = 0; s < 1024 && rem > 0; s++) {
      rem = Atomics.load(ctrl, GEMV_CTRL_REMAINING);
    }
    while (rem > 0) {
      Atomics.wait(ctrl, GEMV_CTRL_REMAINING, rem);
      rem = Atomics.load(ctrl, GEMV_CTRL_REMAINING);
    }
  };

  const destroyFn = async () => {
    if (destroyed) return;
    destroyed = true;
    if (isNode && typeof process !== 'undefined' && process.off) {
      process.off('beforeExit', onBeforeExit);
    }
    Atomics.store(ctrl, GEMV_CTRL_GEN, -1);
    Atomics.notify(ctrl, GEMV_CTRL_GEN);
    await Promise.allSettled(terminateHandlers.map((fn) => fn()));
  };

  const onBeforeExit = () => {
    void destroyFn();
  };
  if (isNode && typeof process !== 'undefined' && process.once) {
    process.once('beforeExit', onBeforeExit);
  }

  return {
    totalThreads,
    workerCount,
    runParallelGemv(wPtr, xPtr, yPtr, rows, cols) {
      dispatchSlices(1, wPtr, xPtr, yPtr, rows, cols, 1, rows * 4);
    },
    runParallelGemm(wPtr, xMatPtr, yMatPtr, rows, cols, nTokens, yStrideBytes) {
      dispatchSlices(2, wPtr, xMatPtr, yMatPtr, rows, cols, nTokens, yStrideBytes);
    },
    destroy: destroyFn,
  };
}
