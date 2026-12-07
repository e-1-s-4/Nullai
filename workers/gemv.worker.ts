/// <reference lib="webworker" />

export {};
declare const self: DedicatedWorkerGlobalScope;

const CTRL_GEN = 0;
const CTRL_REMAINING = 1;
const CTRL_OP = 2;
const SLICE_BASE = 8;
const SLICE_STRIDE = 8;

interface GemvWorkerInitMessage {
  type: 'init';
  module: WebAssembly.Module;
  memory: WebAssembly.Memory;
  ctrlSab: SharedArrayBuffer;
  workerId: number;
}

interface WasmGemvExports {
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

self.onmessage = async (event: MessageEvent<GemvWorkerInitMessage>) => {
  const msg = event.data;
  if (!msg || msg.type !== 'init') return;

  try {
    const instance = await WebAssembly.instantiate(msg.module, {
      env: { memory: msg.memory },
    });
    const exports = instance.exports as unknown as WasmGemvExports;
    const ctrl = new Int32Array(msg.ctrlSab);
    const myOff = SLICE_BASE + msg.workerId * SLICE_STRIDE;

    self.postMessage({ type: 'ready', workerId: msg.workerId });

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
    self.postMessage({
      type: 'error',
      workerId: msg.workerId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
