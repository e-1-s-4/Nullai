import test from 'node:test';
import assert from 'node:assert/strict';
import { createWasmGemvRuntime } from '../lib/inference/wasm-gemv';

test('WASM SIMD gemv_f32, gemm_f32, and argmax_f32 match exact JS F32 reference', async () => {
  const rt = await createWasmGemvRuntime(4 * 1024 * 1024);
  assert.equal(rt.simdEnabled, true);

  // Test unaligned (5x7) and SIMD-aligned (16x64) sizes
  for (const [rows, cols] of [
    [5, 7],
    [16, 64],
  ]) {
    const wPtr = rt.allocBytes(rows * cols * 4, 16);
    const xPtr = rt.allocBytes(cols * 4, 16);
    const yPtr = rt.allocBytes(rows * 4, 16);

    const wData = new Float32Array(rows * cols);
    for (let i = 0; i < wData.length; i++) {
      wData[i] = Math.fround(((i * 7) % 13 - 6) * 0.25);
    }
    const xData = new Float32Array(cols);
    for (let i = 0; i < cols; i++) {
      xData[i] = Math.fround((i - 3) * 0.5);
    }

    const f32 = rt.f32View();
    f32.set(wData, wPtr >>> 2);
    f32.set(xData, xPtr >>> 2);

    rt.gemv(wPtr, xPtr, yPtr, rows, cols);

    const actual = f32.subarray(yPtr >>> 2, (yPtr >>> 2) + rows);
    for (let r = 0; r < rows; r++) {
      let expected = 0;
      for (let c = 0; c < cols; c++) {
        expected = Math.fround(expected + Math.fround(wData[r * cols + c] * xData[c]));
      }
      assert.ok(
        Math.abs(actual[r] - expected) < 1e-4,
        `GEMV (${rows}x${cols}) Row ${r}: expected ${expected}, got ${actual[r]}`
      );
    }

    // Test batched GEMM across token counts crossing 4-token and 64-token tile boundaries
    for (const nTokens of [1, 3, 4, 7, 69]) {
      const xmPtr = rt.allocBytes(nTokens * cols * 4, 16);
      const ymPtr = rt.allocBytes(nTokens * rows * 4, 16);
      const xm = new Float32Array(nTokens * cols);
      for (let i = 0; i < xm.length; i++) {
        xm[i] = Math.fround(((i * 5) % 11 - 5) * 0.125);
      }
      const view = rt.f32View();
      view.set(xm, xmPtr >>> 2);
      rt.gemm(wPtr, xmPtr, ymPtr, rows, cols, nTokens);
      const ym = view.subarray(ymPtr >>> 2, (ymPtr >>> 2) + nTokens * rows);
      for (let t = 0; t < nTokens; t++) {
        for (let r = 0; r < rows; r++) {
          let expected = 0;
          for (let c = 0; c < cols; c++) {
            expected = Math.fround(expected + Math.fround(wData[r * cols + c] * xm[t * cols + c]));
          }
          const got = ym[t * rows + r];
          assert.ok(
            Math.abs(got - expected) < 1e-4,
            `GEMM (${rows}x${cols}, T=${nTokens}) [${t},${r}]: expected ${expected}, got ${got}`
          );
        }
      }
    }
  }

  // Test argmax_f32 including negative values
  const vecPtr = rt.allocBytes(8 * 4, 16);
  const vec = new Float32Array([-5.5, -1.2, -9.0, 3.25, 3.24, 0.0, -0.1, 2.0]);
  rt.f32View().set(vec, vecPtr >>> 2);
  assert.equal(rt.argmax(vecPtr, vec.length), 3);

  const negVecPtr = rt.allocBytes(4 * 4, 16);
  rt.f32View().set(new Float32Array([-10, -2, -5, -8]), negVecPtr >>> 2);
  assert.equal(rt.argmax(negVecPtr, 4), 1);
});
