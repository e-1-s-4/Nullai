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

  // NaN at index 0 or anywhere else must not poison argmax_f32
  const nanZeroPtr = rt.allocBytes(4 * 4, 16);
  rt.f32View().set(new Float32Array([Number.NaN, -5, -2, Number.NaN]), nanZeroPtr >>> 2);
  assert.equal(rt.argmax(nanZeroPtr, 4), 2);

  const nanMidPtr = rt.allocBytes(3 * 4, 16);
  rt.f32View().set(new Float32Array([Number.NaN, 1.5, Number.NaN]), nanMidPtr >>> 2);
  assert.equal(rt.argmax(nanMidPtr, 3), 1);

  // Test attnQk and attnVAcc for both headDim=64 (fast path) and headDim=13 (general path)
  for (const hd of [64, 13]) {
    const winLen = 9;
    const kd = hd * 2; // simulate GQA stride = 2 heads
    const kvHeadOffsetFloats = hd;
    const scale = Math.fround(1 / Math.sqrt(hd));

    const qArr = new Float32Array(hd);
    const kMat = new Float32Array(winLen * kd);
    const vMat = new Float32Array(winLen * kd);
    for (let j = 0; j < hd; j++) qArr[j] = Math.fround(((j * 3) % 7 - 3) * 0.25);
    for (let s = 0; s < winLen; s++) {
      for (let j = 0; j < hd; j++) {
        kMat[s * kd + kvHeadOffsetFloats + j] = Math.fround(((s * 5 + j) % 9 - 4) * 0.125);
        vMat[s * kd + kvHeadOffsetFloats + j] = Math.fround(((s * 7 - j) % 11 - 5) * 0.125);
      }
    }

    const qPtr = rt.allocBytes(hd * 4, 16);
    const kPtr = rt.allocBytes(kMat.byteLength, 16);
    const vPtr = rt.allocBytes(vMat.byteLength, 16);
    const sPtr = rt.allocBytes(winLen * 4, 16);
    const outPtr = rt.allocBytes(hd * 4, 16);

    const view = rt.f32View();
    view.set(qArr, qPtr >>> 2);
    view.set(kMat, kPtr >>> 2);
    view.set(vMat, vPtr >>> 2);

    const maxScore = rt.attnQk(
      qPtr,
      kPtr + kvHeadOffsetFloats * 4,
      kd * 4,
      sPtr,
      winLen,
      hd,
      scale
    );

    const scoresView = view.subarray(sPtr >>> 2, (sPtr >>> 2) + winLen);
    let expectedMax = -Infinity;
    for (let s = 0; s < winLen; s++) {
      let dot = 0;
      for (let j = 0; j < hd; j++) {
        dot += qArr[j] * kMat[s * kd + kvHeadOffsetFloats + j];
      }
      const sc = dot * scale;
      if (sc > expectedMax) expectedMax = sc;
      assert.ok(Math.abs(scoresView[s] - sc) < 1e-4, `attnQk hd=${hd} s=${s}`);
    }
    assert.ok(Math.abs(maxScore - expectedMax) < 1e-4, `attnQk maxScore hd=${hd}`);

    // Put normalized weights into sPtr and test attnVAcc
    const weights = new Float32Array(winLen);
    let sumExp = 0;
    for (let s = 0; s < winLen; s++) {
      const e = Math.exp(scoresView[s] - maxScore);
      weights[s] = e;
      sumExp += e;
    }
    for (let s = 0; s < winLen; s++) {
      weights[s] /= sumExp;
      scoresView[s] = weights[s];
    }

    rt.attnVAcc(sPtr, vPtr + kvHeadOffsetFloats * 4, kd * 4, outPtr, winLen, hd);
    const outView = view.subarray(outPtr >>> 2, (outPtr >>> 2) + hd);
    for (let j = 0; j < hd; j++) {
      let expected = 0;
      for (let s = 0; s < winLen; s++) {
        expected += weights[s] * vMat[s * kd + kvHeadOffsetFloats + j];
      }
      assert.ok(
        Math.abs(outView[j] - expected) < 1e-4,
        `attnVAcc hd=${hd} j=${j}: expected ${expected}, got ${outView[j]}`
      );
    }
  }

  // Verify getHeapTop / setHeapTop allows zero-leak scratch arena resets
  const baseTop = rt.getHeapTop();
  const s1 = rt.allocBytes(256, 16);
  assert.ok(rt.getHeapTop() > baseTop);
  rt.setHeapTop(baseTop);
  assert.equal(rt.getHeapTop(), baseTop);
  const s2 = rt.allocBytes(256, 16);
  assert.equal(s2, s1);
});
