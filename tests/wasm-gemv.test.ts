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

test('WASM SIMD elementwise, rmsnorm, softmax, gdnRecurrence, and attnResMix match JS reference', async () => {
  const rt = await createWasmGemvRuntime(4 * 1024 * 1024);
  assert.equal(rt.simdEnabled, true);

  for (const dim of [13, 64]) {
    const xPtr = rt.allocBytes(dim * 4, 16);
    const wPtr = rt.allocBytes(dim * 4, 16);
    const outPtr = rt.allocBytes(dim * 4, 16);
    const bPtr = rt.allocBytes(dim * 4, 16);

    const x = new Float32Array(dim);
    const w = new Float32Array(dim);
    const b = new Float32Array(dim);
    for (let i = 0; i < dim; i++) {
      x[i] = Math.fround(((i * 7) % 15 - 7) * 0.65);
      w[i] = Math.fround(((i * 3) % 11 - 5) * 0.25);
      b[i] = Math.fround(((i * 5) % 9 - 4) * 0.35);
    }

    const view = rt.f32View();
    view.set(x, xPtr >>> 2);
    view.set(w, wPtr >>> 2);
    view.set(b, bPtr >>> 2);

    // 1. rmsnorm weighted & unweighted
    let ss = 0;
    for (let i = 0; i < dim; i++) ss += x[i] * x[i];
    const invRms = 1 / Math.sqrt(ss / dim + 1e-6);

    rt.rmsnorm(xPtr, wPtr, outPtr, dim, 1e-6, true);
    for (let i = 0; i < dim; i++) {
      const exp = x[i] * invRms * w[i];
      assert.ok(Math.abs(view[(outPtr >>> 2) + i] - exp) < 1e-4, `rmsnorm weighted dim=${dim} i=${i}`);
    }

    rt.rmsnorm(xPtr, wPtr, outPtr, dim, 1e-6, false);
    for (let i = 0; i < dim; i++) {
      const exp = x[i] * invRms;
      assert.ok(Math.abs(view[(outPtr >>> 2) + i] - exp) < 1e-4, `rmsnorm unweighted dim=${dim} i=${i}`);
    }

    // 2. vecAdd & vecAdd3
    view.set(x, outPtr >>> 2);
    rt.vecAdd(outPtr, wPtr, dim);
    for (let i = 0; i < dim; i++) {
      assert.ok(Math.abs(view[(outPtr >>> 2) + i] - (x[i] + w[i])) < 1e-5, `vecAdd dim=${dim} i=${i}`);
    }

    rt.vecAdd3(outPtr, xPtr, bPtr, dim);
    for (let i = 0; i < dim; i++) {
      assert.ok(Math.abs(view[(outPtr >>> 2) + i] - (x[i] + b[i])) < 1e-5, `vecAdd3 dim=${dim} i=${i}`);
    }

    // 3. swiglu (includes negative and positive inputs)
    rt.swiglu(xPtr, wPtr, outPtr, dim);
    for (let i = 0; i < dim; i++) {
      const exp = (x[i] / (1 + Math.exp(-x[i]))) * w[i];
      assert.ok(Math.abs(view[(outPtr >>> 2) + i] - exp) < 1e-4, `swiglu dim=${dim} i=${i}`);
    }

    // 4. mulSigmoid (hasBias=true and false)
    view.set(x, outPtr >>> 2);
    rt.mulSigmoid(outPtr, wPtr, bPtr, true, dim);
    for (let i = 0; i < dim; i++) {
      const exp = x[i] / (1 + Math.exp(-(w[i] + b[i])));
      assert.ok(Math.abs(view[(outPtr >>> 2) + i] - exp) < 1e-4, `mulSigmoid(bias) dim=${dim} i=${i}`);
    }

    view.set(x, outPtr >>> 2);
    rt.mulSigmoid(outPtr, wPtr, 0, false, dim);
    for (let i = 0; i < dim; i++) {
      const exp = x[i] / (1 + Math.exp(-w[i]));
      assert.ok(Math.abs(view[(outPtr >>> 2) + i] - exp) < 1e-4, `mulSigmoid(nobias) dim=${dim} i=${i}`);
    }

    // 5. softmax
    let maxS = -Infinity;
    for (let i = 0; i < dim; i++) if (x[i] > maxS) maxS = x[i];
    view.set(x, outPtr >>> 2);
    rt.softmax(outPtr, dim, maxS);
    let sumExp = 0;
    const refSm = new Float32Array(dim);
    for (let i = 0; i < dim; i++) {
      refSm[i] = Math.exp(x[i] - maxS);
      sumExp += refSm[i];
    }
    for (let i = 0; i < dim; i++) {
      assert.ok(Math.abs(view[(outPtr >>> 2) + i] - refSm[i] / sumExp) < 1e-5, `softmax dim=${dim} i=${i}`);
    }
  }

  // 6. gdnRecurrence parity (isDocStart=true then false)
  for (const [heads, headDim] of [
    [2, 8],
    [4, 16],
  ]) {
    const inner = heads * headDim;
    const stateLen = heads * headDim * headDim;
    const qPtr = rt.allocBytes(inner * 4, 16);
    const kPtr = rt.allocBytes(inner * 4, 16);
    const vPtr = rt.allocBytes(inner * 4, 16);
    const gPtr = rt.allocBytes(inner * 4, 16);
    const bPtr = rt.allocBytes(inner * 4, 16);
    const wPtr = rt.allocBytes(inner * 4, 16);
    const sPtr = rt.allocBytes(stateLen * 4, 16);
    const ePtr = rt.allocBytes(headDim * 4, 16);
    const outPtr = rt.allocBytes(inner * 4, 16);

    const q = new Float32Array(inner);
    const k = new Float32Array(inner);
    const v = new Float32Array(inner);
    const g = new Float32Array(inner);
    const b = new Float32Array(inner);
    const w = new Float32Array(inner);
    const refState = new Float32Array(stateLen);

    for (let step = 0; step < 2; step++) {
      const isDocStart = step === 0;
      for (let i = 0; i < inner; i++) {
        q[i] = Math.fround(((i + step * 3) % 9 - 4) * 0.2);
        k[i] = Math.fround(((i * 5 + step) % 7 - 3) * 0.25);
        v[i] = Math.fround(((i * 3 - step * 2) % 11 - 5) * 0.15);
        g[i] = Math.fround(-0.1 - ((i + step) % 6) * 0.3);
        b[i] = Math.fround(((i * 2 + step) % 5 - 2) * 0.4);
        w[i] = Math.fround(((i * 7 + step) % 5 - 2) * 0.3);
      }

      const view = rt.f32View();
      view.set(q, qPtr >>> 2);
      view.set(k, kPtr >>> 2);
      view.set(v, vPtr >>> 2);
      view.set(g, gPtr >>> 2);
      view.set(b, bPtr >>> 2);
      view.set(w, wPtr >>> 2);

      rt.gdnRecurrence(qPtr, kPtr, vPtr, gPtr, bPtr, wPtr, sPtr, ePtr, outPtr, heads, headDim, isDocStart);

      // Reference computation
      const refOut = new Float32Array(inner);
      const erase = new Float32Array(headDim);
      const invSqrtD = 1 / Math.sqrt(headDim);
      for (let h = 0; h < heads; h++) {
        const hOff = h * headDim;
        const sBase = h * headDim * headDim;
        let qss = 0;
        let kss = 0;
        for (let d = 0; d < headDim; d++) {
          qss += q[hOff + d] * q[hOff + d];
          kss += k[hOff + d] * k[hOff + d];
        }
        const qScale = (1 / Math.sqrt(qss + 1e-6)) * invSqrtD;
        const kScale = 1 / Math.sqrt(kss + 1e-6);
        erase.fill(0);
        if (isDocStart) {
          refState.fill(0, sBase, sBase + headDim * headDim);
        } else {
          for (let kk = 0; kk < headDim; kk++) {
            const kv = k[hOff + kk] * kScale;
            const bv = 1 / (1 + Math.exp(-b[hOff + kk]));
            const bk = bv * kv;
            const dec = Math.exp(g[hOff + kk]);
            for (let vv = 0; vv < headDim; vv++) {
              const sDec = refState[sBase + kk * headDim + vv] * dec;
              refState[sBase + kk * headDim + vv] = sDec;
              erase[vv] += bk * sDec;
            }
          }
        }
        for (let vv = 0; vv < headDim; vv++) {
          const wv = 1 / (1 + Math.exp(-w[hOff + vv]));
          erase[vv] = wv * v[hOff + vv] - erase[vv];
        }
        for (let kk = 0; kk < headDim; kk++) {
          const kv = k[hOff + kk] * kScale;
          const qv = q[hOff + kk] * qScale;
          for (let vv = 0; vv < headDim; vv++) {
            refState[sBase + kk * headDim + vv] += kv * erase[vv];
            refOut[hOff + vv] += qv * refState[sBase + kk * headDim + vv];
          }
        }
      }

      for (let i = 0; i < inner; i++) {
        assert.ok(
          Math.abs(view[(outPtr >>> 2) + i] - refOut[i]) < 1e-5,
          `gdnRecurrence (${heads}x${headDim}, step=${step}) out[${i}]`
        );
      }
      for (let i = 0; i < stateLen; i++) {
        assert.ok(
          Math.abs(view[(sPtr >>> 2) + i] - refState[i]) < 1e-5,
          `gdnRecurrence (${heads}x${headDim}, step=${step}) state[${i}]`
        );
      }
    }
  }

  // 7. attnResMix parity (hasPartial=false and hasPartial=true, aligned & unaligned H)
  for (const H of [13, 32]) {
    const nSrc = 3;
    const srcValPtr = rt.allocBytes(nSrc * H * 4, 16);
    const srcNormPtr = rt.allocBytes(nSrc * H * 4, 16);
    const qPtr = rt.allocBytes(H * 4, 16);
    const partialPtr = rt.allocBytes(H * 4, 16);
    const partialNormPtr = rt.allocBytes(H * 4, 16);
    const outPtr = rt.allocBytes(H * 4, 16);
    const scoresPtr = rt.allocBytes((nSrc + 1) * 4, 16);

    const srcVal = new Float32Array(nSrc * H);
    const srcNorm = new Float32Array(nSrc * H);
    const q = new Float32Array(H);
    const partial = new Float32Array(H);
    for (let s = 0; s < nSrc; s++) {
      let ss = 0;
      for (let d = 0; d < H; d++) {
        const v = Math.fround(((s * 7 + d * 3) % 13 - 6) * 0.25);
        srcVal[s * H + d] = v;
        ss += v * v;
      }
      const inv = 1 / Math.sqrt(ss / H + 1e-6);
      for (let d = 0; d < H; d++) srcNorm[s * H + d] = srcVal[s * H + d] * inv;
    }
    for (let d = 0; d < H; d++) {
      q[d] = Math.fround(((d * 5) % 9 - 4) * 0.125);
      partial[d] = Math.fround(((d * 11) % 7 - 3) * 0.5);
    }

    const view = rt.f32View();
    view.set(srcVal, srcValPtr >>> 2);
    view.set(srcNorm, srcNormPtr >>> 2);
    view.set(q, qPtr >>> 2);
    view.set(partial, partialPtr >>> 2);

    for (const hasPartial of [false, true]) {
      rt.attnResMix(
        srcValPtr,
        srcNormPtr,
        qPtr,
        partialPtr,
        partialNormPtr,
        outPtr,
        scoresPtr,
        nSrc,
        H,
        H * 4,
        hasPartial,
        1e-6
      );

      const logits: number[] = [];
      for (let s = 0; s < nSrc; s++) {
        let dot = 0;
        for (let d = 0; d < H; d++) dot += srcNorm[s * H + d] * q[d];
        logits.push(dot);
      }
      const pNorm = new Float32Array(H);
      if (hasPartial) {
        let ss = 0;
        for (let d = 0; d < H; d++) ss += partial[d] * partial[d];
        const inv = 1 / Math.sqrt(ss / H + 1e-6);
        let dot = 0;
        for (let d = 0; d < H; d++) {
          pNorm[d] = partial[d] * inv;
          dot += pNorm[d] * q[d];
        }
        logits.push(dot);
      }
      const maxL = Math.max(...logits);
      const exps = logits.map((l) => Math.exp(l - maxL));
      const invSum = 1 / exps.reduce((a, c) => a + c, 0);

      for (let d = 0; d < H; d++) {
        let expOut = 0;
        for (let s = 0; s < nSrc; s++) expOut += exps[s] * invSum * srcVal[s * H + d];
        if (hasPartial) expOut += exps[nSrc] * invSum * partial[d];
        assert.ok(
          Math.abs(view[(outPtr >>> 2) + d] - expOut) < 1e-4,
          `attnResMix H=${H} partial=${hasPartial} d=${d}`
        );
      }
      if (hasPartial) {
        for (let d = 0; d < H; d++) {
          assert.ok(
            Math.abs(view[(partialNormPtr >>> 2) + d] - pNorm[d]) < 1e-4,
            `attnResMix partialNorm H=${H} d=${d}`
          );
        }
      }
    }
  }
});

