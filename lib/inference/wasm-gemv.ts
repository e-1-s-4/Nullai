/**
 * Self-contained WebAssembly F32 compute kernel for the CPU/WASM fallback engine.
 * Emits a verified WebAssembly SIMD (f32x4) binary when supported by the runtime
 * (Node 20+, Chrome 91+, Edge 91+, Firefox 89+, Safari 16.4+) with automatic scalar
 * WebAssembly 1.0 fallback.
 *
 * Exports:
 *   - memory (shared=false, initial=1 page, max=16384 pages = 1 GiB)
 *   - gemv_f32(wPtr: i32, xPtr: i32, yPtr: i32, rows: i32, cols: i32)
 *   - gemm_f32(wPtr: i32, xMatPtr: i32, yMatPtr: i32, rows: i32, cols: i32, nTokens: i32)
 *   - argmax_f32(xPtr: i32, len: i32) -> i32
 *   - attn_qk_f32(qPtr: i32, kBasePtr: i32, kStrideBytes: i32, scoresPtr: i32, winLen: i32, headDim: i32, scale: f32) -> f32
 *   - attn_v_acc_f32(weightsPtr: i32, vBasePtr: i32, vStrideBytes: i32, outPtr: i32, winLen: i32, headDim: i32)
 */

function uleb(n: number): number[] {
  const out: number[] = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function strBytes(s: string): number[] {
  const bytes = Array.from(new TextEncoder().encode(s));
  return [...uleb(bytes.length), ...bytes];
}

function section(id: number, body: number[]): number[] {
  return [id, ...uleb(body.length), ...body];
}

function sleb(n: number): number[] {
  const out: number[] = [];
  let more = true;
  let v = n | 0;
  while (more) {
    let byte = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (byte & 0x40) === 0) || (v === -1 && (byte & 0x40) !== 0)) {
      more = false;
    } else {
      byte |= 0x80;
    }
    out.push(byte);
  }
  return out;
}

const OP_V128_ZERO: number[] = [0xfd, 0x0c, ...Array(16).fill(0)];
const OP_V128_LOAD: number[] = [0xfd, 0x00, 0x02, 0x00];
const v128LoadOff = (off: number): number[] => [0xfd, 0x00, 0x02, ...uleb(off)];
const v128StoreOff = (off: number): number[] => [0xfd, 0x0b, 0x02, ...uleb(off)];
const OP_F32X4_SPLAT: number[] = [0xfd, 0x13];
const OP_F32X4_ADD: number[] = [0xfd, ...uleb(228)];
const OP_F32X4_MUL: number[] = [0xfd, ...uleb(230)];
const f32x4Extract = (lane: number): number[] => [0xfd, 0x1f, lane];

function hsumV128ToF32(localIdx: number): number[] {
  return [
    0x20, localIdx, ...f32x4Extract(0),
    0x20, localIdx, ...f32x4Extract(1), 0x92, // f32.add
    0x20, localIdx, ...f32x4Extract(2), 0x92,
    0x20, localIdx, ...f32x4Extract(3), 0x92,
  ];
}

function encodeArgmaxBody(): number[] {
  // argmax_f32(xPtr=0, len=1) -> i32
  // Locals: i=2 (i32), bestIdx=3 (i32), bestVal=4 (f32), curVal=5 (f32)
  return [
    2,
    2, 0x7f,
    2, 0x7d,
    0x41, 0, 0x21, 3,
    0x43, 0x00, 0x00, 0x80, 0xff, 0x21, 4,
    0x41, 0, 0x21, 2,
    0x02, 0x40,
      0x03, 0x40,
        0x20, 2, 0x20, 1, 0x4e, 0x0d, 1,
        0x20, 0, 0x20, 2, 0x41, 2, 0x74, 0x6a, 0x2a, 0x02, 0x00, 0x21, 5,
        0x20, 5, 0x20, 4, 0x5e,
        0x04, 0x40,
          0x20, 5, 0x21, 4,
          0x20, 2, 0x21, 3,
        0x0b,
        0x20, 2, 0x41, 1, 0x6a, 0x21, 2,
        0x0c, 0,
      0x0b,
    0x0b,
    0x20, 3,
    0x0b,
  ];
}

function encodeSimdGemvBody(): number[] {
  // gemv_f32(wPtr=0, xPtr=1, yPtr=2, rows=3, cols=4)
  // i32 locals: 5=r, 6=cBytes, 7=w0, 8=w1, 9=w2, 10=w3, 11=colsBytes, 12=limit4, 13=rows4
  // f32 locals: 14=s0, 15=s1, 16=s2, 17=s3, 18=xf
  // v128 locals: 19=a0, 20=a1, 21=a2, 22=a3, 23=xv
  return [
    3,
    9, 0x7f, // locals 5..13 -> i32
    5, 0x7d, // locals 14..18 -> f32
    5, 0x7b, // locals 19..23 -> v128

    // colsBytes = cols << 2
    0x20, 4, 0x41, 2, 0x74, 0x21, 11,
    // limit4 = (cols & ~3) << 2
    0x20, 4, 0x41, 0x7c, 0x71, 0x41, 2, 0x74, 0x21, 12,
    // rows4 = rows & ~3
    0x20, 3, 0x41, 0x7c, 0x71, 0x21, 13,
    // r = 0
    0x41, 0, 0x21, 5,
    // w0 = wPtr
    0x20, 0, 0x21, 7,

    // 4-row unrolled loop: while r < rows4
    0x02, 0x40,
      0x03, 0x40,
        0x20, 5, 0x20, 13, 0x4e, 0x0d, 1, // if r >= rows4 break

        // w1 = w0 + colsBytes; w2 = w1 + colsBytes; w3 = w2 + colsBytes
        0x20, 7, 0x20, 11, 0x6a, 0x22, 8,
        0x20, 11, 0x6a, 0x22, 9,
        0x20, 11, 0x6a, 0x21, 10,

        ...OP_V128_ZERO, 0x21, 19,
        ...OP_V128_ZERO, 0x21, 20,
        ...OP_V128_ZERO, 0x21, 21,
        ...OP_V128_ZERO, 0x21, 22,
        0x41, 0, 0x21, 6, // cBytes = 0

        0x02, 0x40,
          0x03, 0x40,
            0x20, 6, 0x20, 12, 0x4e, 0x0d, 1, // if cBytes >= limit4 break
            // xv = v128.load(xPtr + cBytes)
            0x20, 1, 0x20, 6, 0x6a, ...OP_V128_LOAD, 0x21, 23,

            // a0 += w0[c] * xv
            0x20, 19, 0x20, 7, 0x20, 6, 0x6a, ...OP_V128_LOAD, 0x20, 23, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 19,
            // a1 += w1[c] * xv
            0x20, 20, 0x20, 8, 0x20, 6, 0x6a, ...OP_V128_LOAD, 0x20, 23, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 20,
            // a2 += w2[c] * xv
            0x20, 21, 0x20, 9, 0x20, 6, 0x6a, ...OP_V128_LOAD, 0x20, 23, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 21,
            // a3 += w3[c] * xv
            0x20, 22, 0x20, 10, 0x20, 6, 0x6a, ...OP_V128_LOAD, 0x20, 23, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 22,

            0x20, 6, 0x41, 16, 0x6a, 0x21, 6, // cBytes += 16
            0x0c, 0,
          0x0b,
        0x0b,

        ...hsumV128ToF32(19), 0x21, 14,
        ...hsumV128ToF32(20), 0x21, 15,
        ...hsumV128ToF32(21), 0x21, 16,
        ...hsumV128ToF32(22), 0x21, 17,

        // Scalar tail for cBytes < colsBytes
        0x02, 0x40,
          0x03, 0x40,
            0x20, 6, 0x20, 11, 0x4e, 0x0d, 1,
            0x20, 1, 0x20, 6, 0x6a, 0x2a, 0x02, 0x00, 0x21, 18, // xf
            0x20, 14, 0x20, 7, 0x20, 6, 0x6a, 0x2a, 0x02, 0x00, 0x20, 18, 0x94, 0x92, 0x21, 14,
            0x20, 15, 0x20, 8, 0x20, 6, 0x6a, 0x2a, 0x02, 0x00, 0x20, 18, 0x94, 0x92, 0x21, 15,
            0x20, 16, 0x20, 9, 0x20, 6, 0x6a, 0x2a, 0x02, 0x00, 0x20, 18, 0x94, 0x92, 0x21, 16,
            0x20, 17, 0x20, 10, 0x20, 6, 0x6a, 0x2a, 0x02, 0x00, 0x20, 18, 0x94, 0x92, 0x21, 17,
            0x20, 6, 0x41, 4, 0x6a, 0x21, 6,
            0x0c, 0,
          0x0b,
        0x0b,

        // Store y[r..r+3]
        0x20, 2, 0x20, 5, 0x41, 2, 0x74, 0x6a, 0x22, 6, // reuse cBytes as yOutPtr
        0x20, 14, 0x38, 0x02, 0x00,
        0x20, 6, 0x20, 15, 0x38, 0x02, 0x04,
        0x20, 6, 0x20, 16, 0x38, 0x02, 0x08,
        0x20, 6, 0x20, 17, 0x38, 0x02, 0x0c,

        // w0 = w3 + colsBytes; r += 4
        0x20, 10, 0x20, 11, 0x6a, 0x21, 7,
        0x20, 5, 0x41, 4, 0x6a, 0x21, 5,
        0x0c, 0,
      0x0b,
    0x0b,

    // Remaining rows: while r < rows
    0x02, 0x40,
      0x03, 0x40,
        0x20, 5, 0x20, 3, 0x4e, 0x0d, 1,
        ...OP_V128_ZERO, 0x21, 19,
        0x41, 0, 0x21, 6,
        0x02, 0x40,
          0x03, 0x40,
            0x20, 6, 0x20, 12, 0x4e, 0x0d, 1,
            0x20, 19,
            0x20, 7, 0x20, 6, 0x6a, ...OP_V128_LOAD,
            0x20, 1, 0x20, 6, 0x6a, ...OP_V128_LOAD,
            ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 19,
            0x20, 6, 0x41, 16, 0x6a, 0x21, 6,
            0x0c, 0,
          0x0b,
        0x0b,
        ...hsumV128ToF32(19), 0x21, 14,
        0x02, 0x40,
          0x03, 0x40,
            0x20, 6, 0x20, 11, 0x4e, 0x0d, 1,
            0x20, 14,
            0x20, 7, 0x20, 6, 0x6a, 0x2a, 0x02, 0x00,
            0x20, 1, 0x20, 6, 0x6a, 0x2a, 0x02, 0x00,
            0x94, 0x92, 0x21, 14,
            0x20, 6, 0x41, 4, 0x6a, 0x21, 6,
            0x0c, 0,
          0x0b,
        0x0b,
        0x20, 2, 0x20, 5, 0x41, 2, 0x74, 0x6a, 0x20, 14, 0x38, 0x02, 0x00,
        0x20, 7, 0x20, 11, 0x6a, 0x21, 7,
        0x20, 5, 0x41, 1, 0x6a, 0x21, 5,
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ];
}

function encodeSimdGemmBody(): number[] {
  // gemm_f32(wPtr=0, xMatPtr=1, yMatPtr=2, rows=3, cols=4, nTokens=5)
  // Computes Y[t, r] = sum_c W[r, c] * X[t, c]
  // Tiled in L2 blocks of 64 tokens; inner loop processes 2 rows x 4 tokens per load.
  // i32 locals:
  //   6=colsBytes, 7=rowsBytes, 8=limit4, 9=tTile, 10=tEnd, 11=r, 12=wRow0,
  //   13=t, 14=x0, 15=x1, 16=x2, 17=x3, 18=cBytes, 19=yBase, 20=rBytes, 21=wRow1, 22=rows2
  // f32 locals: 23=s00, 24=s01, 25=s02, 26=s03, 27=s10, 28=s11, 29=s12, 30=s13, 31=wf0, 32=wf1, 33=xf
  // v128 locals: 34=a00, 35=a01, 36=a02, 37=a03, 38=a10, 39=a11, 40=a12, 41=a13, 42=wv0, 43=wv1, 44=xv
  return [
    3,
    17, 0x7f, // locals 6..22 -> i32
    11, 0x7d, // locals 23..33 -> f32
    11, 0x7b, // locals 34..44 -> v128

    // colsBytes = cols << 2; rowsBytes = rows << 2; limit4 = (cols & ~3) << 2; rows2 = rows & ~1
    0x20, 4, 0x41, 2, 0x74, 0x21, 6,
    0x20, 3, 0x41, 2, 0x74, 0x21, 7,
    0x20, 4, 0x41, 0x7c, 0x71, 0x41, 2, 0x74, 0x21, 8,
    0x20, 3, 0x41, 0x7e, 0x71, 0x21, 22,
    0x41, 0, 0x21, 9, // tTile = 0

    // Outer tile loop: while tTile < nTokens
    0x02, 0x40,
      0x03, 0x40,
        0x20, 9, 0x20, 5, 0x4e, 0x0d, 1,

        // tEnd = min(tTile + 64, nTokens)
        0x20, 9, 0x41, 0xc0, 0x00, 0x6a, 0x22, 10,
        0x20, 5, 0x4c,
        0x04, 0x40,
          0x20, 5, 0x21, 10,
        0x0b,

        // r = 0; wRow0 = wPtr
        0x41, 0, 0x21, 11,
        0x20, 0, 0x21, 12,

        // 2-row loop: while r < rows2
        0x02, 0x40,
          0x03, 0x40,
            0x20, 11, 0x20, 22, 0x4e, 0x0d, 1,
            0x20, 12, 0x20, 6, 0x6a, 0x21, 21, // wRow1 = wRow0 + colsBytes
            0x20, 11, 0x41, 2, 0x74, 0x21, 20, // rBytes = r << 2
            0x20, 9, 0x21, 13, // t = tTile

            // 4-token loop: while t + 4 <= tEnd
            0x02, 0x40,
              0x03, 0x40,
                0x20, 13, 0x41, 4, 0x6a, 0x20, 10, 0x4c, 0x0d, 1,

                0x20, 1, 0x20, 13, 0x20, 6, 0x6c, 0x6a, 0x22, 14,
                0x20, 6, 0x6a, 0x22, 15,
                0x20, 6, 0x6a, 0x22, 16,
                0x20, 6, 0x6a, 0x21, 17,

                ...OP_V128_ZERO, 0x21, 34,
                ...OP_V128_ZERO, 0x21, 35,
                ...OP_V128_ZERO, 0x21, 36,
                ...OP_V128_ZERO, 0x21, 37,
                ...OP_V128_ZERO, 0x21, 38,
                ...OP_V128_ZERO, 0x21, 39,
                ...OP_V128_ZERO, 0x21, 40,
                ...OP_V128_ZERO, 0x21, 41,
                0x41, 0, 0x21, 18, // cBytes = 0

                0x02, 0x40,
                  0x03, 0x40,
                    0x20, 18, 0x20, 8, 0x4e, 0x0d, 1,
                    // wv0, wv1
                    0x20, 12, 0x20, 18, 0x6a, ...OP_V128_LOAD, 0x21, 42,
                    0x20, 21, 0x20, 18, 0x6a, ...OP_V128_LOAD, 0x21, 43,

                    // token 0
                    0x20, 14, 0x20, 18, 0x6a, ...OP_V128_LOAD, 0x21, 44,
                    0x20, 34, 0x20, 42, 0x20, 44, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 34,
                    0x20, 38, 0x20, 43, 0x20, 44, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 38,

                    // token 1
                    0x20, 15, 0x20, 18, 0x6a, ...OP_V128_LOAD, 0x21, 44,
                    0x20, 35, 0x20, 42, 0x20, 44, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 35,
                    0x20, 39, 0x20, 43, 0x20, 44, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 39,

                    // token 2
                    0x20, 16, 0x20, 18, 0x6a, ...OP_V128_LOAD, 0x21, 44,
                    0x20, 36, 0x20, 42, 0x20, 44, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 36,
                    0x20, 40, 0x20, 43, 0x20, 44, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 40,

                    // token 3
                    0x20, 17, 0x20, 18, 0x6a, ...OP_V128_LOAD, 0x21, 44,
                    0x20, 37, 0x20, 42, 0x20, 44, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 37,
                    0x20, 41, 0x20, 43, 0x20, 44, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 41,

                    0x20, 18, 0x41, 16, 0x6a, 0x21, 18,
                    0x0c, 0,
                  0x0b,
                0x0b,

                ...hsumV128ToF32(34), 0x21, 23,
                ...hsumV128ToF32(35), 0x21, 24,
                ...hsumV128ToF32(36), 0x21, 25,
                ...hsumV128ToF32(37), 0x21, 26,
                ...hsumV128ToF32(38), 0x21, 27,
                ...hsumV128ToF32(39), 0x21, 28,
                ...hsumV128ToF32(40), 0x21, 29,
                ...hsumV128ToF32(41), 0x21, 30,

                // Scalar tail cBytes < colsBytes
                0x02, 0x40,
                  0x03, 0x40,
                    0x20, 18, 0x20, 6, 0x4e, 0x0d, 1,
                    0x20, 12, 0x20, 18, 0x6a, 0x2a, 0x02, 0x00, 0x21, 31, // wf0
                    0x20, 21, 0x20, 18, 0x6a, 0x2a, 0x02, 0x00, 0x21, 32, // wf1
                    0x20, 14, 0x20, 18, 0x6a, 0x2a, 0x02, 0x00, 0x21, 33, // xf
                    0x20, 23, 0x20, 31, 0x20, 33, 0x94, 0x92, 0x21, 23,
                    0x20, 27, 0x20, 32, 0x20, 33, 0x94, 0x92, 0x21, 27,
                    0x20, 15, 0x20, 18, 0x6a, 0x2a, 0x02, 0x00, 0x21, 33,
                    0x20, 24, 0x20, 31, 0x20, 33, 0x94, 0x92, 0x21, 24,
                    0x20, 28, 0x20, 32, 0x20, 33, 0x94, 0x92, 0x21, 28,
                    0x20, 16, 0x20, 18, 0x6a, 0x2a, 0x02, 0x00, 0x21, 33,
                    0x20, 25, 0x20, 31, 0x20, 33, 0x94, 0x92, 0x21, 25,
                    0x20, 29, 0x20, 32, 0x20, 33, 0x94, 0x92, 0x21, 29,
                    0x20, 17, 0x20, 18, 0x6a, 0x2a, 0x02, 0x00, 0x21, 33,
                    0x20, 26, 0x20, 31, 0x20, 33, 0x94, 0x92, 0x21, 26,
                    0x20, 30, 0x20, 32, 0x20, 33, 0x94, 0x92, 0x21, 30,
                    0x20, 18, 0x41, 4, 0x6a, 0x21, 18,
                    0x0c, 0,
                  0x0b,
                0x0b,

                // Store Y[t..t+3, r..r+1]
                0x20, 2, 0x20, 13, 0x20, 7, 0x6c, 0x6a, 0x20, 20, 0x6a, 0x22, 19,
                0x20, 23, 0x38, 0x02, 0x00,
                0x20, 19, 0x20, 27, 0x38, 0x02, 0x04,
                0x20, 19, 0x20, 7, 0x6a, 0x22, 19, 0x20, 24, 0x38, 0x02, 0x00,
                0x20, 19, 0x20, 28, 0x38, 0x02, 0x04,
                0x20, 19, 0x20, 7, 0x6a, 0x22, 19, 0x20, 25, 0x38, 0x02, 0x00,
                0x20, 19, 0x20, 29, 0x38, 0x02, 0x04,
                0x20, 19, 0x20, 7, 0x6a, 0x22, 19, 0x20, 26, 0x38, 0x02, 0x00,
                0x20, 19, 0x20, 30, 0x38, 0x02, 0x04,

                0x20, 13, 0x41, 4, 0x6a, 0x21, 13,
                0x0c, 0,
              0x0b,
            0x0b,

            // Remainder tokens: while t < tEnd (for rows r, r+1)
            0x02, 0x40,
              0x03, 0x40,
                0x20, 13, 0x20, 10, 0x4e, 0x0d, 1,
                0x20, 1, 0x20, 13, 0x20, 6, 0x6c, 0x6a, 0x21, 14,
                ...OP_V128_ZERO, 0x21, 34,
                ...OP_V128_ZERO, 0x21, 38,
                0x41, 0, 0x21, 18,
                0x02, 0x40,
                  0x03, 0x40,
                    0x20, 18, 0x20, 8, 0x4e, 0x0d, 1,
                    0x20, 14, 0x20, 18, 0x6a, ...OP_V128_LOAD, 0x21, 44,
                    0x20, 34, 0x20, 12, 0x20, 18, 0x6a, ...OP_V128_LOAD, 0x20, 44, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 34,
                    0x20, 38, 0x20, 21, 0x20, 18, 0x6a, ...OP_V128_LOAD, 0x20, 44, ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 38,
                    0x20, 18, 0x41, 16, 0x6a, 0x21, 18,
                    0x0c, 0,
                  0x0b,
                0x0b,
                ...hsumV128ToF32(34), 0x21, 23,
                ...hsumV128ToF32(38), 0x21, 27,
                0x02, 0x40,
                  0x03, 0x40,
                    0x20, 18, 0x20, 6, 0x4e, 0x0d, 1,
                    0x20, 14, 0x20, 18, 0x6a, 0x2a, 0x02, 0x00, 0x21, 33,
                    0x20, 23, 0x20, 12, 0x20, 18, 0x6a, 0x2a, 0x02, 0x00, 0x20, 33, 0x94, 0x92, 0x21, 23,
                    0x20, 27, 0x20, 21, 0x20, 18, 0x6a, 0x2a, 0x02, 0x00, 0x20, 33, 0x94, 0x92, 0x21, 27,
                    0x20, 18, 0x41, 4, 0x6a, 0x21, 18,
                    0x0c, 0,
                  0x0b,
                0x0b,
                0x20, 2, 0x20, 13, 0x20, 7, 0x6c, 0x6a, 0x20, 20, 0x6a, 0x22, 19,
                0x20, 23, 0x38, 0x02, 0x00,
                0x20, 19, 0x20, 27, 0x38, 0x02, 0x04,
                0x20, 13, 0x41, 1, 0x6a, 0x21, 13,
                0x0c, 0,
              0x0b,
            0x0b,

            // wRow0 = wRow1 + colsBytes; r += 2
            0x20, 21, 0x20, 6, 0x6a, 0x21, 12,
            0x20, 11, 0x41, 2, 0x6a, 0x21, 11,
            0x0c, 0,
          0x0b,
        0x0b,

        // Remainder row (if rows % 2 == 1): while r < rows
        0x02, 0x40,
          0x03, 0x40,
            0x20, 11, 0x20, 3, 0x4e, 0x0d, 1,
            0x20, 11, 0x41, 2, 0x74, 0x21, 20,
            0x20, 9, 0x21, 13,
            0x02, 0x40,
              0x03, 0x40,
                0x20, 13, 0x20, 10, 0x4e, 0x0d, 1,
                0x20, 1, 0x20, 13, 0x20, 6, 0x6c, 0x6a, 0x21, 14,
                ...OP_V128_ZERO, 0x21, 34,
                0x41, 0, 0x21, 18,
                0x02, 0x40,
                  0x03, 0x40,
                    0x20, 18, 0x20, 8, 0x4e, 0x0d, 1,
                    0x20, 34,
                    0x20, 12, 0x20, 18, 0x6a, ...OP_V128_LOAD,
                    0x20, 14, 0x20, 18, 0x6a, ...OP_V128_LOAD,
                    ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 34,
                    0x20, 18, 0x41, 16, 0x6a, 0x21, 18,
                    0x0c, 0,
                  0x0b,
                0x0b,
                ...hsumV128ToF32(34), 0x21, 23,
                0x02, 0x40,
                  0x03, 0x40,
                    0x20, 18, 0x20, 6, 0x4e, 0x0d, 1,
                    0x20, 23,
                    0x20, 12, 0x20, 18, 0x6a, 0x2a, 0x02, 0x00,
                    0x20, 14, 0x20, 18, 0x6a, 0x2a, 0x02, 0x00,
                    0x94, 0x92, 0x21, 23,
                    0x20, 18, 0x41, 4, 0x6a, 0x21, 18,
                    0x0c, 0,
                  0x0b,
                0x0b,
                0x20, 2, 0x20, 13, 0x20, 7, 0x6c, 0x6a, 0x20, 20, 0x6a, 0x20, 23, 0x38, 0x02, 0x00,
                0x20, 13, 0x41, 1, 0x6a, 0x21, 13,
                0x0c, 0,
              0x0b,
            0x0b,
            0x20, 12, 0x20, 6, 0x6a, 0x21, 12,
            0x20, 11, 0x41, 1, 0x6a, 0x21, 11,
            0x0c, 0,
          0x0b,
        0x0b,

        // tTile += 64
        0x20, 9, 0x41, 0xc0, 0x00, 0x6a, 0x21, 9,
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ];
}

function encodeScalarGemvBody(): number[] {
  // gemv_f32(wPtr=0, xPtr=1, yPtr=2, rows=3, cols=4)
  return [
    2,
    4, 0x7f,
    1, 0x7d,
    0x20, 4, 0x41, 4, 0x6c, 0x21, 8,
    0x41, 0, 0x21, 5,
    0x20, 0, 0x21, 7,
    0x02, 0x40,
      0x03, 0x40,
        0x20, 5, 0x20, 3, 0x4e, 0x0d, 1,
        0x43, 0x00, 0x00, 0x00, 0x00, 0x21, 9,
        0x41, 0, 0x21, 6,
        0x02, 0x40,
          0x03, 0x40,
            0x20, 6, 0x20, 4, 0x4e, 0x0d, 1,
            0x20, 9,
            0x20, 7, 0x20, 6, 0x41, 2, 0x74, 0x6a, 0x2a, 0x02, 0x00,
            0x20, 1, 0x20, 6, 0x41, 2, 0x74, 0x6a, 0x2a, 0x02, 0x00,
            0x94, 0x92, 0x21, 9,
            0x20, 6, 0x41, 1, 0x6a, 0x21, 6,
            0x0c, 0,
          0x0b,
        0x0b,
        0x20, 2, 0x20, 5, 0x41, 2, 0x74, 0x6a, 0x20, 9, 0x38, 0x02, 0x00,
        0x20, 7, 0x20, 8, 0x6a, 0x21, 7,
        0x20, 5, 0x41, 1, 0x6a, 0x21, 5,
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ];
}

function encodeScalarGemmBody(): number[] {
  // gemm_f32(wPtr=0, xMatPtr=1, yMatPtr=2, rows=3, cols=4, nTokens=5)
  // Locals: 6=colsBytes, 7=rowsBytes, 8=r, 9=wRow, 10=t, 11=xRow, 12=c, 13=sum(f32)
  return [
    2,
    7, 0x7f,
    1, 0x7d,
    0x20, 4, 0x41, 2, 0x74, 0x21, 6,
    0x20, 3, 0x41, 2, 0x74, 0x21, 7,
    0x41, 0, 0x21, 8,
    0x20, 0, 0x21, 9,
    0x02, 0x40,
      0x03, 0x40,
        0x20, 8, 0x20, 3, 0x4e, 0x0d, 1,
        0x41, 0, 0x21, 10,
        0x02, 0x40,
          0x03, 0x40,
            0x20, 10, 0x20, 5, 0x4e, 0x0d, 1,
            0x20, 1, 0x20, 10, 0x20, 6, 0x6c, 0x6a, 0x21, 11,
            0x43, 0, 0, 0, 0, 0x21, 13,
            0x41, 0, 0x21, 12,
            0x02, 0x40,
              0x03, 0x40,
                0x20, 12, 0x20, 4, 0x4e, 0x0d, 1,
                0x20, 13,
                0x20, 9, 0x20, 12, 0x41, 2, 0x74, 0x6a, 0x2a, 0x02, 0x00,
                0x20, 11, 0x20, 12, 0x41, 2, 0x74, 0x6a, 0x2a, 0x02, 0x00,
                0x94, 0x92, 0x21, 13,
                0x20, 12, 0x41, 1, 0x6a, 0x21, 12,
                0x0c, 0,
              0x0b,
            0x0b,
            0x20, 2, 0x20, 10, 0x20, 7, 0x6c, 0x6a, 0x20, 8, 0x41, 2, 0x74, 0x6a,
            0x20, 13, 0x38, 0x02, 0x00,
            0x20, 10, 0x41, 1, 0x6a, 0x21, 10,
            0x0c, 0,
          0x0b,
        0x0b,
        0x20, 9, 0x20, 6, 0x6a, 0x21, 9,
        0x20, 8, 0x41, 1, 0x6a, 0x21, 8,
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ];
}

function encodeSimdAttnQkBody(): number[] {
  // attn_qk_f32(qPtr=0, kBasePtr=1, kStrideBytes=2, scoresPtr=3, winLen=4, headDim=5, scale=6:f32) -> f32
  // i32 locals: 7=s, 8=kPtr, 9=sPtr, 10=cBytes, 11=limit4, 12=hdBytes
  // f32 locals: 13=maxScore, 14=sc, 15=dot
  // v128 locals: 16..31=qv0..qv15, 32..35=acc0..acc3
  const loadQ16: number[] = [];
  for (let k = 0; k < 16; k++) {
    loadQ16.push(0x20, 0, ...v128LoadOff(k * 16), 0x21, 16 + k);
  }
  const dot64Body: number[] = [];
  for (let k = 0; k < 4; k++) {
    dot64Body.push(
      0x20, 16 + k,
      0x20, 8, ...v128LoadOff(k * 16),
      ...OP_F32X4_MUL,
      0x21, 32 + k
    );
  }
  for (let k = 4; k < 16; k++) {
    const acc = 32 + (k & 3);
    dot64Body.push(
      0x20, acc,
      0x20, 16 + k,
      0x20, 8, ...v128LoadOff(k * 16),
      ...OP_F32X4_MUL,
      ...OP_F32X4_ADD,
      0x21, acc
    );
  }

  return [
    3,
    6, 0x7f, // locals 7..12 -> i32
    3, 0x7d, // locals 13..15 -> f32
    20, 0x7b, // locals 16..35 -> v128

    // maxScore = -Infinity; s = 0; kPtr = kBasePtr; sPtr = scoresPtr
    0x43, 0x00, 0x00, 0x80, 0xff, 0x21, 13,
    0x41, 0, 0x21, 7,
    0x20, 1, 0x21, 8,
    0x20, 3, 0x21, 9,

    // if (headDim == 64)
    0x20, 5, 0x41, ...sleb(64), 0x46,
    0x04, 0x40,
      ...loadQ16,
      0x02, 0x40,
        0x03, 0x40,
          0x20, 7, 0x20, 4, 0x4e, 0x0d, 1, // if s >= winLen break
          ...dot64Body,
          // acc0 = (acc0 + acc1) + (acc2 + acc3)
          0x20, 32, 0x20, 33, ...OP_F32X4_ADD,
          0x20, 34, 0x20, 35, ...OP_F32X4_ADD,
          ...OP_F32X4_ADD,
          0x21, 32,
          // sc = hsum(acc0) * scale
          ...hsumV128ToF32(32), 0x20, 6, 0x94, 0x22, 14,
          // *sPtr = sc
          0x20, 9, 0x20, 14, 0x38, 0x02, 0x00,
          // if (sc > maxScore) maxScore = sc
          0x20, 14, 0x20, 13, 0x5e,
          0x04, 0x40,
            0x20, 14, 0x21, 13,
          0x0b,
          // kPtr += kStrideBytes; sPtr += 4; s += 1
          0x20, 8, 0x20, 2, 0x6a, 0x21, 8,
          0x20, 9, 0x41, 4, 0x6a, 0x21, 9,
          0x20, 7, 0x41, 1, 0x6a, 0x21, 7,
          0x0c, 0,
        0x0b,
      0x0b,
    0x05,
      // General headDim path
      0x20, 5, 0x41, 2, 0x74, 0x21, 12, // hdBytes = headDim << 2
      0x20, 5, 0x41, ...sleb(-4), 0x71, 0x41, 2, 0x74, 0x21, 11, // limit4 = (headDim & ~3) << 2
      0x02, 0x40,
        0x03, 0x40,
          0x20, 7, 0x20, 4, 0x4e, 0x0d, 1,
          ...OP_V128_ZERO, 0x21, 32,
          0x41, 0, 0x21, 10, // cBytes = 0
          0x02, 0x40,
            0x03, 0x40,
              0x20, 10, 0x20, 11, 0x4e, 0x0d, 1,
              0x20, 32,
              0x20, 0, 0x20, 10, 0x6a, ...OP_V128_LOAD,
              0x20, 8, 0x20, 10, 0x6a, ...OP_V128_LOAD,
              ...OP_F32X4_MUL, ...OP_F32X4_ADD, 0x21, 32,
              0x20, 10, 0x41, 16, 0x6a, 0x21, 10,
              0x0c, 0,
            0x0b,
          0x0b,
          ...hsumV128ToF32(32), 0x21, 15,
          0x02, 0x40,
            0x03, 0x40,
              0x20, 10, 0x20, 12, 0x4e, 0x0d, 1,
              0x20, 15,
              0x20, 0, 0x20, 10, 0x6a, 0x2a, 0x02, 0x00,
              0x20, 8, 0x20, 10, 0x6a, 0x2a, 0x02, 0x00,
              0x94, 0x92, 0x21, 15,
              0x20, 10, 0x41, 4, 0x6a, 0x21, 10,
              0x0c, 0,
            0x0b,
          0x0b,
          0x20, 15, 0x20, 6, 0x94, 0x21, 14,
          0x20, 9, 0x20, 14, 0x38, 0x02, 0x00,
          0x20, 14, 0x20, 13, 0x5e,
          0x04, 0x40,
            0x20, 14, 0x21, 13,
          0x0b,
          0x20, 8, 0x20, 2, 0x6a, 0x21, 8,
          0x20, 9, 0x41, 4, 0x6a, 0x21, 9,
          0x20, 7, 0x41, 1, 0x6a, 0x21, 7,
          0x0c, 0,
        0x0b,
      0x0b,
    0x0b,
    0x20, 13,
    0x0b,
  ];
}

function encodeSimdAttnVAccBody(): number[] {
  // attn_v_acc_f32(weightsPtr=0, vBasePtr=1, vStrideBytes=2, outPtr=3, winLen=4, headDim=5) -> ()
  // i32 locals: 6=s, 7=vPtr, 8=wPtr, 9=cBytes, 10=limit4, 11=hdBytes
  // f32 locals: 12=wf
  // v128 locals: 13..28=ov0..ov15, 29=wv
  const zeroOv16: number[] = [];
  const accOv16: number[] = [];
  const storeOv16: number[] = [];
  for (let k = 0; k < 16; k++) {
    zeroOv16.push(...OP_V128_ZERO, 0x21, 13 + k);
    accOv16.push(
      0x20, 13 + k,
      0x20, 7, ...v128LoadOff(k * 16),
      0x20, 29,
      ...OP_F32X4_MUL, ...OP_F32X4_ADD,
      0x21, 13 + k
    );
    storeOv16.push(0x20, 3, 0x20, 13 + k, ...v128StoreOff(k * 16));
  }

  return [
    3,
    6, 0x7f, // locals 6..11 -> i32
    1, 0x7d, // local 12 -> f32
    17, 0x7b, // locals 13..29 -> v128

    0x41, 0, 0x21, 6, // s = 0
    0x20, 1, 0x21, 7, // vPtr = vBasePtr
    0x20, 0, 0x21, 8, // wPtr = weightsPtr

    0x20, 5, 0x41, ...sleb(64), 0x46,
    0x04, 0x40,
      ...zeroOv16,
      0x02, 0x40,
        0x03, 0x40,
          0x20, 6, 0x20, 4, 0x4e, 0x0d, 1,
          0x20, 8, 0x2a, 0x02, 0x00, ...OP_F32X4_SPLAT, 0x21, 29,
          ...accOv16,
          0x20, 7, 0x20, 2, 0x6a, 0x21, 7,
          0x20, 8, 0x41, 4, 0x6a, 0x21, 8,
          0x20, 6, 0x41, 1, 0x6a, 0x21, 6,
          0x0c, 0,
        0x0b,
      0x0b,
      ...storeOv16,
    0x05,
      // General headDim path
      0x20, 5, 0x41, 2, 0x74, 0x21, 11, // hdBytes = headDim << 2
      0x20, 5, 0x41, ...sleb(-4), 0x71, 0x41, 2, 0x74, 0x21, 10, // limit4 = (headDim & ~3) << 2
      0x41, 0, 0x21, 9,
      0x02, 0x40,
        0x03, 0x40,
          0x20, 9, 0x20, 11, 0x4e, 0x0d, 1,
          0x20, 3, 0x20, 9, 0x6a, 0x43, 0, 0, 0, 0, 0x38, 0x02, 0x00,
          0x20, 9, 0x41, 4, 0x6a, 0x21, 9,
          0x0c, 0,
        0x0b,
      0x0b,
      0x02, 0x40,
        0x03, 0x40,
          0x20, 6, 0x20, 4, 0x4e, 0x0d, 1,
          0x20, 8, 0x2a, 0x02, 0x00, 0x22, 12, ...OP_F32X4_SPLAT, 0x21, 29,
          0x41, 0, 0x21, 9,
          0x02, 0x40,
            0x03, 0x40,
              0x20, 9, 0x20, 10, 0x4e, 0x0d, 1,
              0x20, 3, 0x20, 9, 0x6a,
              0x20, 3, 0x20, 9, 0x6a, ...OP_V128_LOAD,
              0x20, 7, 0x20, 9, 0x6a, ...OP_V128_LOAD,
              0x20, 29, ...OP_F32X4_MUL, ...OP_F32X4_ADD,
              ...v128StoreOff(0),
              0x20, 9, 0x41, 16, 0x6a, 0x21, 9,
              0x0c, 0,
            0x0b,
          0x0b,
          0x02, 0x40,
            0x03, 0x40,
              0x20, 9, 0x20, 11, 0x4e, 0x0d, 1,
              0x20, 3, 0x20, 9, 0x6a,
              0x20, 3, 0x20, 9, 0x6a, 0x2a, 0x02, 0x00,
              0x20, 7, 0x20, 9, 0x6a, 0x2a, 0x02, 0x00,
              0x20, 12, 0x94, 0x92,
              0x38, 0x02, 0x00,
              0x20, 9, 0x41, 4, 0x6a, 0x21, 9,
              0x0c, 0,
            0x0b,
          0x0b,
          0x20, 7, 0x20, 2, 0x6a, 0x21, 7,
          0x20, 8, 0x41, 4, 0x6a, 0x21, 8,
          0x20, 6, 0x41, 1, 0x6a, 0x21, 6,
          0x0c, 0,
        0x0b,
      0x0b,
    0x0b,
    0x0b,
  ];
}

function encodeScalarAttnQkBody(): number[] {
  // attn_qk_f32(qPtr=0, kBasePtr=1, kStrideBytes=2, scoresPtr=3, winLen=4, headDim=5, scale=6:f32) -> f32
  // i32 locals: 7=s, 8=kPtr, 9=sPtr, 10=cBytes, 11=hdBytes
  // f32 locals: 12=maxScore, 13=dot, 14=sc
  return [
    2,
    5, 0x7f, // locals 7..11
    3, 0x7d, // locals 12..14
    0x43, 0x00, 0x00, 0x80, 0xff, 0x21, 12,
    0x20, 5, 0x41, 2, 0x74, 0x21, 11,
    0x41, 0, 0x21, 7,
    0x20, 1, 0x21, 8,
    0x20, 3, 0x21, 9,
    0x02, 0x40,
      0x03, 0x40,
        0x20, 7, 0x20, 4, 0x4e, 0x0d, 1,
        0x43, 0, 0, 0, 0, 0x21, 13,
        0x41, 0, 0x21, 10,
        0x02, 0x40,
          0x03, 0x40,
            0x20, 10, 0x20, 11, 0x4e, 0x0d, 1,
            0x20, 13,
            0x20, 0, 0x20, 10, 0x6a, 0x2a, 0x02, 0x00,
            0x20, 8, 0x20, 10, 0x6a, 0x2a, 0x02, 0x00,
            0x94, 0x92, 0x21, 13,
            0x20, 10, 0x41, 4, 0x6a, 0x21, 10,
            0x0c, 0,
          0x0b,
        0x0b,
        0x20, 13, 0x20, 6, 0x94, 0x21, 14,
        0x20, 9, 0x20, 14, 0x38, 0x02, 0x00,
        0x20, 14, 0x20, 12, 0x5e,
        0x04, 0x40,
          0x20, 14, 0x21, 12,
        0x0b,
        0x20, 8, 0x20, 2, 0x6a, 0x21, 8,
        0x20, 9, 0x41, 4, 0x6a, 0x21, 9,
        0x20, 7, 0x41, 1, 0x6a, 0x21, 7,
        0x0c, 0,
      0x0b,
    0x0b,
    0x20, 12,
    0x0b,
  ];
}

function encodeScalarAttnVAccBody(): number[] {
  // attn_v_acc_f32(weightsPtr=0, vBasePtr=1, vStrideBytes=2, outPtr=3, winLen=4, headDim=5) -> ()
  // i32 locals: 6=s, 7=vPtr, 8=wPtr, 9=cBytes, 10=hdBytes
  // f32 locals: 11=wf
  return [
    2,
    5, 0x7f, // locals 6..10
    1, 0x7d, // local 11
    0x20, 5, 0x41, 2, 0x74, 0x21, 10,
    0x41, 0, 0x21, 9,
    0x02, 0x40,
      0x03, 0x40,
        0x20, 9, 0x20, 10, 0x4e, 0x0d, 1,
        0x20, 3, 0x20, 9, 0x6a, 0x43, 0, 0, 0, 0, 0x38, 0x02, 0x00,
        0x20, 9, 0x41, 4, 0x6a, 0x21, 9,
        0x0c, 0,
      0x0b,
    0x0b,
    0x41, 0, 0x21, 6,
    0x20, 1, 0x21, 7,
    0x20, 0, 0x21, 8,
    0x02, 0x40,
      0x03, 0x40,
        0x20, 6, 0x20, 4, 0x4e, 0x0d, 1,
        0x20, 8, 0x2a, 0x02, 0x00, 0x21, 11,
        0x41, 0, 0x21, 9,
        0x02, 0x40,
          0x03, 0x40,
            0x20, 9, 0x20, 10, 0x4e, 0x0d, 1,
            0x20, 3, 0x20, 9, 0x6a,
            0x20, 3, 0x20, 9, 0x6a, 0x2a, 0x02, 0x00,
            0x20, 7, 0x20, 9, 0x6a, 0x2a, 0x02, 0x00,
            0x20, 11, 0x94, 0x92,
            0x38, 0x02, 0x00,
            0x20, 9, 0x41, 4, 0x6a, 0x21, 9,
            0x0c, 0,
          0x0b,
        0x0b,
        0x20, 7, 0x20, 2, 0x6a, 0x21, 7,
        0x20, 8, 0x41, 4, 0x6a, 0x21, 8,
        0x20, 6, 0x41, 1, 0x6a, 0x21, 6,
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ];
}

function buildModuleBytes(useSimd: boolean): Uint8Array {
  // Types:
  // 0: (i32, i32, i32, i32, i32) -> ()               [gemv_f32]
  // 1: (i32, i32, i32, i32, i32, i32) -> ()          [gemm_f32]
  // 2: (i32, i32) -> (i32)                           [argmax_f32]
  // 3: (i32, i32, i32, i32, i32, i32, f32) -> (f32)  [attn_qk_f32]
  // 4: (i32, i32, i32, i32, i32, i32) -> ()          [attn_v_acc_f32]
  const typeSec = section(1, [
    5,
    0x60, 5, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0,
    0x60, 6, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0,
    0x60, 2, 0x7f, 0x7f, 1, 0x7f,
    0x60, 7, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7d, 1, 0x7d,
    0x60, 6, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0,
  ]);

  const funcSec = section(3, [5, 0, 1, 2, 3, 4]);
  const memSec = section(5, [1, 0x01, ...uleb(1), ...uleb(16384)]);
  const expSec = section(7, [
    6,
    ...strBytes('memory'), 0x02, 0,
    ...strBytes('gemv_f32'), 0x00, 0,
    ...strBytes('gemm_f32'), 0x00, 1,
    ...strBytes('argmax_f32'), 0x00, 2,
    ...strBytes('attn_qk_f32'), 0x00, 3,
    ...strBytes('attn_v_acc_f32'), 0x00, 4,
  ]);

  const gemvBody = useSimd ? encodeSimdGemvBody() : encodeScalarGemvBody();
  const gemmBody = useSimd ? encodeSimdGemmBody() : encodeScalarGemmBody();
  const argmaxBody = encodeArgmaxBody();
  const attnQkBody = useSimd ? encodeSimdAttnQkBody() : encodeScalarAttnQkBody();
  const attnVAccBody = useSimd ? encodeSimdAttnVAccBody() : encodeScalarAttnVAccBody();

  const codeSec = section(10, [
    5,
    ...uleb(gemvBody.length), ...gemvBody,
    ...uleb(gemmBody.length), ...gemmBody,
    ...uleb(argmaxBody.length), ...argmaxBody,
    ...uleb(attnQkBody.length), ...attnQkBody,
    ...uleb(attnVAccBody.length), ...attnVAccBody,
  ]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d,
    0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...funcSec,
    ...memSec,
    ...expSec,
    ...codeSec,
  ]);
}

export interface WasmGemvRuntime {
  readonly memory: WebAssembly.Memory;
  readonly simdEnabled: boolean;
  f32View(): Float32Array;
  allocBytes(byteLen: number, align?: number): number;
  getHeapTop(): number;
  setHeapTop(ptr: number): void;
  gemv(wPtr: number, xPtr: number, yPtr: number, rows: number, cols: number): void;
  gemm(wPtr: number, xMatPtr: number, yMatPtr: number, rows: number, cols: number, nTokens: number): void;
  argmax(xPtr: number, len: number): number;
  attnQk(
    qPtr: number,
    kBasePtr: number,
    kStrideBytes: number,
    scoresPtr: number,
    winLen: number,
    headDim: number,
    scale: number
  ): number;
  attnVAcc(
    weightsPtr: number,
    vBasePtr: number,
    vStrideBytes: number,
    outPtr: number,
    winLen: number,
    headDim: number
  ): void;
}

export async function createWasmGemvRuntime(initialBytes = 64 * 1024 * 1024): Promise<WasmGemvRuntime> {
  const simdBytes = buildModuleBytes(true);
  const simdSupported = WebAssembly.validate(simdBytes.buffer as ArrayBuffer);
  const bytes = simdSupported ? simdBytes : buildModuleBytes(false);

  const mod = await WebAssembly.compile(bytes.buffer as ArrayBuffer);
  const instance = await WebAssembly.instantiate(mod);
  const exports = instance.exports as {
    memory: WebAssembly.Memory;
    gemv_f32: (wPtr: number, xPtr: number, yPtr: number, rows: number, cols: number) => void;
    gemm_f32: (wPtr: number, xMatPtr: number, yMatPtr: number, rows: number, cols: number, nTokens: number) => void;
    argmax_f32: (xPtr: number, len: number) => number;
    attn_qk_f32: (
      qPtr: number,
      kBasePtr: number,
      kStrideBytes: number,
      scoresPtr: number,
      winLen: number,
      headDim: number,
      scale: number
    ) => number;
    attn_v_acc_f32: (
      weightsPtr: number,
      vBasePtr: number,
      vStrideBytes: number,
      outPtr: number,
      winLen: number,
      headDim: number
    ) => void;
  };

  const memory = exports.memory;
  const neededPages = Math.ceil(initialBytes / 65536);
  if (neededPages > 1) {
    memory.grow(neededPages - 1);
  }

  let heapTop = 16; // keep 0 non-null
  let cachedF32 = new Float32Array(memory.buffer);

  const ensureBytes = (targetEnd: number) => {
    const curBytes = memory.buffer.byteLength;
    if (targetEnd > curBytes) {
      const extraPages = Math.ceil((targetEnd - curBytes) / 65536);
      memory.grow(extraPages);
      cachedF32 = new Float32Array(memory.buffer);
    }
  };

  return {
    memory,
    simdEnabled: simdSupported,
    f32View() {
      if (cachedF32.buffer !== memory.buffer) {
        cachedF32 = new Float32Array(memory.buffer);
      }
      return cachedF32;
    },
    allocBytes(byteLen: number, align = 16) {
      const aligned = (heapTop + align - 1) & ~(align - 1);
      const end = aligned + byteLen;
      ensureBytes(end);
      heapTop = end;
      return aligned;
    },
    getHeapTop() {
      return heapTop;
    },
    setHeapTop(ptr: number) {
      heapTop = Math.max(16, ptr | 0);
    },
    gemv(wPtr: number, xPtr: number, yPtr: number, rows: number, cols: number) {
      exports.gemv_f32(wPtr, xPtr, yPtr, rows, cols);
    },
    gemm(wPtr: number, xMatPtr: number, yMatPtr: number, rows: number, cols: number, nTokens: number) {
      exports.gemm_f32(wPtr, xMatPtr, yMatPtr, rows, cols, nTokens);
    },
    argmax(xPtr: number, len: number) {
      return exports.argmax_f32(xPtr, len);
    },
    attnQk(qPtr, kBasePtr, kStrideBytes, scoresPtr, winLen, headDim, scale) {
      return exports.attn_qk_f32(qPtr, kBasePtr, kStrideBytes, scoresPtr, winLen, headDim, scale);
    },
    attnVAcc(weightsPtr, vBasePtr, vStrideBytes, outPtr, winLen, headDim) {
      exports.attn_v_acc_f32(weightsPtr, vBasePtr, vStrideBytes, outPtr, winLen, headDim);
    },
  };
}
