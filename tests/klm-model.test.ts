import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { ArrayBufferSource, SafetensorsFile } from '../lib/inference/safetensors';
import { Boris2Tokenizer, type TokenizerJson } from '../lib/inference/tokenizer';
import { parseContentRange } from '../lib/inference/downloader';
import { applySuppressedTokensInPlace, sampleFromLogits } from '../lib/inference/sampling';
import {
  cloneKlmCpuCache,
  computeYarnRopeTables,
  createKlmCpuCache,
  forwardKlmPrefillBatch,
  forwardKlmStepCached,
  forwardKlmTeacherForcedAll,
  forwardKlmUncachedLastLogits,
  forwardSwarmStepBatchKlm,
  loadKlmCpuContext,
} from '../lib/inference/klm-cpu';
import type { KlmArchitectureConfig } from '../lib/model/manifest';

interface TensorSpec {
  name: string;
  dtype: 'F32' | 'I32' | 'I64';
  shape: number[];
  bytes: Uint8Array;
}

function makeF32Tensor(
  name: string,
  shape: number[],
  seedStart: number,
  scale = 0.08
): { spec: TensorSpec; nextSeed: number } {
  const count = shape.reduce((a, b) => a * b, 1);
  const arr = new Float32Array(count);
  let seed = seedStart;
  for (let i = 0; i < count; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    arr[i] = ((seed / 0xffffffff) * 2 - 1) * scale;
  }
  return {
    spec: {
      name,
      dtype: 'F32',
      shape,
      bytes: new Uint8Array(arr.buffer),
    },
    nextSeed: seed,
  };
}

function makeConstF32Tensor(name: string, shape: number[], value: number): TensorSpec {
  const count = shape.reduce((a, b) => a * b, 1);
  const arr = new Float32Array(count);
  arr.fill(value);
  return {
    name,
    dtype: 'F32',
    shape,
    bytes: new Uint8Array(arr.buffer),
  };
}

function buildSafetensorsBuffer(specs: TensorSpec[]): ArrayBuffer {
  let offset = 0;
  const header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> =
    {};
  for (const t of specs) {
    const start = offset;
    const end = start + t.bytes.byteLength;
    header[t.name] = {
      dtype: t.dtype,
      shape: t.shape,
      data_offsets: [start, end],
    };
    offset = end;
  }
  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const totalBytes = 8 + headerBytes.byteLength + offset;
  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, headerBytes.byteLength, true);
  dv.setUint32(4, 0, true);
  out.set(headerBytes, 8);
  for (const t of specs) {
    const [start] = header[t.name].data_offsets;
    out.set(t.bytes, 8 + headerBytes.byteLength + start);
  }
  return out.buffer;
}

test('KLM 1.6 tokenizer regex pre-tokenization and <eos> special token handling work cleanly', () => {
  const tokJson: TokenizerJson = {
    added_tokens: [
      {
        id: 0,
        content: '<pad>',
        single_word: false,
        lstrip: false,
        rstrip: false,
        normalized: false,
        special: true,
      },
      {
        id: 1,
        content: '<bos>',
        single_word: false,
        lstrip: false,
        rstrip: false,
        normalized: false,
        special: true,
      },
      {
        id: 2,
        content: '<eos>',
        single_word: false,
        lstrip: false,
        rstrip: false,
        normalized: false,
        special: true,
      },
    ],
    pre_tokenizer: {
      type: 'Sequence',
      pretokenizers: [
        {
          type: 'Split',
          pattern: {
            Regex: "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
          },
        },
        { type: 'ByteLevel' },
      ],
    },
    model: {
      type: 'BPE',
      vocab: (() => {
        const v: Record<string, number> = { '<pad>': 0, '<bos>': 1, '<eos>': 2 };
        let nextId = 3;
        let extra = 0;
        for (let b = 0; b < 256; b++) {
          const isDirect =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
          const ch = isDirect ? String.fromCharCode(b) : String.fromCharCode(256 + extra++);
          if (!(ch in v)) v[ch] = nextId++;
        }
        return v;
      })(),
      merges: [],
    },
  };

  // Use the standard synthetic byte map order via createSyntheticTokenizer's byte convention:
  // just check (?i:...) regex compilation & <eos> id resolution here via explicit ASCII sample.
  const tok = new Boris2Tokenizer(tokJson);
  assert.equal(tok.eosTokenId, 2);
  assert.equal(tok.bosTokenId, 1);
  assert.equal(tok.padTokenId, 0);
  const ids = tok.encode("I'M<eos>42");
  assert.ok(ids.includes(2), 'Expected <eos> token ID 2');
  const decoded = tok.decode(ids, { skipSpecialTokens: true });
  assert.ok(!decoded.includes('<eos>'));
});

test('KLM 1.6 Safetensors I32/I64/F32 loading and CPU forward-pass cached == uncached across EOS boundary', async () => {
  const cfg: KlmArchitectureConfig = {
    modelType: 'klm',
    vocabSize: 64,
    activeVocabSize: 56,
    hiddenSize: 16,
    intermediateSize: 32,
    numHiddenLayers: 4,
    attentionEvery: 4,
    numAttentionHeads: 2,
    numKeyValueHeads: 1,
    headDim: 8,
    gdnHeads: 2,
    gdnHeadDim: 8,
    gdnConvKernel: 4,
    rmsNormEps: 1e-6,
    gdnNormEps: 1e-5,
    decayFloor: -20.0,
    ropeTheta: 10000.0,
    maxPositionEmbeddings: 32,
    nBigrams: 8,
    nTrigrams: 4,
    ngramDim: 4,
    ngramOovRow: 0,
    eosResetsContext: true,
    bosTokenId: 1,
    eosTokenId: 2,
    padTokenId: 0,
    tieWordEmbeddings: true,
  };

  const specs: TensorSpec[] = [];
  let seed = 1337;
  const addRand = (name: string, shape: number[], scale = 0.08) => {
    const res = makeF32Tensor(name, shape, seed, scale);
    specs.push(res.spec);
    seed = res.nextSeed;
  };

  addRand('model.embed.weight', [cfg.vocabSize, cfg.hiddenSize]);
  specs.push(makeConstF32Tensor('model.norm.weight', [cfg.hiddenSize], 1.0));
  addRand('model.attn_res_query', [2 * cfg.numHiddenLayers + 1, cfg.hiddenSize], 0.05);
  specs.push(makeConstF32Tensor('model.attn_res_norm', [2 * cfg.numHiddenLayers + 1, cfg.hiddenSize], 1.0));

  const bigramKeys = new Int32Array([
    (1 << 16) | 5,
    (5 << 16) | 6,
    (6 << 16) | 2,
    (2 << 16) | 7,
    100,
    101,
    102,
    103,
  ]);
  specs.push({
    name: 'model.memory.bigram_keys',
    dtype: 'I32',
    shape: [cfg.nBigrams],
    bytes: new Uint8Array(bigramKeys.buffer),
  });
  addRand('model.memory.bigram.weight', [cfg.nBigrams + 1, cfg.ngramDim]);
  addRand('model.memory.bigram_proj.weight', [cfg.hiddenSize, cfg.ngramDim]);

  const trigramKeys = new BigInt64Array([
    (BigInt(1) << 36n) | (BigInt(5) << 18n) | BigInt(6),
    (BigInt(2) << 36n) | (BigInt(7) << 18n) | BigInt(8),
    5000n,
    9000n,
  ]);
  specs.push({
    name: 'model.memory.trigram_keys',
    dtype: 'I64',
    shape: [cfg.nTrigrams],
    bytes: new Uint8Array(trigramKeys.buffer),
  });
  addRand('model.memory.trigram.weight', [cfg.nTrigrams + 1, cfg.ngramDim]);
  addRand('model.memory.trigram_proj.weight', [cfg.hiddenSize, cfg.ngramDim]);

  const qd = cfg.numAttentionHeads * cfg.headDim;
  const kd = cfg.numKeyValueHeads * cfg.headDim;
  const inner = cfg.gdnHeads * cfg.gdnHeadDim;

  for (let i = 0; i < cfg.numHiddenLayers; i++) {
    const p = `model.blocks.${i}`;
    specs.push(makeConstF32Tensor(`${p}.mixer_norm.weight`, [cfg.hiddenSize], 1.0));
    specs.push(makeConstF32Tensor(`${p}.ffn_norm.weight`, [cfg.hiddenSize], 1.0));
    addRand(`${p}.ffn.gate.weight`, [cfg.intermediateSize, cfg.hiddenSize]);
    addRand(`${p}.ffn.up.weight`, [cfg.intermediateSize, cfg.hiddenSize]);
    addRand(`${p}.ffn.down.weight`, [cfg.hiddenSize, cfg.intermediateSize]);

    const isAttn = i % cfg.attentionEvery === cfg.attentionEvery - 1;
    if (isAttn) {
      addRand(`${p}.mixer.q_proj.weight`, [qd, cfg.hiddenSize]);
      addRand(`${p}.mixer.k_proj.weight`, [kd, cfg.hiddenSize]);
      addRand(`${p}.mixer.v_proj.weight`, [kd, cfg.hiddenSize]);
      addRand(`${p}.mixer.gate_proj.weight`, [cfg.hiddenSize, cfg.hiddenSize]);
      addRand(`${p}.mixer.o_proj.weight`, [cfg.hiddenSize, qd]);
      specs.push(makeConstF32Tensor(`${p}.mixer.q_norm.weight`, [cfg.headDim], 1.0));
      specs.push(makeConstF32Tensor(`${p}.mixer.k_norm.weight`, [cfg.headDim], 1.0));
      specs.push({
        name: `${p}.mixer.value_mix`,
        dtype: 'F32',
        shape: [2],
        bytes: new Uint8Array(new Float32Array([0.75, 0.25]).buffer),
      });
    } else {
      addRand(`${p}.mixer.q_proj.weight`, [inner, cfg.hiddenSize]);
      addRand(`${p}.mixer.k_proj.weight`, [inner, cfg.hiddenSize]);
      addRand(`${p}.mixer.v_proj.weight`, [inner, cfg.hiddenSize]);
      addRand(`${p}.mixer.b_proj.weight`, [inner, cfg.hiddenSize]);
      addRand(`${p}.mixer.w_proj.weight`, [inner, cfg.hiddenSize]);
      addRand(`${p}.mixer.f_proj.0.weight`, [cfg.gdnHeadDim, cfg.hiddenSize]);
      addRand(`${p}.mixer.f_proj.1.weight`, [inner, cfg.gdnHeadDim]);
      addRand(`${p}.mixer.g_proj.0.weight`, [cfg.gdnHeadDim, cfg.hiddenSize]);
      addRand(`${p}.mixer.g_proj.1.weight`, [inner, cfg.gdnHeadDim]);
      addRand(`${p}.mixer.g_proj.1.bias`, [inner]);
      addRand(`${p}.mixer.q_conv1d.weight`, [inner, cfg.gdnConvKernel]);
      addRand(`${p}.mixer.k_conv1d.weight`, [inner, cfg.gdnConvKernel]);
      addRand(`${p}.mixer.v_conv1d.weight`, [inner, cfg.gdnConvKernel]);
      addRand(`${p}.mixer.A_log`, [cfg.gdnHeads]);
      addRand(`${p}.mixer.dt_bias`, [inner]);
      specs.push(makeConstF32Tensor(`${p}.mixer.o_norm.weight`, [cfg.gdnHeadDim], 1.0));
      addRand(`${p}.mixer.o_proj.weight`, [cfg.hiddenSize, inner]);
    }
  }

  const sf = await SafetensorsFile.open(new ArrayBufferSource(buildSafetensorsBuffer(specs)));
  const readBigrams = await sf.readInt32('model.memory.bigram_keys');
  assert.deepEqual(Array.from(readBigrams.slice(0, 2)), [bigramKeys[0], bigramKeys[1]]);

  const ctx = await loadKlmCpuContext(sf, cfg);
  // Sequence spans an <eos> reset (token id 2) in the middle
  const seq = [1, 5, 6, 2, 7, 8, 9];

  const uncachedLast = forwardKlmUncachedLastLogits(ctx, seq);
  const teacherAll = forwardKlmTeacherForcedAll(ctx, seq);
  assert.equal(teacherAll.length, seq.length);

  // Batch prefill prefix [1, 5, 6, 2] then step through [7, 8, 9]
  const splitCache = createKlmCpuCache(cfg, seq.length);
  forwardKlmPrefillBatch(ctx, splitCache, seq.slice(0, 4), 4, false);
  let splitLast: Float32Array = new Float32Array(cfg.vocabSize);
  for (let pos = 4; pos < seq.length; pos++) {
    splitLast = forwardKlmStepCached(ctx, splitCache, seq, pos, pos === seq.length - 1);
  }

  let maxCachedVsUncached = 0;
  let maxSplitVsTeacher = 0;
  for (let v = 0; v < cfg.vocabSize; v++) {
    assert.ok(Number.isFinite(uncachedLast[v]), `Non-finite logit at ${v}`);
    const d1 = Math.abs(uncachedLast[v] - teacherAll[seq.length - 1][v]);
    const d2 = Math.abs(splitLast[v] - teacherAll[seq.length - 1][v]);
    if (d1 > maxCachedVsUncached) maxCachedVsUncached = d1;
    if (d2 > maxSplitVsTeacher) maxSplitVsTeacher = d2;
  }
  assert.ok(
    maxCachedVsUncached < 1e-5,
    `Uncached vs step-by-step cached mismatch: ${maxCachedVsUncached}`
  );
  assert.ok(
    maxSplitVsTeacher < 1e-5,
    `Batch prefill + step decode vs step-by-step mismatch: ${maxSplitVsTeacher}`
  );

  // Verify EOS reset property: doc 2 alone [7, 8, 9] matches doc 2 preceded by [1, 5, 6, 2]
  const secondDocAlone = forwardKlmUncachedLastLogits(ctx, [7, 8, 9]);
  let maxEosResetDiff = 0;
  for (let v = 0; v < cfg.vocabSize; v++) {
    const d = Math.abs(uncachedLast[v] - secondDocAlone[v]);
    if (d > maxEosResetDiff) maxEosResetDiff = d;
  }
  assert.ok(
    maxEosResetDiff < 1e-5,
    `EOS document reset isolation failed: max diff=${maxEosResetDiff}`
  );

  // Verify batched Swarm decoding across 3 diverging trajectories matches single-stream cached steps
  const sharedPrefix = [1, 5, 6];
  const baseSwarmCache = createKlmCpuCache(cfg, 16);
  const pre = forwardKlmPrefillBatch(ctx, baseSwarmCache, sharedPrefix, sharedPrefix.length, false);
  const trajectories = [
    [1, 5, 6, 7, 8],
    [1, 5, 6, 2, 9], // spans an EOS boundary in trajectory 1
    [1, 5, 6, 10, 11],
  ];
  const swarmSlots = trajectories.map((traj) => ({
    ids: traj.slice(0, sharedPrefix.length),
    cache: cloneKlmCpuCache(baseSwarmCache, cfg, 16),
    lastLogits: new Float32Array(pre.lastLogits),
  }));
  const refCaches = trajectories.map(() => cloneKlmCpuCache(baseSwarmCache, cfg, 16));
  for (let stepPos = sharedPrefix.length; stepPos < trajectories[0].length; stepPos++) {
    for (let b = 0; b < trajectories.length; b++) {
      swarmSlots[b].ids.push(trajectories[b][stepPos]);
    }
    forwardSwarmStepBatchKlm(ctx, swarmSlots);
    for (let b = 0; b < trajectories.length; b++) {
      const refLogits = forwardKlmStepCached(
        ctx,
        refCaches[b],
        trajectories[b],
        stepPos,
        true
      );
      let maxDiff = 0;
      for (let v = 0; v < cfg.vocabSize; v++) {
        const d = Math.abs(swarmSlots[b].lastLogits[v] - refLogits[v]);
        if (d > maxDiff) maxDiff = d;
      }
      assert.ok(
        maxDiff < 1e-5,
        `KLM Swarm batch step mismatch at pos=${stepPos}, slot=${b}: ${maxDiff}`
      );
    }
  }

  // Verify token suppression prevents sampling pad/bos/unused embeddings [0, 1, 56..63]
  const suppressIds = [0, 1, 56, 57, 58, 59, 60, 61, 62, 63];
  const skewed = new Float32Array(cfg.vocabSize);
  skewed.fill(-10);
  skewed[0] = 50;
  skewed[1] = 40;
  skewed[60] = 60;
  skewed[12] = 2;
  const sampled = sampleFromLogits(skewed, {
    temperature: 0,
    topP: 1,
    suppressTokenIds: suppressIds,
  });
  assert.equal(sampled, 12);

  const maskedCopy = new Float32Array(skewed);
  applySuppressedTokensInPlace(maskedCopy, suppressIds);
  assert.equal(maskedCopy[0], -Infinity);
  assert.equal(maskedCopy[60], -Infinity);
  assert.equal(maskedCopy[12], 2);

  // Verify out-of-range token IDs are rejected explicitly
  assert.throws(() => forwardKlmUncachedLastLogits(ctx, [-1]), /Token ID out of range/);
  assert.throws(() => forwardKlmUncachedLastLogits(ctx, [cfg.vocabSize]), /Token ID out of range/);
});

test('KLM WebGPU WGSL_GDN_ONORM shader indexes g1Bias across all heads via idx', () => {
  const src = fs.readFileSync(path.join(process.cwd(), 'lib/inference/klm-webgpu.ts'), 'utf8');
  assert.ok(src.includes('let gVal = gGate[idx] + g1Bias[idx];'));
  assert.ok(!src.includes('g1Bias[d]'));
});

test('parseContentRange strictly validates HTTP 206 byte ranges', () => {
  assert.deepEqual(parseContentRange('bytes 100-999/1000'), { start: 100, end: 999, total: 1000 });
  assert.deepEqual(parseContentRange('bytes 0-511/*'), { start: 0, end: 511, total: null });
  assert.equal(parseContentRange(null), null);
  assert.equal(parseContentRange('items 0-10/20'), null);
  assert.equal(parseContentRange('bytes 500-400/1000'), null);
  assert.equal(parseContentRange('bytes 0-1000/1000'), null);
});

test('computeYarnRopeTables applies YaRN mscale and interpolation factor accurately for KLM 1.6 Chat', () => {
  const baseCfg: KlmArchitectureConfig = {
    modelType: 'klm',
    vocabSize: 64,
    activeVocabSize: 56,
    hiddenSize: 16,
    intermediateSize: 32,
    numHiddenLayers: 4,
    attentionEvery: 4,
    numAttentionHeads: 2,
    numKeyValueHeads: 1,
    headDim: 8,
    gdnHeads: 2,
    gdnHeadDim: 8,
    gdnConvKernel: 4,
    rmsNormEps: 1e-6,
    gdnNormEps: 1e-5,
    decayFloor: -20.0,
    ropeTheta: 10000.0,
    maxPositionEmbeddings: 64,
    nBigrams: 8,
    nTrigrams: 4,
    ngramDim: 4,
    ngramOovRow: 0,
    eosResetsContext: true,
    bosTokenId: 1,
    eosTokenId: 2,
    padTokenId: 0,
    tieWordEmbeddings: true,
  };

  const baseTables = computeYarnRopeTables(baseCfg);
  assert.ok(Math.abs(baseTables.ropeCos[0] - 1.0) < 1e-6);
  assert.ok(Math.abs(baseTables.ropeSin[0]) < 1e-6);

  const yarnCfg: KlmArchitectureConfig = {
    ...baseCfg,
    yarnFactor: 16.0,
    yarnOriginalMaxPositionEmbeddings: 2048,
  };
  const yarnTables = computeYarnRopeTables(yarnCfg);
  const expectedMscale = 0.1 * Math.log(16.0) + 1.0;
  assert.ok(Math.abs(yarnTables.ropeCos[0] - expectedMscale) < 1e-5);
  assert.ok(Math.abs(yarnTables.ropeSin[0]) < 1e-6);

  assert.throws(
    () => createKlmCpuCache(yarnCfg, Number.MAX_SAFE_INTEGER),
    /Insufficient browser memory to allocate/
  );
});
