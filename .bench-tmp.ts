import { performance } from 'node:perf_hooks';
import { ArrayBufferSource, SafetensorsFile } from './lib/inference/safetensors';
import { Boris2CpuEngine } from './lib/inference/boris2-cpu';
import { KlmCpuEngine } from './lib/inference/klm-cpu';
import { Boris2Tokenizer } from './lib/inference/tokenizer';
import { createSyntheticTokenizer } from './tests/helpers/synthetic-tokenizer';
import { BORIS2_THINK_MANIFEST, KLM_1_6_CHAT_MANIFEST, type Boris2ArchitectureConfig, type KlmArchitectureConfig } from './lib/model/manifest';

function makeSafetensors(specs: Array<{ name: string; dtype: 'F32' | 'I64' | 'I32'; shape: number[]; bytes: Uint8Array }>): ArrayBuffer {
  let dataOffset = 0;
  const header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {};
  for (const s of specs) {
    header[s.name] = { dtype: s.dtype, shape: s.shape, data_offsets: [dataOffset, dataOffset + s.bytes.byteLength] };
    dataOffset += s.bytes.byteLength;
  }
  const hBytes = new TextEncoder().encode(JSON.stringify(header));
  const buf = new Uint8Array(8 + hBytes.byteLength + dataOffset);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, hBytes.byteLength, true);
  dv.setUint32(4, 0, true);
  buf.set(hBytes, 8);
  for (const s of specs) {
    buf.set(s.bytes, 8 + hBytes.byteLength + header[s.name].data_offsets[0]);
  }
  return buf.buffer;
}

function buildBorisSynthBuffer(cfg: Boris2ArchitectureConfig): ArrayBuffer {
  let seed = 1337;
  const specs: Array<{ name: string; dtype: 'F32' | 'I64' | 'I32'; shape: number[]; bytes: Uint8Array }> = [];
  const addF32 = (name: string, shape: number[], scale = 0.02) => {
    const count = shape.reduce((a, b) => a * b, 1);
    const arr = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      arr[i] = ((seed / 0xffffffff) * 2 - 1) * scale;
    }
    specs.push({ name, dtype: 'F32', shape, bytes: new Uint8Array(arr.buffer) });
  };
  const addI64 = (name: string, vals: bigint[]) => {
    const arr = new BigInt64Array(vals);
    specs.push({ name, dtype: 'I64', shape: [vals.length], bytes: new Uint8Array(arr.buffer) });
  };
  addF32('model.embed_tokens.weight', [cfg.vocabSize, cfg.hiddenSize]);
  addF32('model.norm.weight', [cfg.hiddenSize], 1.0);
  addI64('model.ngram.bigram_keys', [10n, 20n, 30n, 40n]);
  addI64('model.ngram.bigram_rows', [1n, 2n, 3n, 4n]);
  addI64('model.ngram.trigram_keys', [100n, 200n]);
  addI64('model.ngram.trigram_rows', [5n, 6n]);
  addF32('model.ngram.table', [cfg.ngramRows, cfg.ngramRank]);
  addF32('model.ngram.proj', [cfg.hiddenSize, cfg.ngramRank]);
  const qd = cfg.numAttentionHeads * cfg.headDim;
  const kd = cfg.numKeyValueHeads * cfg.headDim;
  const qkvDim = qd + 2 * kd;
  for (let i = 0; i < cfg.numHiddenLayers; i++) {
    const p = `model.layers.${i}`;
    addF32(`${p}.input_layernorm.weight`, [cfg.hiddenSize], 1.0);
    addF32(`${p}.post_attention_layernorm.weight`, [cfg.hiddenSize], 1.0);
    addF32(`${p}.self_attn.canon`, [qkvDim, cfg.canonKernel]);
    addF32(`${p}.self_attn.qkv_proj.weight`, [qkvDim, cfg.hiddenSize]);
    addF32(`${p}.self_attn.o_proj.weight`, [cfg.hiddenSize, qd]);
    addF32(`${p}.mlp.gate_up_proj.weight`, [2 * cfg.intermediateSize, cfg.hiddenSize]);
    addF32(`${p}.mlp.down_proj.weight`, [cfg.hiddenSize, cfg.intermediateSize]);
  }
  return makeSafetensors(specs);
}

function buildKlmSynthBuffer(cfg: KlmArchitectureConfig): ArrayBuffer {
  let seed = 7331;
  const specs: Array<{ name: string; dtype: 'F32' | 'I64' | 'I32'; shape: number[]; bytes: Uint8Array }> = [];
  const addF32 = (name: string, shape: number[], scale = 0.02) => {
    const count = shape.reduce((a, b) => a * b, 1);
    const arr = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      arr[i] = ((seed / 0xffffffff) * 2 - 1) * scale;
    }
    specs.push({ name, dtype: 'F32', shape, bytes: new Uint8Array(arr.buffer) });
  };
  const addI32 = (name: string, vals: number[]) => {
    const arr = new Int32Array(vals);
    specs.push({ name, dtype: 'I32', shape: [vals.length], bytes: new Uint8Array(arr.buffer) });
  };
  const addI64 = (name: string, vals: bigint[]) => {
    const arr = new BigInt64Array(vals);
    specs.push({ name, dtype: 'I64', shape: [vals.length], bytes: new Uint8Array(arr.buffer) });
  };
  const H = cfg.hiddenSize;
  const qd = cfg.numAttentionHeads * cfg.headDim;
  const kd = cfg.numKeyValueHeads * cfg.headDim;
  const inner = cfg.gdnHeads * cfg.gdnHeadDim;
  const inter = cfg.intermediateSize;
  addF32('model.embed.weight', [cfg.vocabSize, H]);
  addF32('model.norm.weight', [H], 1.0);
  addF32('model.attn_res_query', [2 * cfg.numHiddenLayers + 1, H]);
  addF32('model.attn_res_norm', [2 * cfg.numHiddenLayers + 1, H], 1.0);
  addI32('model.memory.bigram_keys', [10, 20, 30, 40]);
  addF32('model.memory.bigram.weight', [5, cfg.ngramDim]);
  addF32('model.memory.bigram_proj.weight', [H, cfg.ngramDim]);
  addI64('model.memory.trigram_keys', [100n, 200n]);
  addF32('model.memory.trigram.weight', [3, cfg.ngramDim]);
  addF32('model.memory.trigram_proj.weight', [H, cfg.ngramDim]);
  for (let i = 0; i < cfg.numHiddenLayers; i++) {
    const p = `model.blocks.${i}`;
    const isAttn = i % cfg.attentionEvery === cfg.attentionEvery - 1;
    addF32(`${p}.mixer_norm.weight`, [H], 1.0);
    addF32(`${p}.ffn_norm.weight`, [H], 1.0);
    addF32(`${p}.ffn.gate.weight`, [inter, H]);
    addF32(`${p}.ffn.up.weight`, [inter, H]);
    addF32(`${p}.ffn.down.weight`, [H, inter]);
    if (isAttn) {
      addF32(`${p}.mixer.q_proj.weight`, [qd, H]);
      addF32(`${p}.mixer.k_proj.weight`, [kd, H]);
      addF32(`${p}.mixer.v_proj.weight`, [kd, H]);
      addF32(`${p}.mixer.gate_proj.weight`, [H, H]);
      addF32(`${p}.mixer.o_proj.weight`, [H, H]);
      addF32(`${p}.mixer.q_norm.weight`, [cfg.headDim], 1.0);
      addF32(`${p}.mixer.k_norm.weight`, [cfg.headDim], 1.0);
      addF32(`${p}.mixer.value_mix`, [2], 0.5);
    } else {
      addF32(`${p}.mixer.q_proj.weight`, [inner, H]);
      addF32(`${p}.mixer.k_proj.weight`, [inner, H]);
      addF32(`${p}.mixer.v_proj.weight`, [inner, H]);
      addF32(`${p}.mixer.b_proj.weight`, [inner, H]);
      addF32(`${p}.mixer.w_proj.weight`, [inner, H]);
      addF32(`${p}.mixer.f_proj.0.weight`, [cfg.gdnHeadDim, H]);
      addF32(`${p}.mixer.f_proj.1.weight`, [inner, cfg.gdnHeadDim]);
      addF32(`${p}.mixer.g_proj.0.weight`, [cfg.gdnHeadDim, H]);
      addF32(`${p}.mixer.g_proj.1.weight`, [inner, cfg.gdnHeadDim]);
      addF32(`${p}.mixer.g_proj.1.bias`, [inner]);
      addF32(`${p}.mixer.q_conv1d.weight`, [inner, cfg.gdnConvKernel]);
      addF32(`${p}.mixer.k_conv1d.weight`, [inner, cfg.gdnConvKernel]);
      addF32(`${p}.mixer.v_conv1d.weight`, [inner, cfg.gdnConvKernel]);
      addF32(`${p}.mixer.A_log`, [cfg.gdnHeads], 0.5);
      addF32(`${p}.mixer.dt_bias`, [inner], 0.5);
      addF32(`${p}.mixer.o_norm.weight`, [cfg.gdnHeadDim], 1.0);
      addF32(`${p}.mixer.o_proj.weight`, [H, inner]);
    }
  }
  return makeSafetensors(specs);
}

async function benchBoris() {
  const baseCfg = BORIS2_THINK_MANIFEST.architecture as Boris2ArchitectureConfig;
  const cfg: Boris2ArchitectureConfig = {
    ...baseCfg,
    maxPositionEmbeddings: 512,
    ngramRows: 16,
    ngramBigramEntries: 4,
    ngramTrigramEntries: 2,
  };
  const manifest = { ...BORIS2_THINK_MANIFEST, architecture: cfg };
  const ab = buildBorisSynthBuffer(cfg);
  const tok = createSyntheticTokenizer();
  const engine = new Boris2CpuEngine(async () => ({
    sf: await SafetensorsFile.open(new ArrayBufferSource(ab)),
    tokenizer: tok,
  }), manifest);
  const tLoad = performance.now();
  await engine.load(() => {});
  const loadMs = performance.now() - tLoad;

  const ctx = engine.getContext();
  // Kernel bench: LM Head GEMV 32768x512
  const kStart = performance.now();
  const kIters = 25;
  for (let i = 0; i < kIters; i++) {
    ctx.wasm.gemv(ctx.weights.lmHeadPtr, ctx.normPtr, ctx.yPtr, cfg.vocabSize, cfg.hiddenSize);
  }
  const lmGemvMs = (performance.now() - kStart) / kIters;

  const prompt = Array.from({ length: 32 }, (_, i) => (i % 50) + 1);
  // Warmup
  await engine.generate({ promptIds: prompt.slice(0, 8), maxNewTokens: 4, temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1, doSample: false, eosTokenId: 2, stopStrings: [] }, () => {});
  const gen = await engine.generate({ promptIds: prompt, maxNewTokens: 32, temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1, doSample: false, eosTokenId: 2, stopStrings: [] }, () => {});
  const sw4 = await engine.generateSwarmBatch({
    candidates: Array.from({ length: 4 }, (_, i) => ({
      id: i, promptIds: prompt.slice(0, 24), maxNewTokens: 16, temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1, doSample: false, stopStrings: [],
    })),
    eosTokenId: 2,
    checkLooped: false,
  }, () => {});
  const sw8 = await engine.generateSwarmBatch({
    candidates: Array.from({ length: 8 }, (_, i) => ({
      id: i, promptIds: prompt.slice(0, 24), maxNewTokens: 16, temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1, doSample: false, stopStrings: [],
    })),
    eosTokenId: 2,
    checkLooped: false,
  }, () => {});
  const mem = process.memoryUsage();
  console.log('BORIS2_BEFORE:', JSON.stringify({
    loadMs: Math.round(loadMs),
    lmGemvMs: Number(lmGemvMs.toFixed(3)),
    ttftMs: Number(gen.ttftMs.toFixed(1)),
    decodeMs: Number(gen.decodeMs.toFixed(1)),
    tokPerSec: Number(gen.tokensPerSec.toFixed(2)),
    first5: gen.generatedIds.slice(0, 5),
    sw4Tps: Number(sw4.tokensPerSec.toFixed(2)),
    sw4Ms: Number(sw4.decodeMs.toFixed(1)),
    sw8Tps: Number(sw8.tokensPerSec.toFixed(2)),
    sw8Ms: Number(sw8.decodeMs.toFixed(1)),
    heapMB: Math.round(mem.heapUsed / 1e6),
    rssMB: Math.round(mem.rss / 1e6),
  }));
  await engine.unload();
}

async function benchKlm() {
  const baseCfg = KLM_1_6_CHAT_MANIFEST.architecture as KlmArchitectureConfig;
  const cfg: KlmArchitectureConfig = {
    ...baseCfg,
    maxPositionEmbeddings: 512,
  };
  const manifest = { ...KLM_1_6_CHAT_MANIFEST, architecture: cfg };
  const ab = buildKlmSynthBuffer(cfg);
  const tok = createSyntheticTokenizer();
  const engine = new KlmCpuEngine(async () => ({
    sf: await SafetensorsFile.open(new ArrayBufferSource(ab)),
    tokenizer: tok,
  }), manifest);
  const tLoad = performance.now();
  await engine.load(() => {});
  const loadMs = performance.now() - tLoad;

  const prompt = Array.from({ length: 32 }, (_, i) => (i % 50) + 1);
  await engine.generate({ promptIds: prompt.slice(0, 8), maxNewTokens: 4, temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1, doSample: false, eosTokenId: 2, stopStrings: [] }, () => {});
  const gen = await engine.generate({ promptIds: prompt, maxNewTokens: 32, temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1, doSample: false, eosTokenId: 2, stopStrings: [] }, () => {});
  const sw4 = await engine.generateSwarmBatch({
    candidates: Array.from({ length: 4 }, (_, i) => ({
      id: i, promptIds: prompt.slice(0, 24), maxNewTokens: 16, temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1, doSample: false, stopStrings: [],
    })),
    eosTokenId: 2,
    checkLooped: false,
  }, () => {});
  const sw8 = await engine.generateSwarmBatch({
    candidates: Array.from({ length: 8 }, (_, i) => ({
      id: i, promptIds: prompt.slice(0, 24), maxNewTokens: 16, temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1, doSample: false, stopStrings: [],
    })),
    eosTokenId: 2,
    checkLooped: false,
  }, () => {});
  const mem = process.memoryUsage();
  console.log('KLM16_BEFORE:', JSON.stringify({
    loadMs: Math.round(loadMs),
    ttftMs: Number(gen.ttftMs.toFixed(1)),
    decodeMs: Number(gen.decodeMs.toFixed(1)),
    tokPerSec: Number(gen.tokensPerSec.toFixed(2)),
    first5: gen.generatedIds.slice(0, 5),
    sw4Tps: Number(sw4.tokensPerSec.toFixed(2)),
    sw4Ms: Number(sw4.decodeMs.toFixed(1)),
    sw8Tps: Number(sw8.tokensPerSec.toFixed(2)),
    sw8Ms: Number(sw8.decodeMs.toFixed(1)),
    heapMB: Math.round(mem.heapUsed / 1e6),
    rssMB: Math.round(mem.rss / 1e6),
  }));
  await engine.unload();
}

(async () => { await benchBoris();
await benchKlm(); })();
