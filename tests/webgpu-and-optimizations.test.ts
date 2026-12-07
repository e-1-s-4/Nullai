import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createSyntheticTokenizer } from './helpers/synthetic-tokenizer';
import { isLoopedTokenSequence } from '../lib/inference/sampling';
import { ArrayBufferSource, SafetensorsFile } from '../lib/inference/safetensors';
import {
  cloneCpuKvCache,
  createCpuKvCache,
  forwardPrefillBatch,
  forwardStepCached,
  forwardSwarmStepBatchBoris2,
  loadBoris2CpuContext,
} from '../lib/inference/boris2-cpu';
import { cloneKlmCpuCache, createKlmCpuCache } from '../lib/inference/klm-cpu';
import {
  BORIS2_THINK_MANIFEST,
  KLM_1_6_CHAT_MANIFEST,
  type Boris2ArchitectureConfig,
  type KlmArchitectureConfig,
} from '../lib/model/manifest';

interface ParsedBinding {
  index: number;
  space: string;
  name: string;
}

function extractBalancedBlock(src: string, openIdx: number, openChar: string, closeChar: string): string {
  let depth = 0;
  let inSingle = false;
  let inDouble = false;
  let inBacktick = false;
  let inLineComment = false;
  for (let i = openIdx; i < src.length; i++) {
    const ch = src[i];
    const prev = i > 0 ? src[i - 1] : '';
    if (inLineComment) {
      if (ch === '\n') inLineComment = false;
      continue;
    }
    if (!inSingle && !inDouble && !inBacktick && ch === '/' && src[i + 1] === '/') {
      inLineComment = true;
      continue;
    }
    if (ch === "'" && !inDouble && !inBacktick && prev !== '\\') inSingle = !inSingle;
    else if (ch === '"' && !inSingle && !inBacktick && prev !== '\\') inDouble = !inDouble;
    else if (ch === '`' && !inSingle && !inDouble && prev !== '\\') inBacktick = !inBacktick;
    if (inSingle || inDouble || inBacktick) continue;
    if (ch === openChar) depth++;
    else if (ch === closeChar) {
      depth--;
      if (depth === 0) return src.slice(openIdx, i + 1);
    }
  }
  throw new Error(`Unbalanced ${openChar}${closeChar} at ${openIdx}`);
}

function extractWgslConstants(src: string): Map<string, string> {
  const map = new Map<string, string>();
  const declRe = /const\s+(WGSL_[A-Z0-9_]+)\s*=\s*(?:([A-Z0-9_]+)\s*\+\s*)?\/\*\s*wgsl\s*\*\/\s*`/g;
  let m: RegExpExecArray | null;
  while ((m = declRe.exec(src)) !== null) {
    const name = m[1];
    const prefixName = m[2];
    const bodyStart = m.index + m[0].length;
    const endTick = src.indexOf('`;', bodyStart);
    assert.ok(endTick > bodyStart, `Missing closing backtick for ${name}`);
    const body = src.slice(bodyStart, endTick);
    const full = prefixName ? (map.get(prefixName) ?? '') + '\n' + body : body;
    map.set(name, full);
  }
  return map;
}

function parseWgslBindingsAndFunctions(wgsl: string): {
  bindings: ParsedBinding[];
  fnBodies: Map<string, string>;
} {
  const stripped = wgsl.replace(/\/\/[^\n]*/g, '');
  const bindings: ParsedBinding[] = [];
  const bindRe = /@group\(0\)\s*@binding\((\d+)\)\s*var<([^>]+)>\s*([A-Za-z_][A-Za-z0-9_]*)\s*:/g;
  let bm: RegExpExecArray | null;
  while ((bm = bindRe.exec(stripped)) !== null) {
    bindings.push({
      index: Number(bm[1]),
      space: bm[2].trim(),
      name: bm[3],
    });
  }

  const fnBodies = new Map<string, string>();
  const fnRe = /\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;
  let fm: RegExpExecArray | null;
  while ((fm = fnRe.exec(stripped)) !== null) {
    const fnName = fm[1];
    // Skip past parameter list and optional return type to opening '{'
    const parenOpen = fm.index + fm[0].length - 1;
    const paramsBlock = extractBalancedBlock(stripped, parenOpen, '(', ')');
    const afterParamsIdx = parenOpen + paramsBlock.length;
    const braceIdx = stripped.indexOf('{', afterParamsIdx);
    assert.ok(braceIdx !== -1, `Missing body brace for fn ${fnName}`);
    const body = extractBalancedBlock(stripped, braceIdx, '{', '}');
    fnBodies.set(fnName, body);
  }
  return { bindings, fnBodies };
}

function getStaticallyUsedBindings(
  wgsl: string,
  entryPoint: string
): { bindingIndices: number[]; storageCount: number; combinedBody: string } {
  const { bindings, fnBodies } = parseWgslBindingsAndFunctions(wgsl);
  assert.ok(fnBodies.has(entryPoint), `Entry point ${entryPoint} not found in WGSL`);

  const visitedFns = new Set<string>();
  const queue = [entryPoint];
  const combinedParts: string[] = [];
  while (queue.length > 0) {
    const cur = queue.shift()!;
    if (visitedFns.has(cur)) continue;
    visitedFns.add(cur);
    const body = fnBodies.get(cur);
    if (!body) continue;
    combinedParts.push(body);
    for (const candidateFn of fnBodies.keys()) {
      if (!visitedFns.has(candidateFn) && new RegExp(`\\b${candidateFn}\\s*\\(`).test(body)) {
        queue.push(candidateFn);
      }
    }
  }
  const combinedBody = combinedParts.join('\n');

  const usedIndices: number[] = [];
  let storageCount = 0;
  for (const b of bindings) {
    if (new RegExp(`\\b${b.name}\\b`).test(combinedBody)) {
      usedIndices.push(b.index);
      if (b.space.startsWith('storage')) storageCount++;
    }
  }
  usedIndices.sort((a, b) => a - b);
  return { bindingIndices: usedIndices, storageCount, combinedBody };
}

const WGSL_RESERVED_WORDS = new Set([
  'NULL', 'Self', 'abstract', 'active', 'alignas', 'alignof', 'as', 'asm', 'asm_fragment',
  'async', 'attribute', 'auto', 'await', 'become', 'binding_array', 'cast', 'catch', 'class',
  'co_await', 'co_return', 'co_yield', 'coherent', 'column_major', 'common', 'compile',
  'compile_fragment', 'concept', 'const_cast', 'consteval', 'constexpr', 'constinit', 'crate',
  'debugger', 'decltype', 'delete', 'demote', 'demote_to_helper', 'do', 'dynamic_cast', 'enum',
  'explicit', 'export', 'extends', 'extern', 'external', 'fallthrough', 'filter', 'final',
  'finally', 'friend', 'from', 'fxgroup', 'get', 'goto', 'groupshared', 'highp', 'impl',
  'implements', 'import', 'inline', 'instanceof', 'interface', 'layout', 'lowp', 'macro',
  'macro_rules', 'match', 'mediump', 'meta', 'mod', 'module', 'move', 'mut', 'mutable',
  'namespace', 'new', 'nil', 'noexcept', 'noinline', 'nointerpolation', 'noperspective', 'null',
  'nullptr', 'of', 'operator', 'package', 'packoffset', 'partition', 'pass', 'patch',
  'pixelfragment', 'precise', 'precision', 'premerge', 'priv', 'protected', 'pub', 'public',
  'readonly', 'ref', 'regardless', 'register', 'reinterpret_cast', 'require', 'resource',
  'restrict', 'self', 'set', 'shared', 'sizeof', 'smooth', 'snorm', 'static', 'static_assert',
  'static_cast', 'std', 'subroutine', 'super', 'target', 'template', 'this', 'thread_local',
  'throw', 'trait', 'try', 'type', 'typedef', 'typeid', 'typename', 'typeof', 'union',
  'unless', 'unorm', 'unsafe', 'unsized', 'use', 'using', 'varying', 'virtual', 'volatile',
  'wgsl', 'where', 'with', 'writeonly', 'yield',
]);

function verifyWebGpuEngineBindings(relPath: string) {
  const src = fs.readFileSync(path.join(process.cwd(), relPath), 'utf8');
  const wgslMap = extractWgslConstants(src);
  assert.ok(wgslMap.size > 0, `No WGSL constants parsed from ${relPath}`);

  for (const [wgslName, wgslBody] of wgslMap.entries()) {
    const stripped = wgslBody.replace(/\/\/[^\n]*/g, '');
    const tokens = stripped.match(/\b[A-Za-z_][A-Za-z0-9_]*\b/g) ?? [];
    for (const tok of tokens) {
      assert.ok(
        !WGSL_RESERVED_WORDS.has(tok),
        `${relPath} ${wgslName}: identifier '${tok}' is a WGSL reserved keyword`
      );
    }
  }

  // Map module local variable name -> WGSL constant name
  const modVarToWgsl = new Map<string, string>();
  const modInlineRe =
    /const\s+(m[A-Za-z0-9_]+|mod[A-Za-z0-9_]+)\s*=\s*await\s+(?:this\.)?compileMod(?:ule)?\(([A-Z0-9_]+)/g;
  let mm: RegExpExecArray | null;
  while ((mm = modInlineRe.exec(src)) !== null) {
    modVarToWgsl.set(mm[1], mm[2]);
  }
  const borisModRe = /const\s+([A-Za-z0-9_]+)\s*=\s*dev\.createShaderModule\(\{\s*code:\s*([A-Z0-9_]+)\s*\}\)/g;
  while ((mm = borisModRe.exec(src)) !== null) {
    modVarToWgsl.set(mm[1], mm[2]);
  }

  // Map pipeline variable/property -> { wgslName, entryPoint }
  const pipeMeta = new Map<string, { wgslName: string; entryPoint: string }>();
  const pipeRe =
    /(this\.[A-Za-z0-9_]+)\s*=\s*await\s+dev\.createComputePipelineAsync\(\{\s*layout:\s*'auto',\s*compute:\s*\{\s*module:\s*([A-Za-z0-9_]+),\s*entryPoint:\s*'([^']+)'/g;
  let pm: RegExpExecArray | null;
  while ((pm = pipeRe.exec(src)) !== null) {
    const pipeProp = pm[1];
    const modVar = pm[2];
    const entryPoint = pm[3];
    const wgslName = modVarToWgsl.get(modVar);
    assert.ok(wgslName, `${relPath}: Cannot resolve module ${modVar} for ${pipeProp}`);
    pipeMeta.set(pipeProp, { wgslName, entryPoint });
  }
  assert.ok(pipeMeta.size >= 7, `${relPath}: Expected pipelines parsed, got ${pipeMeta.size}`);

  // Verify every pipeline's entry point uses <= 8 storage buffers
  const pipeBindings = new Map<string, number[]>();
  for (const [pipeProp, meta] of pipeMeta.entries()) {
    const wgsl = wgslMap.get(meta.wgslName);
    assert.ok(wgsl, `${relPath}: Missing WGSL ${meta.wgslName}`);
    const info = getStaticallyUsedBindings(wgsl, meta.entryPoint);
    assert.ok(
      info.storageCount <= 8,
      `${relPath} ${pipeProp} (${meta.entryPoint}) uses ${info.storageCount} storage buffers (> 8 limit)`
    );
    pipeBindings.set(pipeProp, info.bindingIndices);
  }

  // Verify every dev.createBindGroup matches its pipeline's exact layout: 'auto' bindings
  const bgRe = /dev\.createBindGroup\(/g;
  let bgMatch: RegExpExecArray | null;
  let checkedBindGroups = 0;
  while ((bgMatch = bgRe.exec(src)) !== null) {
    const objOpen = src.indexOf('{', bgMatch.index + bgMatch[0].length);
    const block = extractBalancedBlock(src, objOpen, '{', '}');
    const layoutMatch = /layout:\s*([A-Za-z0-9_.]+)\.getBindGroupLayout\(0\)/.exec(block);
    assert.ok(layoutMatch, `${relPath}: createBindGroup without getBindGroupLayout(0): ${block}`);
    const pipeRef = layoutMatch[1];
    const expected = pipeBindings.get(pipeRef);
    assert.ok(expected, `${relPath}: Unknown pipeline ${pipeRef} in createBindGroup`);

    const entriesIdx = block.indexOf('entries:');
    assert.ok(entriesIdx !== -1, `${relPath}: Missing entries in createBindGroup`);
    const arrOpen = block.indexOf('[', entriesIdx);
    const entriesBlock = extractBalancedBlock(block, arrOpen, '[', ']');
    const actual: number[] = [];
    const entryBindingRe = /binding:\s*(\d+)/g;
    let em: RegExpExecArray | null;
    while ((em = entryBindingRe.exec(entriesBlock)) !== null) {
      actual.push(Number(em[1]));
    }
    actual.sort((a, b) => a - b);
    assert.deepEqual(
      actual,
      expected,
      `${relPath}: BindGroup mismatch for ${pipeRef}: got [${actual.join(', ')}], shader expects [${expected.join(', ')}]`
    );
    checkedBindGroups++;
  }
  assert.ok(checkedBindGroups >= 15, `${relPath}: Expected >=15 bindGroups checked`);

  return { src, wgslMap };
}

test('Boris-2 WebGPU shaders pass static layout:auto bindGroup matching, barrier safety, and NaN guards', () => {
  const { wgslMap } = verifyWebGpuEngineBindings('lib/inference/boris2-webgpu.ts');

  const canonAttn = wgslMap.get('WGSL_CANON_ATTN')!;
  const attnFn = parseWgslBindingsAndFunctions(canonAttn).fnBodies.get('attention_step')!;
  const dotIdx = attnFn.indexOf('dot_wg[0]');
  const sIncIdx = attnFn.indexOf('s = s + 1u');
  assert.ok(dotIdx > 0 && sIncIdx > dotIdx);
  assert.ok(
    attnFn.slice(dotIdx, sIncIdx).includes('workgroupBarrier()'),
    'attention_step must issue workgroupBarrier() after dot_wg[0] read before next loop iteration'
  );

  const canonFn = parseWgslBindingsAndFunctions(canonAttn).fnBodies.get('canon_conv')!;
  assert.ok(canonFn.includes('select(0.0, qkvHist['), 'canon_conv must guard history reads with select()');

  const batchAttn = wgslMap.get('WGSL_BORIS_CANON_ATTN_BATCH')!;
  const batchAttnFn = parseWgslBindingsAndFunctions(batchAttn).fnBodies.get('attention_step_batch')!;
  const bDotIdx = batchAttnFn.indexOf('dot_wg[0]');
  const bSIncIdx = batchAttnFn.indexOf('s = s + 1u');
  assert.ok(batchAttnFn.slice(bDotIdx, bSIncIdx).includes('workgroupBarrier()'));
  const batchCanonFn = parseWgslBindingsAndFunctions(batchAttn).fnBodies.get('canon_conv_batch')!;
  assert.ok(batchCanonFn.includes('select(0.0, qkvHist['));
});

test('KLM 1.6 WebGPU shaders pass static layout:auto bindGroup matching, attn_res_mix barrier, and NaN guards', () => {
  const { wgslMap } = verifyWebGpuEngineBindings('lib/inference/klm-webgpu.ts');

  for (const [constName, fnName] of [
    ['WGSL_ATTN_RES', 'attn_res_mix'],
    ['WGSL_KLM_ATTN_RES_BATCH', 'attn_res_mix_batch'],
  ] as const) {
    const fn = parseWgslBindingsAndFunctions(wgslMap.get(constName)!).fnBodies.get(fnName)!;
    const scaleRead = fn.indexOf('inverseSqrt(wg_sum[0]');
    const nextWrite = fn.indexOf('wg_sum[tid] = dotVal', scaleRead);
    assert.ok(scaleRead > 0 && nextWrite > scaleRead);
    assert.ok(
      fn.slice(scaleRead, nextWrite).includes('workgroupBarrier()'),
      `${fnName} must barrier after reading wg_sum[0] scale before writing wg_sum[tid]`
    );
  }

  for (const [constName, fnName] of [
    ['WGSL_KLM_ATTN', 'klm_attention_step'],
    ['WGSL_KLM_ATTN_STEP_BATCH', 'klm_attention_step_batch'],
  ] as const) {
    const fn = parseWgslBindingsAndFunctions(wgslMap.get(constName)!).fnBodies.get(fnName)!;
    const dotIdx = fn.indexOf('dot_wg[0]');
    const sIncIdx = fn.indexOf('s = s + 1u');
    assert.ok(dotIdx > 0 && sIncIdx > dotIdx);
    assert.ok(fn.slice(dotIdx, sIncIdx).includes('workgroupBarrier()'));
  }

  for (const [constName, fnName] of [
    ['WGSL_SHORT_CONV', 'short_conv_silu'],
    ['WGSL_KLM_SHORT_CONV_BATCH', 'short_conv_silu_batch'],
  ] as const) {
    const fn = parseWgslBindingsAndFunctions(wgslMap.get(constName)!).fnBodies.get(fnName)!;
    assert.ok(fn.includes('select(0.0,'), `${fnName} must guard window reads with select()`);
  }

  for (const [constName, fnName] of [
    ['WGSL_GDN_RECURRENCE', 'gdn_recurrence'],
    ['WGSL_KLM_GDN_RECURRENCE_BATCH', 'gdn_recurrence_batch'],
  ] as const) {
    const fn = parseWgslBindingsAndFunctions(wgslMap.get(constName)!).fnBodies.get(fnName)!;
    assert.ok(fn.includes('select(state['), `${fnName} must guard doc-start reset with select()`);
  }
});

test('Boris2Tokenizer.createStreamingDecoder matches full decode() across UTF-8 splits and special tokens', () => {
  const tok = createSyntheticTokenizer();
  const samples = [
    'Hello world!',
    'UTF-8 symbols: café, naïve, ∑∞, 🚀✨🎉!',
    '<|im_start|>user\nTest 🚀!<|im_end|>\n<|im_start|>assistant\n<think>ok</think>Done!<|endoftext|>',
  ];

  for (const skipSpecialTokens of [false, true]) {
    for (const sample of samples) {
      const ids = tok.encode(sample);
      const dec = tok.createStreamingDecoder({ skipSpecialTokens });
      let streamed = '';
      for (const id of ids) {
        streamed += dec.pushToken(id);
      }
      streamed += dec.flush();
      assert.equal(
        streamed,
        tok.decode(ids, { skipSpecialTokens }),
        `Streaming decoder mismatch (skipSpecial=${skipSpecialTokens}) for ${sample}`
      );
    }
  }
});

test('CPU cache cloning isolates KV, canon, and GDN state for Swarm prefix sharing', () => {
  const borisCfg = BORIS2_THINK_MANIFEST.architecture as Boris2ArchitectureConfig;
  const bSrc = createCpuKvCache(borisCfg, 16);
  bSrc.length = 4;
  bSrc.k[0][3] = 1.25;
  bSrc.v[1][7] = -2.5;
  bSrc.rawPrev[0][5] = 0.75;
  bSrc.rawPrev[0][15] = -0.25;

  const bClone = cloneCpuKvCache(bSrc, borisCfg, 16);
  assert.equal(bClone.k[0][3], 1.25);
  assert.equal(bClone.v[1][7], -2.5);
  assert.equal(bClone.rawPrev[0][5], 0.75);
  assert.equal(bClone.rawPrev[0][15], -0.25);
  bClone.k[0][3] = 99;
  bClone.rawPrev[0][5] = 88;
  assert.equal(bSrc.k[0][3], 1.25);
  assert.equal(bSrc.rawPrev[0][5], 0.75);

  const klmCfg = KLM_1_6_CHAT_MANIFEST.architecture as KlmArchitectureConfig;
  const kSrc = createKlmCpuCache(klmCfg, 16);
  kSrc.length = 4;
  const gdnIdx = kSrc.gdnState.findIndex(Boolean);
  const attnIdx = kSrc.attnK.findIndex(Boolean);
  assert.ok(gdnIdx >= 0 && attnIdx >= 0);
  kSrc.gdnState[gdnIdx]![10] = 3.5;
  kSrc.gdnWinQ[gdnIdx]![2] = -1.5;
  kSrc.attnK[attnIdx]![4] = 0.5;
  kSrc.attnV[attnIdx]![4] = -0.5;

  const kClone = cloneKlmCpuCache(kSrc, klmCfg, 16);
  assert.equal(kClone.gdnState[gdnIdx]![10], 3.5);
  assert.equal(kClone.gdnWinQ[gdnIdx]![2], -1.5);
  assert.equal(kClone.attnK[attnIdx]![4], 0.5);
  kClone.gdnState[gdnIdx]![10] = 0;
  kClone.attnK[attnIdx]![4] = 0;
  assert.equal(kSrc.gdnState[gdnIdx]![10], 3.5);
  assert.equal(kSrc.attnK[attnIdx]![4], 0.5);
});

test('isLoopedTokenSequence detects periodic repeats without false positives on varied sequences', () => {
  const varied = Array.from({ length: 180 }, (_, i) => (i * 17 + 3) % 500);
  assert.equal(isLoopedTokenSequence(varied), false);

  const shortSeq = [1, 2, 3, 1, 2, 3];
  assert.equal(isLoopedTokenSequence(shortSeq), false);

  const period5Loop = Array.from({ length: 140 }, (_, i) => [42, 99, 13, 7, 108][i % 5]);
  assert.equal(isLoopedTokenSequence(period5Loop), true);
});

test('UI fixes preserve desktop Copy/Edit visibility and isolate thinking timer from totalMs', () => {
  const msgSrc = fs.readFileSync(path.join(process.cwd(), 'components/MessageItem.tsx'), 'utf8');
  assert.ok(!msgSrc.includes('md:opacity-0'));
  assert.ok(!msgSrc.includes('?? metadata?.totalMs'));
});

test('Boris-2 Swarm batched decode matches single-stream forwardStepCached across diverging branches', async () => {
  const cfg: Boris2ArchitectureConfig = {
    modelType: 'boris2',
    vocabSize: 64,
    hiddenSize: 16,
    intermediateSize: 32,
    numHiddenLayers: 2,
    numAttentionHeads: 2,
    numKeyValueHeads: 1,
    headDim: 8,
    rmsNormEps: 1e-6,
    ropeTheta: 10000,
    maxPositionEmbeddings: 32,
    canonKernel: 3,
    ngramInsertAfter: 1,
    ngramRank: 4,
    ngramRows: 16,
    ngramOovRow: 0,
    ngramBigramEntries: 4,
    ngramTrigramEntries: 2,
    eosResetsContext: true,
    eosTokenId: 2,
    padTokenId: 0,
    tieWordEmbeddings: true,
  };

  let seed = 4242;
  const specs: Array<{ name: string; dtype: 'F32' | 'I64'; shape: number[]; bytes: Uint8Array }> = [];
  const addF32 = (name: string, shape: number[], scale = 0.08) => {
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

  const sf = await SafetensorsFile.open(new ArrayBufferSource(buf.buffer));
  const ctx = await loadBoris2CpuContext(sf, cfg);
  const sharedPrefix = [1, 5, 6];
  const baseCache = createCpuKvCache(cfg, 16);
  const pre = forwardPrefillBatch(ctx, baseCache, sharedPrefix, sharedPrefix.length, false);
  const trajectories = [
    [1, 5, 6, 7, 8],
    [1, 5, 6, 2, 9],
    [1, 5, 6, 10, 11],
  ];
  const swarmSlots = trajectories.map((traj) => ({
    ids: traj.slice(0, sharedPrefix.length),
    cache: cloneCpuKvCache(baseCache, cfg, 16),
    lastLogits: new Float32Array(pre.lastLogits),
  }));
  const refCaches = trajectories.map(() => cloneCpuKvCache(baseCache, cfg, 16));

  for (let stepPos = sharedPrefix.length; stepPos < trajectories[0].length; stepPos++) {
    for (let b = 0; b < trajectories.length; b++) {
      swarmSlots[b].ids.push(trajectories[b][stepPos]);
    }
    forwardSwarmStepBatchBoris2(ctx, swarmSlots);
    for (let b = 0; b < trajectories.length; b++) {
      const refLogits = forwardStepCached(ctx, refCaches[b], trajectories[b], stepPos, true);
      let maxDiff = 0;
      for (let v = 0; v < cfg.vocabSize; v++) {
        const d = Math.abs(swarmSlots[b].lastLogits[v] - refLogits[v]);
        if (d > maxDiff) maxDiff = d;
      }
      assert.ok(maxDiff < 1e-5, `Boris-2 Swarm batch step mismatch at pos=${stepPos}, slot=${b}: ${maxDiff}`);
    }
  }
});

test('WebGPU engines implement single-submit fused greedy decode, persistent swarmWorkspace, and GPU argmax_batch', () => {
  for (const relPath of ['lib/inference/boris2-webgpu.ts', 'lib/inference/klm-webgpu.ts']) {
    const src = fs.readFileSync(path.join(process.cwd(), relPath), 'utf8');
    assert.ok(src.includes('stepAndReadArgmaxGreedy('), `${relPath}: missing stepAndReadArgmaxGreedy`);
    assert.ok(src.includes('stepAndReadLogits('), `${relPath}: missing stepAndReadLogits`);
    assert.ok(src.includes('syncSingleSuppress('), `${relPath}: missing syncSingleSuppress`);
    assert.ok(src.includes('WGSL_ARGMAX_BATCH'), `${relPath}: missing WGSL_ARGMAX_BATCH`);
    assert.ok(src.includes('suppress_logits_batch'), `${relPath}: missing suppress_logits_batch`);
    assert.ok(src.includes('ensureSwarmWorkspace('), `${relPath}: missing ensureSwarmWorkspace`);
    assert.ok(src.includes('destroySwarmWorkspace('), `${relPath}: missing destroySwarmWorkspace`);
    assert.ok(
      src.includes('this.destroySwarmWorkspace()'),
      `${relPath}: unload() must destroy cached swarmWorkspace`
    );
    assert.ok(
      src.includes('copyBufferToBuffer(ws.argmaxBatchOutBuf, 0, ws.argmaxBatchReadBuf, 0, B * 4)'),
      `${relPath}: greedy swarm wave must read back only B * 4 bytes`
    );
  }
});

test('KLM-1.6 Swarm batch consolidates packed matmuls and satisfies vec4 stride alignment', () => {
  const klmSrc = fs.readFileSync(path.join(process.cwd(), 'lib/inference/klm-webgpu.ts'), 'utf8');
  assert.ok(klmSrc.includes('fn swiglu_packed_batch('), 'missing swiglu_packed_batch');
  assert.ok(
    klmSrc.includes('fn mul_sigmoid_gate_packed_batch('),
    'missing mul_sigmoid_gate_packed_batch'
  );
  assert.ok(!klmSrc.includes('swiglu_sep_batch'), 'obsolete swiglu_sep_batch should be removed');
  assert.ok(
    klmSrc.includes('inStride4') && klmSrc.includes('inOff4'),
    'matmul_batch should support inStride/inOffset for packed F1/G1 slices'
  );
  assert.ok(klmSrc.includes('blk.bgQkvGate'), 'KLM swarm should dispatch packed bgQkvGate');
  assert.ok(klmSrc.includes('blk.bgGdnIn'), 'KLM swarm should dispatch packed bgGdnIn');
  assert.ok(klmSrc.includes('blk.bgFfnGateUp'), 'KLM swarm should dispatch packed bgFfnGateUp');

  const cfg = KLM_1_6_CHAT_MANIFEST.architecture as KlmArchitectureConfig;
  const H = cfg.hiddenSize;
  const qd = cfg.numAttentionHeads * cfg.headDim;
  const kd = cfg.numKeyValueHeads * cfg.headDim;
  const inner = cfg.gdnHeads * cfg.gdnHeadDim;
  const attnStride = qd + 2 * kd + H;
  const gdnStride = 5 * inner + 2 * cfg.gdnHeadDim;

  assert.equal(attnStride % 4, 0, 'KLM attnStride must be 4-float aligned');
  assert.equal(gdnStride % 4, 0, 'KLM gdnStride must be 4-float aligned');
  assert.equal(cfg.gdnHeadDim % 4, 0, 'KLM gdnHeadDim must be vec4 aligned');
  assert.equal((5 * inner) % 4, 0, 'KLM F1 inOffset must be vec4 aligned');
  assert.equal((5 * inner + cfg.gdnHeadDim) % 4, 0, 'KLM G1 inOffset must be vec4 aligned');
});


