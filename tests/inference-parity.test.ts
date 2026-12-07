import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { SafetensorsFile, type RandomAccessSource } from '../lib/inference/safetensors';
import { Boris2Tokenizer, type TokenizerJson } from '../lib/inference/tokenizer';
import {
  Boris2CpuEngine,
  forwardPrefillBatch,
  forwardStepCached,
  forwardTeacherForcedAll,
  forwardUncachedLastLogits,
  createCpuKvCache,
} from '../lib/inference/boris2-cpu';
import {
  KlmCpuEngine,
  createKlmCpuCache,
  forwardKlmPrefillBatch,
  forwardKlmStepCached,
  forwardKlmTeacherForcedAll,
  forwardKlmUncachedLastLogits,
} from '../lib/inference/klm-cpu';
import {
  BORIS2_MANIFEST,
  BORIS2_THINK_MANIFEST,
  KLM_1_6_MANIFEST,
  type ModelManifest,
} from '../lib/model/manifest';
import type { DiagnosticsBundle } from '../lib/inference/worker-protocol';

class NodeFileSource implements RandomAccessSource {
  private readonly fd: number;
  public readonly byteLength: number;

  constructor(path: string) {
    this.fd = fs.openSync(path, 'r');
    this.byteLength = fs.fstatSync(this.fd).size;
  }

  readBytes(offset: number, length: number): Uint8Array {
    const buf = Buffer.allocUnsafe(length);
    let readTotal = 0;
    while (readTotal < length) {
      const n = fs.readSync(this.fd, buf, readTotal, length - readTotal, offset + readTotal);
      if (n <= 0) break;
      readTotal += n;
    }
    return new Uint8Array(buf.buffer, buf.byteOffset, readTotal);
  }
}

interface ModelFixtureSpec {
  manifest: ModelManifest;
  bundlePath: string;
  logitsPath: string;
  weightsPath: string;
  tokenizerPath: string;
  kvTolerance: number;
}

const BORIS2_FIXTURE_SPECS: ModelFixtureSpec[] = [
  {
    manifest: BORIS2_THINK_MANIFEST,
    bundlePath: 'public/fixtures/diagnostics-fixtures.json',
    logitsPath: 'public/fixtures/full-logits.bin',
    weightsPath: '.cache/boris2/model.safetensors',
    tokenizerPath: '.cache/boris2/tokenizer.json',
    kvTolerance: 5e-5,
  },
  {
    manifest: BORIS2_MANIFEST,
    bundlePath: 'public/fixtures/diagnostics-fixtures-boris-2.json',
    logitsPath: 'public/fixtures/full-logits-boris-2.bin',
    weightsPath: '.cache/boris2-base/model.safetensors',
    tokenizerPath: '.cache/boris2-base/tokenizer.json',
    kvTolerance: 5e-5,
  },
];

for (const spec of BORIS2_FIXTURE_SPECS) {
  test(`Gate G2: Boris2CpuEngine (${spec.manifest.displayName}) matches PyTorch FP32 reference across all ${spec.manifest.id} fixtures`, async () => {
    const bundle = JSON.parse(fs.readFileSync(spec.bundlePath, 'utf8')) as DiagnosticsBundle;
    const fullLogitsRaw = fs.readFileSync(spec.logitsPath);
    const fullLogitsF32 = new Float32Array(
      fullLogitsRaw.buffer,
      fullLogitsRaw.byteOffset,
      fullLogitsRaw.byteLength / 4
    );

    const tokJson = JSON.parse(fs.readFileSync(spec.tokenizerPath, 'utf8')) as TokenizerJson;
    const tok = new Boris2Tokenizer(tokJson);

    const engine = new Boris2CpuEngine(async () => {
      const sf = await SafetensorsFile.open(new NodeFileSource(spec.weightsPath));
      return { sf, tokenizer: tok };
    }, spec.manifest);

    const tLoad0 = performance.now();
    await engine.load(() => {});
    const loadMs = performance.now() - tLoad0;
    console.log(`[${spec.manifest.id}] CPU/WASM engine loaded in ${loadMs.toFixed(0)} ms`);

    const ctx = engine.getContext();
    const eosId = spec.manifest.architecture.eosTokenId;

    for (const p of bundle.prompts) {
      const actualIds = tok.encode(p.serialized_template);
      assert.deepEqual(actualIds, p.prompt_ids, `[${spec.manifest.id}] Tokenizer mismatch for ${p.id}`);

      let maxDiff = 0;
      let sumDiff = 0;
      let countDiff = 0;
      let top1Ok = 0;
      let totalPos = 0;

      const referenceStoppedEarly =
        p.generated_ids.includes(eosId) || p.generated_text !== p.clean_text;
      const genMaxNewTokens = referenceStoppedEarly
        ? p.generated_ids.length + 8
        : p.generated_ids.length;

      let fullMax: number | null = null;
      let gen;
      if (p.teacher_forced_ids.length <= 512) {
        const logitsAll = forwardTeacherForcedAll(ctx, p.teacher_forced_ids);
        totalPos = logitsAll.length;
        for (let pos = 0; pos < logitsAll.length; pos++) {
          const logits = logitsAll[pos];
          const refTop20 = p.teacher_forced_top20[pos];
          for (const [tid, refVal] of refTop20) {
            const d = Math.abs(logits[tid] - refVal);
            if (d > maxDiff) maxDiff = d;
            sumDiff += d;
            countDiff++;
          }
          let bestId = 0;
          let bestV = logits[0];
          for (let v = 1; v < logits.length; v++) {
            if (logits[v] > bestV) {
              bestV = logits[v];
              bestId = v;
            }
          }
          if (bestId === refTop20[0][0]) top1Ok++;
        }

        const uncachedLast = forwardUncachedLastLogits(ctx, p.prompt_ids);
        const cachedLast = logitsAll[p.prompt_ids.length - 1];
        let kvMax = 0;
        for (let v = 0; v < uncachedLast.length; v++) {
          const d = Math.abs(uncachedLast[v] - cachedLast[v]);
          if (d > kvMax) kvMax = d;
        }
        assert.ok(kvMax < spec.kvTolerance, `[${spec.manifest.id}] KV cache mismatch on ${p.id}: ${kvMax}`);
        assert.ok(maxDiff < 5e-4, `[${spec.manifest.id}] Teacher-forced maxDiff too high on ${p.id}: ${maxDiff}`);
        assert.equal(top1Ok, totalPos, `[${spec.manifest.id}] Top-1 agreement failed on ${p.id}: ${top1Ok}/${totalPos}`);

        if (p.full_logits) {
          const { steps, vocab_size, byte_offset } = p.full_logits;
          const floatStart = byte_offset / 4;
          const seq = [...p.prompt_ids, ...p.generated_ids.slice(0, steps)];
          const cache = createCpuKvCache(ctx.cfg, seq.length);
          if (p.prompt_ids.length > 1) {
            forwardPrefillBatch(ctx, cache, p.prompt_ids, p.prompt_ids.length - 1, false);
          }
          fullMax = 0;
          for (let s = 0; s < steps; s++) {
            const logits = forwardStepCached(ctx, cache, seq, p.prompt_ids.length - 1 + s, true);
            const refBase = floatStart + s * vocab_size;
            for (let v = 0; v < vocab_size; v++) {
              const d = Math.abs(logits[v] - fullLogitsF32[refBase + v]);
              if (d > fullMax) fullMax = d;
            }
          }
          assert.ok(fullMax < 5e-4, `[${spec.manifest.id}] Full-vocab logits maxDiff too high on ${p.id}: ${fullMax}`);
        }

        gen = await engine.generate(
          {
            promptIds: p.prompt_ids,
            maxNewTokens: genMaxNewTokens,
            doSample: false,
            temperature: 0,
            topP: 1,
            stopStrings: spec.manifest.stopStrings,
            eosTokenId: eosId,
          },
          () => {}
        );
      } else {
        const prefillCapture: { logits: Float32Array | null } = { logits: null };
        gen = await engine.generate(
          {
            promptIds: p.prompt_ids,
            maxNewTokens: genMaxNewTokens,
            doSample: false,
            temperature: 0,
            topP: 1,
            stopStrings: spec.manifest.stopStrings,
            eosTokenId: eosId,
          },
          () => {},
          (logits) => {
            prefillCapture.logits = new Float32Array(logits);
          }
        );
        const lastLogits = prefillCapture.logits;
        assert.ok(lastLogits, `[${spec.manifest.id}] Missing prefill logits on ${p.id}`);
        totalPos = 1;
        const refTop20 = p.teacher_forced_top20[p.prompt_ids.length - 1];
        for (const [tid, refVal] of refTop20) {
          const d = Math.abs(lastLogits[tid] - refVal);
          if (d > maxDiff) maxDiff = d;
          sumDiff += d;
          countDiff++;
        }
        let bestId = 0;
        let bestV = lastLogits[0];
        for (let v = 1; v < lastLogits.length; v++) {
          if (lastLogits[v] > bestV) {
            bestV = lastLogits[v];
            bestId = v;
          }
        }
        if (bestId === refTop20[0][0]) top1Ok = 1;
        assert.ok(maxDiff < 5e-4, `[${spec.manifest.id}] Teacher-forced maxDiff too high on ${p.id}: ${maxDiff}`);
        assert.equal(top1Ok, totalPos, `[${spec.manifest.id}] Top-1 agreement failed on ${p.id}: ${top1Ok}/${totalPos}`);
      }

      const meanDiff = sumDiff / countDiff;
      assert.deepEqual(
        gen.generatedIds,
        p.generated_ids,
        `[${spec.manifest.id}] Greedy generation diverged on ${p.id}`
      );

      console.log(
        `[PASS ${spec.manifest.id}] ${p.id}: tf_max=${maxDiff.toExponential(2)} tf_mean=${meanDiff.toExponential(2)} full_max=${fullMax !== null ? fullMax.toExponential(2) : 'n/a'} greedy=${gen.generatedIds.length}/${p.generated_ids.length} tok (${gen.tokensPerSec.toFixed(1)} tok/s)`
      );
    }

    // Context limit & abort checks
    const acc = bundle.prompts[0];
    const lenRes = await engine.generate(
      {
        promptIds: acc.prompt_ids,
        maxNewTokens: 5,
        doSample: false,
        temperature: 0,
        topP: 1,
        stopStrings: spec.manifest.stopStrings,
        eosTokenId: eosId,
      },
      () => {}
    );
    assert.equal(lenRes.finishReason, 'length');
    assert.equal(lenRes.generatedTokens, 5);

    let aborted = false;
    const abortRes = await engine.generate(
      {
        promptIds: acc.prompt_ids,
        maxNewTokens: 50,
        doSample: false,
        temperature: 0,
        topP: 1,
        stopStrings: spec.manifest.stopStrings,
        eosTokenId: eosId,
      },
      (ev) => {
        if (ev.generatedCount >= 2 && !aborted) {
          aborted = true;
          engine.abort();
        }
      }
    );
    assert.equal(abortRes.finishReason, 'abort');
    assert.ok(abortRes.generatedTokens < 10);
    console.log(`[PASS ${spec.manifest.id}] stop/length/abort checks passed!`);
  });
}

test('Gate G2: KlmCpuEngine (KLM 1.6 Hybrid GDN-2 + GQA) matches PyTorch FP32 reference across all klm-1.6 fixtures', async () => {
  const bundle = JSON.parse(
    fs.readFileSync('public/fixtures/diagnostics-fixtures-klm-1.6.json', 'utf8')
  ) as DiagnosticsBundle;
  const fullLogitsRaw = fs.readFileSync('public/fixtures/full-logits-klm-1.6.bin');
  const fullLogitsF32 = new Float32Array(
    fullLogitsRaw.buffer,
    fullLogitsRaw.byteOffset,
    fullLogitsRaw.byteLength / 4
  );

  const tokJson = JSON.parse(fs.readFileSync('.cache/klm-1.6/tokenizer.json', 'utf8')) as TokenizerJson;
  const tok = new Boris2Tokenizer(tokJson);

  const engine = new KlmCpuEngine(async () => {
    const sf = await SafetensorsFile.open(new NodeFileSource('.cache/klm-1.6/model.safetensors'));
    return { sf, tokenizer: tok };
  }, KLM_1_6_MANIFEST);

  const tLoad0 = performance.now();
  await engine.load(() => {});
  const loadMs = performance.now() - tLoad0;
  console.log(`[klm-1.6] CPU/WASM engine loaded in ${loadMs.toFixed(0)} ms`);

  const ctx = engine.getContext();
  const eosId = KLM_1_6_MANIFEST.architecture.eosTokenId;
  const suppressTokenIds = bundle.suppress_token_ids ?? KLM_1_6_MANIFEST.suppressedTokenIds;

  for (const p of bundle.prompts) {
    const actualIds = tok.encode(p.serialized_template);
    assert.deepEqual(actualIds, p.prompt_ids, `[klm-1.6] Tokenizer mismatch for ${p.id}`);

    let maxDiff = 0;
    let sumDiff = 0;
    let countDiff = 0;
    let top1Ok = 0;
    let totalPos = 0;
    let fullMax: number | null = null;
    let gen;
    const referenceStoppedEarly =
      p.generated_ids.includes(eosId) || p.generated_text !== p.clean_text;
    const genMaxNewTokens = referenceStoppedEarly
      ? p.generated_ids.length + 8
      : p.generated_ids.length;

    if (p.teacher_forced_ids.length <= 512) {
      const logitsAll = forwardKlmTeacherForcedAll(ctx, p.teacher_forced_ids);
      totalPos = logitsAll.length;
      for (let pos = 0; pos < logitsAll.length; pos++) {
        const logits = logitsAll[pos];
        const refTop20 = p.teacher_forced_top20[pos];
        for (const [tid, refVal] of refTop20) {
          const d = Math.abs(logits[tid] - refVal);
          if (d > maxDiff) maxDiff = d;
          sumDiff += d;
          countDiff++;
        }
        let bestId = 0;
        let bestV = logits[0];
        for (let v = 1; v < logits.length; v++) {
          if (logits[v] > bestV) {
            bestV = logits[v];
            bestId = v;
          }
        }
        if (bestId === refTop20[0][0]) top1Ok++;
      }

      const uncachedLast = forwardKlmUncachedLastLogits(ctx, p.prompt_ids);
      const cachedLast = logitsAll[p.prompt_ids.length - 1];
      let kvMax = 0;
      for (let v = 0; v < uncachedLast.length; v++) {
        const d = Math.abs(uncachedLast[v] - cachedLast[v]);
        if (d > kvMax) kvMax = d;
      }
      assert.ok(kvMax < 1e-4, `[klm-1.6] GDN/KV cache mismatch on ${p.id}: ${kvMax}`);
      assert.ok(maxDiff < 5e-4, `[klm-1.6] Teacher-forced maxDiff too high on ${p.id}: ${maxDiff}`);
      assert.equal(top1Ok, totalPos, `[klm-1.6] Top-1 agreement failed on ${p.id}: ${top1Ok}/${totalPos}`);

      if (p.full_logits) {
        const { steps, vocab_size, byte_offset } = p.full_logits;
        const floatStart = byte_offset / 4;
        const seq = [...p.prompt_ids, ...p.generated_ids.slice(0, steps)];
        const cache = createKlmCpuCache(ctx.cfg, seq.length);
        if (p.prompt_ids.length > 1) {
          forwardKlmPrefillBatch(ctx, cache, p.prompt_ids, p.prompt_ids.length - 1, false);
        }
        fullMax = 0;
        for (let s = 0; s < steps; s++) {
          const logits = forwardKlmStepCached(ctx, cache, seq, p.prompt_ids.length - 1 + s, true);
          const refBase = floatStart + s * vocab_size;
          for (let v = 0; v < vocab_size; v++) {
            const d = Math.abs(logits[v] - fullLogitsF32[refBase + v]);
            if (d > fullMax) fullMax = d;
          }
        }
        assert.ok(fullMax < 5e-4, `[klm-1.6] Full-vocab logits maxDiff too high on ${p.id}: ${fullMax}`);
      }

      gen = await engine.generate(
        {
          promptIds: p.prompt_ids,
          maxNewTokens: genMaxNewTokens,
          doSample: false,
          temperature: 0,
          topP: 1,
          stopStrings: KLM_1_6_MANIFEST.stopStrings,
          eosTokenId: eosId,
          suppressTokenIds,
        },
        () => {}
      );
    } else {
      const prefillCapture: { logits: Float32Array | null } = { logits: null };
      gen = await engine.generate(
        {
          promptIds: p.prompt_ids,
          maxNewTokens: genMaxNewTokens,
          doSample: false,
          temperature: 0,
          topP: 1,
          stopStrings: KLM_1_6_MANIFEST.stopStrings,
          eosTokenId: eosId,
          suppressTokenIds,
        },
        () => {},
        (logits) => {
          prefillCapture.logits = new Float32Array(logits);
        }
      );
      const lastLogits = prefillCapture.logits;
      assert.ok(lastLogits, `[klm-1.6] Missing prefill logits on ${p.id}`);
      totalPos = 1;
      const refTop20 = p.teacher_forced_top20[p.prompt_ids.length - 1];
      for (const [tid, refVal] of refTop20) {
        const d = Math.abs(lastLogits[tid] - refVal);
        if (d > maxDiff) maxDiff = d;
        sumDiff += d;
        countDiff++;
      }
      let bestId = 0;
      let bestV = lastLogits[0];
      for (let v = 1; v < lastLogits.length; v++) {
        if (lastLogits[v] > bestV) {
          bestV = lastLogits[v];
          bestId = v;
        }
      }
      if (bestId === refTop20[0][0]) top1Ok = 1;
      assert.ok(maxDiff < 5e-4, `[klm-1.6] Teacher-forced maxDiff too high on ${p.id}: ${maxDiff}`);
      assert.equal(top1Ok, totalPos, `[klm-1.6] Top-1 agreement failed on ${p.id}: ${top1Ok}/${totalPos}`);
    }

    const meanDiff = sumDiff / countDiff;
    assert.deepEqual(
      gen.generatedIds,
      p.generated_ids,
      `[klm-1.6] Greedy generation diverged on ${p.id}`
    );

    console.log(
      `[PASS klm-1.6] ${p.id}: tf_max=${maxDiff.toExponential(2)} tf_mean=${meanDiff.toExponential(2)} full_max=${fullMax !== null ? fullMax.toExponential(2) : 'n/a'} greedy=${gen.generatedIds.length}/${p.generated_ids.length} tok (${gen.tokensPerSec.toFixed(1)} tok/s)`
    );
  }

  // Length limit & abort checks on KLM 1.6
  const acc = bundle.prompts[0];
  const lenRes = await engine.generate(
    {
      promptIds: acc.prompt_ids,
      maxNewTokens: 5,
      doSample: false,
      temperature: 0,
      topP: 1,
      stopStrings: KLM_1_6_MANIFEST.stopStrings,
      eosTokenId: eosId,
      suppressTokenIds,
    },
    () => {}
  );
  assert.equal(lenRes.finishReason, 'length');
  assert.equal(lenRes.generatedTokens, 5);

  let aborted = false;
  const abortRes = await engine.generate(
    {
      promptIds: acc.prompt_ids,
      maxNewTokens: 40,
      doSample: false,
      temperature: 0,
      topP: 1,
      stopStrings: KLM_1_6_MANIFEST.stopStrings,
      eosTokenId: eosId,
      suppressTokenIds,
    },
    (ev) => {
      if (ev.generatedCount >= 2 && !aborted) {
        aborted = true;
        engine.abort();
      }
    }
  );
  assert.equal(abortRes.finishReason, 'abort');
  assert.ok(abortRes.generatedTokens < 10);
  console.log(`[PASS klm-1.6] stop/length/abort checks passed!`);
});

