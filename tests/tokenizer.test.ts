import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Boris2Tokenizer, type TokenizerJson } from '../lib/inference/tokenizer';
import { createSyntheticTokenizer } from './helpers/synthetic-tokenizer';

test('Boris2Tokenizer encodes and decodes ByteLevel BPE, contractions, UTF-8, and special tokens accurately', () => {
  const tok = createSyntheticTokenizer();
  assert.ok(tok.vocabSize >= 261);

  const samples = [
    '',
    'Hello world!',
    "I'm testing contractions: don't, they're, we've, it'll, you'd.",
    'Multi-byte UTF-8: café, naïve, 12345, ∑∞, 🚀✨',
    '<|im_start|>user\nHello world!<|im_end|>\n<|im_start|>assistant\n<think>\nthinking\n</think>\nFinal answer: 42<|endoftext|>',
  ];

  for (const s of samples) {
    const ids = tok.encode(s);
    const decoded = tok.decode(ids, { skipSpecialTokens: false });
    assert.equal(decoded, s, `Round-trip failed for ${JSON.stringify(s)}`);
    assert.equal(tok.countTokens(s), ids.length);
  }

  // Verify BPE merge rank actually compressed "Hello world" to fewer tokens than raw bytes (11 bytes)
  const helloIds = tok.encode('Hello world');
  assert.ok(helloIds.length < 5, `Expected BPE merges to compress "Hello world", got ${helloIds.length} tokens`);

  // Verify skipSpecialTokens strips <|im_start|>, <|im_end|>, <|endoftext|> while keeping <think> (non-special)
  const chatIds = tok.encode('<|im_start|>user\nHi<|im_end|><think>x</think><|endoftext|>');
  assert.equal(
    tok.decode(chatIds, { skipSpecialTokens: true }),
    'user\nHi<think>x</think>'
  );
  assert.equal(
    tok.decode(chatIds, { skipSpecialTokens: false }),
    '<|im_start|>user\nHi<|im_end|><think>x</think><|endoftext|>'
  );
});

test('Boris2Tokenizer matches Hugging Face AutoTokenizer on all 225+ parity cases when cached', (t) => {
  if (!fs.existsSync('.cache/boris2/tokenizer.json')) {
    t.skip('Cached Hugging Face tokenizer not downloaded (.cache/boris2/tokenizer.json absent)');
    return;
  }

  const tokJson = JSON.parse(
    fs.readFileSync('.cache/boris2/tokenizer.json', 'utf8')
  ) as TokenizerJson;
  const fixture = JSON.parse(
    fs.readFileSync('fixtures/tokenizer-parity.json', 'utf8')
  ) as {
    count: number;
    cases: Array<{ text: string; ids: number[]; decoded: string }>;
  };

  assert.ok(fixture.cases.length >= 220, `Expected >=220 cases, got ${fixture.cases.length}`);
  const tok = new Boris2Tokenizer(tokJson);

  for (let i = 0; i < fixture.cases.length; i++) {
    const c = fixture.cases[i];
    const ids = tok.encode(c.text);
    assert.deepEqual(
      ids,
      c.ids,
      `Encode mismatch on case #${i}: ${JSON.stringify(c.text)}`
    );
    const decoded = tok.decode(ids, { skipSpecialTokens: false });
    assert.equal(
      decoded,
      c.decoded,
      `Decode mismatch on case #${i}: ${JSON.stringify(c.text)}`
    );
  }
});
