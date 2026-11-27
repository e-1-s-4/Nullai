import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Boris2Tokenizer, type TokenizerJson } from '../lib/inference/tokenizer';

test('Boris2Tokenizer matches Hugging Face AutoTokenizer on all 225+ parity cases', () => {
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
