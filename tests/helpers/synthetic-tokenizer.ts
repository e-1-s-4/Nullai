import { Boris2Tokenizer, type TokenizerJson } from '../../lib/inference/tokenizer';

function buildByteToChars(): string[] {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const out = new Array<string>(256);
  for (let i = 0; i < bs.length; i++) {
    out[bs[i]] = String.fromCharCode(cs[i]);
  }
  return out;
}

/**
 * Builds a complete, lossless ByteLevel BPE TokenizerJson fixture suitable for
 * deterministic offline unit testing without requiring downloaded model weights.
 */
export function createSyntheticTokenizerJson(): TokenizerJson {
  const vocab: Record<string, number> = {
    '<|endoftext|>': 0,
    '<|im_start|>': 1,
    '<|im_end|>': 2,
    '<think>': 3,
    '</think>': 4,
  };

  let nextId = 5;
  for (const ch of buildByteToChars()) {
    vocab[ch] = nextId++;
  }

  const merges: Array<[string, string]> = [
    ['t', 'h'],
    ['th', 'e'],
    ['Ġ', 'the'],
    ['H', 'e'],
    ['l', 'l'],
    ['He', 'll'],
    ['Hell', 'o'],
    ['w', 'o'],
    ['r', 'l'],
    ['wo', 'rl'],
    ['worl', 'd'],
    ['Ġ', 'world'],
    ['a', 'n'],
    ['an', 'd'],
    ['Ġ', 'and'],
    ['i', 'n'],
    ['Ġ', 'in'],
    ['Ġ', 'is'],
    ['F', 'in'],
    ['Fin', 'al'],
    ['a', 'l'],
    ['n', 's'],
    ['ans', 'w'],
    ['answ', 'er'],
  ];

  for (const [a, b] of merges) {
    const merged = a + b;
    if (!(merged in vocab)) {
      vocab[merged] = nextId++;
    }
  }

  return {
    version: '1.0',
    added_tokens: [
      { id: 0, content: '<|endoftext|>', single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
      { id: 1, content: '<|im_start|>', single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
      { id: 2, content: '<|im_end|>', single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
      { id: 3, content: '<think>', single_word: false, lstrip: false, rstrip: false, normalized: false, special: false },
      { id: 4, content: '</think>', single_word: false, lstrip: false, rstrip: false, normalized: false, special: false },
    ],
    model: {
      type: 'BPE',
      vocab,
      merges,
    },
  };
}

export function createSyntheticTokenizer(): Boris2Tokenizer {
  return new Boris2Tokenizer(createSyntheticTokenizerJson());
}
