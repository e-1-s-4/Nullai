/**
 * Exact ByteLevel BPE Tokenizer matching Hugging Face tokenizers (tokenizer.json)
 * for opencerebral/Boris-2-Think.
 */

export interface AddedTokenSpec {
  id: number;
  content: string;
  single_word: boolean;
  lstrip: boolean;
  rstrip: boolean;
  normalized: boolean;
  special: boolean;
}

export interface TokenizerJson {
  version?: string;
  added_tokens?: AddedTokenSpec[];
  model: {
    type: string;
    vocab: Record<string, number>;
    merges: Array<[string, string] | string>;
  };
}

function buildByteToUnicode(): { byteToChar: string[]; charToByte: Map<string, number> } {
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

  const byteToChar = new Array<string>(256);
  const charToByte = new Map<string, number>();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const { byteToChar: BYTE_TO_CHAR, charToByte: CHAR_TO_BYTE } = buildByteToUnicode();

// GPT-2 ByteLevel pre-tokenization regex.
const GPT2_SPLIT_RE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

export class Boris2Tokenizer {
  private readonly vocab: Map<string, number>;
  private readonly idToToken: string[];
  private readonly mergeRanks: Map<string, Map<string, number>>;
  private readonly addedTokens: AddedTokenSpec[];
  private readonly specialTokenIds: Set<number>;
  private readonly addedTokenRegex: RegExp | null;
  private readonly bpeCache = new Map<string, string[]>();
  private readonly encoder = new TextEncoder();
  private readonly decoder = new TextDecoder('utf-8', { fatal: false });
  public readonly eosTokenId = 0;
  public readonly padTokenId = 0;

  constructor(json: TokenizerJson) {
    if (json.model.type !== 'BPE') {
      throw new Error(`Unsupported tokenizer model type: ${json.model.type}`);
    }

    this.vocab = new Map<string, number>();
    let maxId = -1;
    for (const [tok, id] of Object.entries(json.model.vocab)) {
      this.vocab.set(tok, id);
      if (id > maxId) maxId = id;
    }

    this.addedTokens = [...(json.added_tokens ?? [])].sort(
      (a, b) => b.content.length - a.content.length
    );
    this.specialTokenIds = new Set<number>();
    for (const at of this.addedTokens) {
      if (!this.vocab.has(at.content)) {
        this.vocab.set(at.content, at.id);
      }
      if (at.id > maxId) maxId = at.id;
      if (at.special) {
        this.specialTokenIds.add(at.id);
      }
    }

    this.idToToken = new Array<string>(maxId + 1).fill('');
    for (const [tok, id] of this.vocab.entries()) {
      this.idToToken[id] = tok;
    }

    this.mergeRanks = new Map();
    const merges = json.model.merges;
    for (let rank = 0; rank < merges.length; rank++) {
      const m = merges[rank];
      const [a, b] = Array.isArray(m) ? m : (m.split(' ') as [string, string]);
      let inner = this.mergeRanks.get(a);
      if (!inner) {
        inner = new Map();
        this.mergeRanks.set(a, inner);
      }
      inner.set(b, rank);
    }

    if (this.addedTokens.length > 0) {
      const escaped = this.addedTokens.map((t) =>
        t.content.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
      );
      this.addedTokenRegex = new RegExp(`(${escaped.join('|')})`, 'g');
    } else {
      this.addedTokenRegex = null;
    }
  }

  private getRank(a: string, b: string): number {
    return this.mergeRanks.get(a)?.get(b) ?? Infinity;
  }

  private bpe(token: string): string[] {
    const cached = this.bpeCache.get(token);
    if (cached) return cached;

    if (token.length <= 1) {
      const res = token.length === 0 ? [] : [token];
      return res;
    }

    let word = Array.from(token);
    while (word.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < word.length - 1; i++) {
        const r = this.getRank(word[i], word[i + 1]);
        if (r < bestRank) {
          bestRank = r;
          bestIdx = i;
        }
      }
      if (bestIdx === -1 || bestRank === Infinity) break;

      const merged = word[bestIdx] + word[bestIdx + 1];
      const next: string[] = [];
      for (let i = 0; i < word.length; i++) {
        if (i === bestIdx) {
          next.push(merged);
          i++;
        } else {
          next.push(word[i]);
        }
      }
      word = next;
    }

    if (this.bpeCache.size < 50_000) {
      this.bpeCache.set(token, word);
    }
    return word;
  }

  private encodeNormalSegment(text: string, out: number[]): void {
    if (!text) return;
    GPT2_SPLIT_RE.lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = GPT2_SPLIT_RE.exec(text)) !== null) {
      const piece = match[0];
      const bytes = this.encoder.encode(piece);
      let byteEncoded = '';
      for (let i = 0; i < bytes.length; i++) {
        byteEncoded += BYTE_TO_CHAR[bytes[i]];
      }
      const bpeTokens = this.bpe(byteEncoded);
      for (const tok of bpeTokens) {
        const id = this.vocab.get(tok);
        if (id !== undefined) {
          out.push(id);
        } else {
          // Byte-level fallback if ever needed
          for (const ch of tok) {
            const cid = this.vocab.get(ch);
            if (cid !== undefined) out.push(cid);
          }
        }
      }
    }
  }

  public encode(text: string): number[] {
    if (!text) return [];
    const out: number[] = [];
    if (!this.addedTokenRegex) {
      this.encodeNormalSegment(text, out);
      return out;
    }

    const addedMap = new Map<string, AddedTokenSpec>();
    for (const at of this.addedTokens) addedMap.set(at.content, at);

    let lastIdx = 0;
    this.addedTokenRegex.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = this.addedTokenRegex.exec(text)) !== null) {
      if (m.index > lastIdx) {
        this.encodeNormalSegment(text.slice(lastIdx, m.index), out);
      }
      const spec = addedMap.get(m[0]);
      if (spec) {
        out.push(spec.id);
      }
      lastIdx = m.index + m[0].length;
    }
    if (lastIdx < text.length) {
      this.encodeNormalSegment(text.slice(lastIdx), out);
    }
    return out;
  }

  public decode(ids: ArrayLike<number>, options?: { skipSpecialTokens?: boolean }): string {
    const skipSpecial = options?.skipSpecialTokens ?? false;
    const parts: string[] = [];
    const byteBuf: number[] = [];

    const flushBytes = () => {
      if (byteBuf.length > 0) {
        parts.push(this.decoder.decode(new Uint8Array(byteBuf)));
        byteBuf.length = 0;
      }
    };

    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      if (id < 0 || id >= this.idToToken.length) continue;
      if (this.specialTokenIds.has(id)) {
        if (!skipSpecial) {
          flushBytes();
          parts.push(this.idToToken[id]);
        }
        continue;
      }
      const tok = this.idToToken[id];
      for (let j = 0; j < tok.length; j++) {
        const b = CHAR_TO_BYTE.get(tok[j]);
        if (b !== undefined) {
          byteBuf.push(b);
        } else {
          flushBytes();
          parts.push(tok[j]);
        }
      }
    }
    flushBytes();
    return parts.join('');
  }

  public countTokens(text: string): number {
    return this.encode(text).length;
  }

  public get vocabSize(): number {
    return this.idToToken.length;
  }
}
