/**
 * Exact ByteLevel BPE Tokenizer matching Hugging Face tokenizers (tokenizer.json)
 * for Boris-2-Think, Boris-2, and KLM-1.6.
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

export interface PreTokenizerSpec {
  type: string;
  pattern?: { Regex?: string; String?: string };
  pretokenizers?: PreTokenizerSpec[];
}

export interface TokenizerJson {
  version?: string;
  added_tokens?: AddedTokenSpec[];
  pre_tokenizer?: PreTokenizerSpec | null;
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

// Default GPT-2 / Boris-2 ByteLevel pre-tokenization regex.
const GPT2_SPLIT_RE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

/**
 * Convert Rust/Python `(?i:...)` inline case-insensitive groups into ES-compatible
 * non-capturing groups so the compiled RegExp runs across all browsers & Node 20+.
 */
export function compilePreTokenizerRegex(pattern: string): RegExp {
  let out = '';
  let i = 0;
  while (i < pattern.length) {
    if (pattern.startsWith('(?i:', i)) {
      i += 4;
      let depth = 1;
      let inClass = false;
      let inner = '';
      while (i < pattern.length && depth > 0) {
        const ch = pattern[i];
        if (ch === '\\' && i + 1 < pattern.length) {
          inner += ch + pattern[i + 1];
          i += 2;
          continue;
        }
        if (ch === '[' && !inClass) {
          inClass = true;
          inner += ch;
          i++;
          continue;
        }
        if (ch === ']' && inClass) {
          inClass = false;
          inner += ch;
          i++;
          continue;
        }
        if (!inClass) {
          if (ch === '(') depth++;
          else if (ch === ')') {
            depth--;
            if (depth === 0) {
              i++;
              break;
            }
          }
        }
        if (!inClass && ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'))) {
          inner += `[${ch.toLowerCase()}${ch.toUpperCase()}]`;
        } else {
          inner += ch;
        }
        i++;
      }
      out += `(?:${inner})`;
    } else {
      out += pattern[i];
      i++;
    }
  }
  return new RegExp(out, 'gu');
}

function extractSplitRegex(preTokenizer?: PreTokenizerSpec | null): RegExp {
  if (!preTokenizer) return new RegExp(GPT2_SPLIT_RE.source, 'gu');
  if (preTokenizer.type === 'Split' && preTokenizer.pattern?.Regex) {
    return compilePreTokenizerRegex(preTokenizer.pattern.Regex);
  }
  if (preTokenizer.type === 'Sequence' && Array.isArray(preTokenizer.pretokenizers)) {
    for (const sub of preTokenizer.pretokenizers) {
      if (sub.type === 'Split' && sub.pattern?.Regex) {
        return compilePreTokenizerRegex(sub.pattern.Regex);
      }
    }
  }
  return new RegExp(GPT2_SPLIT_RE.source, 'gu');
}

export class Boris2Tokenizer {
  private readonly vocab: Map<string, number>;
  private readonly idToToken: string[];
  private readonly mergeRanks: Map<string, Map<string, number>>;
  private readonly addedTokens: AddedTokenSpec[];
  private readonly addedTokenMap: Map<string, AddedTokenSpec>;
  private readonly specialTokenIds: Set<number>;
  private readonly addedTokenRegex: RegExp | null;
  private readonly splitRegex: RegExp;
  private readonly bpeCache = new Map<string, string[]>();
  private readonly encoder = new TextEncoder();
  private readonly decoder = new TextDecoder('utf-8', { fatal: false });
  public readonly bosTokenId: number | null;
  public readonly eosTokenId: number;
  public readonly padTokenId: number;

  constructor(json: TokenizerJson) {
    if (json.model.type !== 'BPE') {
      throw new Error(`Unsupported tokenizer model type: ${json.model.type}`);
    }

    this.splitRegex = extractSplitRegex(json.pre_tokenizer);

    this.vocab = new Map<string, number>();
    let maxId = -1;
    for (const [tok, id] of Object.entries(json.model.vocab)) {
      this.vocab.set(tok, id);
      if (id > maxId) maxId = id;
    }

    this.addedTokens = [...(json.added_tokens ?? [])].sort(
      (a, b) => b.content.length - a.content.length
    );
    this.addedTokenMap = new Map<string, AddedTokenSpec>();
    this.specialTokenIds = new Set<number>();
    for (const at of this.addedTokens) {
      if (!this.vocab.has(at.content)) {
        this.vocab.set(at.content, at.id);
      }
      this.addedTokenMap.set(at.content, at);
      if (at.id > maxId) maxId = at.id;
      if (at.special) {
        this.specialTokenIds.add(at.id);
      }
    }

    this.idToToken = new Array<string>(maxId + 1).fill('');
    for (const [tok, id] of this.vocab.entries()) {
      this.idToToken[id] = tok;
    }

    this.eosTokenId =
      this.vocab.get('<eos>') ??
      this.vocab.get('<|endoftext|>') ??
      this.vocab.get('</s>') ??
      0;
    this.bosTokenId = this.vocab.get('<bos>') ?? this.vocab.get('<s>') ?? null;
    this.padTokenId = this.vocab.get('<pad>') ?? this.eosTokenId;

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
    this.splitRegex.lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = this.splitRegex.exec(text)) !== null) {
      const piece = match[0];
      if (!piece) {
        this.splitRegex.lastIndex++;
        continue;
      }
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

    let lastIdx = 0;
    this.addedTokenRegex.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = this.addedTokenRegex.exec(text)) !== null) {
      if (m.index > lastIdx) {
        this.encodeNormalSegment(text.slice(lastIdx, m.index), out);
      }
      const spec = this.addedTokenMap.get(m[0]);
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

  public createStreamingDecoder(options?: { skipSpecialTokens?: boolean }): {
    pushToken: (id: number) => string;
    flush: () => string;
  } {
    const skipSpecial = options?.skipSpecialTokens ?? false;
    let streamDecoder = new TextDecoder('utf-8', { fatal: false });
    const resetStream = () => {
      const tail = streamDecoder.decode(new Uint8Array(0), { stream: false });
      streamDecoder = new TextDecoder('utf-8', { fatal: false });
      return tail;
    };
    const byteScratch: number[] = [];

    return {
      pushToken: (id: number): string => {
        if (id < 0 || id >= this.idToToken.length) return '';
        if (this.specialTokenIds.has(id)) {
          if (skipSpecial) return '';
          return resetStream() + this.idToToken[id];
        }
        const tok = this.idToToken[id];
        let out = '';
        byteScratch.length = 0;
        for (let j = 0; j < tok.length; j++) {
          const b = CHAR_TO_BYTE.get(tok[j]);
          if (b !== undefined) {
            byteScratch.push(b);
          } else {
            if (byteScratch.length > 0) {
              out += streamDecoder.decode(new Uint8Array(byteScratch), { stream: true });
              byteScratch.length = 0;
            }
            out += resetStream();
            out += tok[j];
          }
        }
        if (byteScratch.length > 0) {
          out += streamDecoder.decode(new Uint8Array(byteScratch), { stream: true });
        }
        return out;
      },
      flush: (): string => resetStream(),
    };
  }

  public countTokens(text: string): number {
    return this.encode(text).length;
  }

  public get vocabSize(): number {
    return this.idToToken.length;
  }
}

export const BpeTokenizer = Boris2Tokenizer;
