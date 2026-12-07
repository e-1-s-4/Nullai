/**
 * Preprocess model Markdown output so LaTeX delimiters (\( ... \), \[ ... \],
 * standalone \begin{...}...\end{...} blocks, and bare \boxed{...}) normalize
 * cleanly into remark-math ($...$ / $$...$$), while protecting fenced/inline code
 * (including unclosed streaming code fences) and currency amounts ($5, $5-$10,
 * $5.00 + $3.00).
 */

const BLOCK_ENV_RE =
  /\\begin\{(equation\*?|align\*?|aligned|gather\*?|multline\*?|split|pmatrix|bmatrix|vmatrix|Vmatrix|Bmatrix|matrix|smallmatrix|cases|array|dcases)\}([\s\S]*?)\\end\{\1\}/g;

const STANDALONE_MATH_CMD_MATH_OP_RE =
  /^\s*\d[\d.,]*\s*(?:[+\-*/=^<>±×÷]|\\times|\\div|\\cdot)\s*[\da-zA-Z(\\]/;

function wrapBareBoxed(src: string): string {
  let out = '';
  let i = 0;
  while (i < src.length) {
    const at = src.indexOf('\\boxed{', i);
    if (at === -1) {
      out += src.slice(i);
      break;
    }
    let depth = 0;
    let j = at + 6;
    for (; j < src.length; j++) {
      if (src[j] === '{' && src[j - 1] !== '\\') depth++;
      else if (src[j] === '}' && src[j - 1] !== '\\') {
        depth--;
        if (depth === 0) break;
      }
    }
    if (depth !== 0) {
      out += src.slice(i, at + 7);
      i = at + 7;
      continue;
    }
    const before = at > 0 ? src[at - 1] : '';
    const after = j + 1 < src.length ? src[j + 1] : '';
    const wrapped = before === '$' || after === '$';
    out += src.slice(i, at) + (wrapped ? src.slice(at, j + 1) : `$${src.slice(at, j + 1)}$`);
    i = j + 1;
  }
  return out;
}

/**
 * Extract fenced code blocks (closed or unclosed-to-EOF during streaming) and
 * variable-length inline backtick spans without mangling `$` inside code.
 */
function protectCodeRegions(
  text: string,
  holdCode: (raw: string) => string
): string {
  let out = '';
  let i = 0;
  const n = text.length;

  while (i < n) {
    const atLineStart = i === 0 || text[i - 1] === '\n';
    if (atLineStart) {
      // Check optional up to 3 spaces indentation before ``` or ~~~
      let indent = i;
      while (indent < n && indent - i < 3 && text[indent] === ' ') indent++;
      const fenceChar = text[indent];
      if (fenceChar === '`' || fenceChar === '~') {
        let fenceLen = 0;
        while (indent + fenceLen < n && text[indent + fenceLen] === fenceChar) {
          fenceLen++;
        }
        if (fenceLen >= 3) {
          const infoEnd = text.indexOf('\n', indent + fenceLen);
          // Backtick info strings cannot contain backticks
          const infoStr = infoEnd === -1 ? text.slice(indent + fenceLen) : text.slice(indent + fenceLen, infoEnd);
          if (fenceChar !== '`' || !infoStr.includes('`')) {
            if (infoEnd === -1) {
              // Unclosed streaming fence extending to EOF
              out += holdCode(text.slice(i));
              return out;
            }
            // Scan line-by-line for closing fence of >= fenceLen chars
            let lineStart = infoEnd + 1;
            let closedEnd = -1;
            while (lineStart < n) {
              const nl = text.indexOf('\n', lineStart);
              const lineEnd = nl === -1 ? n : nl;
              const line = text.slice(lineStart, lineEnd);
              const trimmed = line.replace(/^ {0,3}/, '');
              if (trimmed.startsWith(fenceChar.repeat(fenceLen))) {
                const rest = trimmed.slice(fenceLen);
                if (new RegExp(`^${fenceChar}*[ \\t]*$`).test(rest)) {
                  closedEnd = lineEnd;
                  break;
                }
              }
              if (nl === -1) break;
              lineStart = nl + 1;
            }
            const endIdx = closedEnd !== -1 ? closedEnd : n;
            out += holdCode(text.slice(i, endIdx));
            i = endIdx;
            continue;
          }
        }
      }
    }

    // Inline code spans with 1 or more backticks (never escaping `\``)
    if (text[i] === '`' && (i === 0 || text[i - 1] !== '\\')) {
      let tickLen = 0;
      while (i + tickLen < n && text[i + tickLen] === '`') tickLen++;
      let searchFrom = i + tickLen;
      let closeStart = -1;
      while (searchFrom < n) {
        const next = text.indexOf('`', searchFrom);
        if (next === -1) break;
        let run = 0;
        while (next + run < n && text[next + run] === '`') run++;
        if (run === tickLen) {
          closeStart = next;
          break;
        }
        searchFrom = next + run;
      }
      if (closeStart !== -1) {
        const spanEnd = closeStart + tickLen;
        out += holdCode(text.slice(i, spanEnd));
        i = spanEnd;
        continue;
      }
      out += text.slice(i, i + tickLen);
      i += tickLen;
      continue;
    }

    out += text[i];
    i++;
  }

  return out;
}

function normalizeInlineMathDelimiters(raw: string): string {
  // \( ... \) -> $...$ (remark-math requires no outer spaces inside $...$)
  const inner = raw.slice(2, -2).trim();
  if (!inner) return raw;
  return `$${inner}$`;
}

function normalizeDisplayMathDelimiters(raw: string): string {
  const inner = raw.slice(2, -2).trim();
  if (!inner) return raw;
  return `\n\n$$\n${inner}\n$$\n\n`;
}

export function preprocessMathMarkdown(text: string): string {
  if (!text) return '';
  const codes: string[] = [];
  const holdCode = (raw: string) => `\uE002${codes.push(raw) - 1}\uE003`;
  let src = protectCodeRegions(text, holdCode);

  const mathSpans: string[] = [];
  const holdMath = (raw: string) => `\uE000${mathSpans.push(raw) - 1}\uE001`;

  // 1. Protect explicit $$...$$ display math first
  src = src.replace(/(?<!\\)\$\$([\s\S]+?)(?<!\\)\$\$/g, (m) => holdMath(m));

  // 2. Normalize \[ ... \] display math and \( ... \) inline math
  src = src.replace(/(?<!\\)\\\[([\s\S]+?)(?<!\\)\\\]/g, (m) =>
    holdMath(normalizeDisplayMathDelimiters(m))
  );
  src = src.replace(/(?<!\\)\\\(([\s\S]+?)(?<!\\)\\\)/g, (m) =>
    holdMath(normalizeInlineMathDelimiters(m))
  );

  // 3. Wrap standalone LaTeX math environments not already enclosed in math delimiters
  src = src.replace(BLOCK_ENV_RE, (m) => holdMath(`\n\n$$\n${m.trim()}\n$$\n\n`));

  // 4. Wrap bare \boxed{...} outside existing math spans
  src = wrapBareBoxed(src);

  // 5. Protect valid $...$ inline math and escape standalone currency $ signs
  let out = '';
  let last = 0;
  for (let i = 0; i < src.length; i++) {
    if (src[i] !== '$' || (i > 0 && src[i - 1] === '\\')) continue;

    let close = -1;
    for (let j = i + 1; j < src.length; j++) {
      if (src[j] === '\n') break;
      if (src[j] === '$' && src[j - 1] !== '\\') {
        close = j;
        break;
      }
    }

    const inner = close !== -1 ? src.slice(i + 1, close) : '';
    const charAfterClose = close !== -1 && close + 1 < src.length ? src[close + 1] : '';
    const startsDigit = /\d/.test(src[i + 1] || '');
    const endsDigit = /\d/.test(src[close - 1] || '');

    // If closing `$` is immediately followed by a digit (e.g. `$5-$10`, `$5.00 + $3.00`
    // where `$3.00` starts a second currency value), the outer pair is currency, not math!
    const nextLooksLikeSecondCurrency =
      close !== -1 && /\d/.test(charAfterClose);

    const hasRealTexOrMath =
      inner.length > 0 &&
      !nextLooksLikeSecondCurrency &&
      (/[\\^_{}=<>±×÷|]/.test(inner) ||
        STANDALONE_MATH_CMD_MATH_OP_RE.test(inner) ||
        (/^[\d\s.,+\-*/()a-zA-Z]+$/.test(inner) &&
          !/^\s*[\d.,]+\s*[-+]?\s*$/.test(inner) &&
          !endsDigit &&
          /[a-zA-Z]/.test(inner)));

    const looksMoneyProse =
      /\b(?:and|to|or|for|per|from|at|in|of|the|is|are|was|were|usd|eur|gbp|each|total|cost|price|fee|tax|discount)\b/i.test(
        inner
      );

    if (startsDigit && (!hasRealTexOrMath || looksMoneyProse)) {
      out += `${src.slice(last, i)}\\$`;
      last = i + 1;
      continue;
    }

    if (
      close !== -1 &&
      !nextLooksLikeSecondCurrency &&
      inner.trim().length > 0 &&
      !/^\s|\s$/.test(inner)
    ) {
      out += src.slice(last, i) + holdMath(src.slice(i, close + 1));
      i = close;
      last = i + 1;
    }
  }
  out += src.slice(last);
  out = out.replace(/\uE000(\d+)\uE001/g, (_, idx) => mathSpans[Number(idx)]);
  out = out.replace(/\uE002(\d+)\uE003/g, (_, idx) => codes[Number(idx)]);
  return out;
}
