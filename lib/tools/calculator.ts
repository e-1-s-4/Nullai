/**
 * Safe mathematical expression evaluator (TypeScript port of KLM-1.6-Chat klm_calc.py).
 * Uses BigInt exact rationals for integer/decimal operations (supporting factorial up to 1000,
 * exact comb/perm/gcd/lcm, and bit-length bounded exact powers), with IEEE float fallback for
 * trig and transcendental functions.
 */

export const CALC_TOOL_DEF = {
  name: 'calculator',
  description:
    'Evaluate an arithmetic expression. Supports + - * / // % ** ^ and parentheses, sqrt, cbrt, round, floor, ceil, ln, log, log2, log10, sin/cos/tan in degrees, factorial, comb, perm, gcd, lcm.',
  parameters: {
    expression: 'the expression to evaluate, e.g. (1250 - 200) * 0.18',
  },
} as const;

const MAX_CHARS = 300;
const MAX_BITS = 990;
const TEN_POW_30 = 10n ** 30n;
const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;

type CalcVal = { kind: 'frac'; num: bigint; den: bigint } | { kind: 'float'; val: number };

function bigAbs(n: bigint): bigint {
  return n < 0n ? -n : n;
}

function bigGcd(a: bigint, b: bigint): bigint {
  let x = bigAbs(a);
  let y = bigAbs(b);
  while (y !== 0n) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

function bitLength(n: bigint): number {
  const abs = bigAbs(n);
  if (abs === 0n) return 0;
  return abs.toString(2).length;
}

function makeFrac(num: bigint, den = 1n): CalcVal {
  if (den === 0n) throw new Error('division by zero');
  if (den < 0n) {
    num = -num;
    den = -den;
  }
  if (num === 0n) return { kind: 'frac', num: 0n, den: 1n };
  const g = bigGcd(num, den);
  const rn = num / g;
  const rd = den / g;
  if (Math.max(bitLength(rn), bitLength(rd)) > MAX_BITS) {
    throw new Error('number too large');
  }
  return { kind: 'frac', num: rn, den: rd };
}

function makeFloat(val: number): CalcVal {
  if (!Number.isFinite(val)) throw new Error('the result is not a finite number');
  return { kind: 'float', val };
}

function toFloat(v: CalcVal): number {
  if (v.kind === 'float') return v.val;
  if (v.den === 1n) {
    const num = Number(v.num);
    if (!Number.isFinite(num)) throw new Error('number too large');
    return num;
  }
  // High-precision scaled ratio conversion to avoid overflow when both num and den are large
  const numStr = v.num.toString();
  const denStr = v.den.toString();
  if (numStr.length < 300 && denStr.length < 300) {
    return Number(v.num) / Number(v.den);
  }
  const scale = 10n ** 18n;
  const scaled = (v.num * scale) / v.den;
  return Number(scaled) / 1e18;
}

function isIntegerVal(v: CalcVal): boolean {
  if (v.kind === 'frac') return v.den === 1n;
  return Number.isInteger(v.val);
}

function toBigIntExact(v: CalcVal, errMsg: string): bigint {
  if (v.kind === 'frac') {
    if (v.den !== 1n) throw new Error(errMsg);
    return v.num;
  }
  if (!Number.isInteger(v.val)) throw new Error(errMsg);
  return BigInt(Math.trunc(v.val));
}

function parseDecimalToFrac(literal: string): CalcVal {
  // Supports e.g. "0.18", "1e-5", "1250", ".5"
  const m = /^(\d*)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$/.exec(literal);
  if (!m) {
    const f = Number(literal);
    if (!Number.isFinite(f)) throw new Error('number too large');
    return makeFloat(f);
  }
  const intPart = m[1] || '0';
  const fracPart = m[2] || '';
  const exp = m[3] ? Number.parseInt(m[3], 10) : 0;
  if (!Number.isFinite(exp) || Math.abs(exp) > 300) {
    const f = Number(literal);
    if (!Number.isFinite(f)) throw new Error('number too large');
    return makeFloat(f);
  }
  const digits = `${intPart}${fracPart}`.replace(/^0+/, '') || '0';
  if (digits === '0') return makeFrac(0n, 1n);
  const netExp = exp - fracPart.length;
  if (netExp >= 0) {
    const num = BigInt(digits) * 10n ** BigInt(netExp);
    return makeFrac(num, 1n);
  }
  const den = 10n ** BigInt(-netExp);
  return makeFrac(BigInt(digits), den);
}

function addVals(a: CalcVal, b: CalcVal): CalcVal {
  if (a.kind === 'frac' && b.kind === 'frac') {
    return makeFrac(a.num * b.den + b.num * a.den, a.den * b.den);
  }
  return makeFloat(toFloat(a) + toFloat(b));
}

function subVals(a: CalcVal, b: CalcVal): CalcVal {
  if (a.kind === 'frac' && b.kind === 'frac') {
    return makeFrac(a.num * b.den - b.num * a.den, a.den * b.den);
  }
  return makeFloat(toFloat(a) - toFloat(b));
}

function mulVals(a: CalcVal, b: CalcVal): CalcVal {
  if (a.kind === 'frac' && b.kind === 'frac') {
    return makeFrac(a.num * b.num, a.den * b.den);
  }
  return makeFloat(toFloat(a) * toFloat(b));
}

function divVals(a: CalcVal, b: CalcVal): CalcVal {
  if (a.kind === 'frac' && b.kind === 'frac') {
    if (b.num === 0n) throw new Error('division by zero');
    return makeFrac(a.num * b.den, a.den * b.num);
  }
  const bf = toFloat(b);
  if (bf === 0) throw new Error('division by zero');
  return makeFloat(toFloat(a) / bf);
}

function floorDivVals(a: CalcVal, b: CalcVal): CalcVal {
  if (a.kind === 'frac' && b.kind === 'frac') {
    if (b.num === 0n) throw new Error('division by zero');
    const q = a.num * b.den;
    const d = a.den * b.num;
    let res = q / d;
    if (q % d !== 0n && (q < 0n) !== (d < 0n)) res -= 1n;
    return makeFrac(res, 1n);
  }
  const bf = toFloat(b);
  if (bf === 0) throw new Error('division by zero');
  return makeFloat(Math.floor(toFloat(a) / bf));
}

function modVals(a: CalcVal, b: CalcVal): CalcVal {
  if (a.kind === 'frac' && b.kind === 'frac') {
    if (b.num === 0n) throw new Error('division by zero');
    const flo = floorDivVals(a, b);
    return subVals(a, mulVals(flo, b));
  }
  const af = toFloat(a);
  const bf = toFloat(b);
  if (bf === 0) throw new Error('division by zero');
  return makeFloat(((af % bf) + bf) % bf);
}

function powVals(a: CalcVal, b: CalcVal): CalcVal {
  if (a.kind === 'frac' && b.kind === 'frac' && b.den === 1n) {
    const exp = b.num;
    if (a.num === 0n && exp < 0n) throw new Error('division by zero');
    const maxBaseBits = Math.max(bitLength(a.num), bitLength(a.den), 2);
    if (bigAbs(exp) * BigInt(maxBaseBits) > BigInt(MAX_BITS + 64)) {
      throw new Error('number too large');
    }
    if (exp >= 0n) {
      return makeFrac(a.num ** exp, a.den ** exp);
    }
    const posExp = -exp;
    return makeFrac(a.den ** posExp, a.num ** posExp);
  }
  const af = toFloat(a);
  const bf = toFloat(b);
  if (af === 0 && bf < 0) throw new Error('division by zero');
  const res = Math.pow(af, bf);
  if (Number.isNaN(res)) throw new Error('the result is not a real number');
  return makeFloat(res);
}

const CONSTANTS: Record<string, CalcVal> = {
  pi: { kind: 'float', val: Math.PI },
  e: { kind: 'float', val: Math.E },
  tau: { kind: 'float', val: Math.PI * 2 },
};

function bigLcm(a: bigint, b: bigint): bigint {
  if (a === 0n || b === 0n) return 0n;
  return bigAbs((a / bigGcd(a, b)) * b);
}

function bigFactorial(nBig: bigint): CalcVal {
  if (nBig < 0n) throw new Error('factorial needs whole numbers');
  if (nBig > 1000n) throw new Error('number too large');
  const n = Number(nBig);
  let res = 1n;
  for (let i = 2n; i <= BigInt(n); i++) res *= i;
  if (bitLength(res) > MAX_BITS) throw new Error('number too large');
  return makeFrac(res, 1n);
}

function bigComb(nBig: bigint, kBig: bigint): CalcVal {
  if (nBig < 0n || kBig < 0n) throw new Error('comb needs whole numbers');
  if (kBig > nBig) return makeFrac(0n, 1n);
  const r = kBig < nBig - kBig ? kBig : nBig - kBig;
  if (r * BigInt(Math.max(1, bitLength(nBig))) > BigInt(MAX_BITS + 64)) {
    throw new Error('number too large');
  }
  let res = 1n;
  for (let i = 1n; i <= r; i++) {
    res = (res * (nBig - r + i)) / i;
  }
  return makeFrac(res, 1n);
}

function bigPerm(nBig: bigint, kBig?: bigint): CalcVal {
  const kk = kBig === undefined ? nBig : kBig;
  if (nBig < 0n || kk < 0n) throw new Error('perm needs whole numbers');
  if (kk > nBig) return makeFrac(0n, 1n);
  if (kk * BigInt(Math.max(1, bitLength(nBig))) > BigInt(MAX_BITS + 64)) {
    throw new Error('number too large');
  }
  let res = 1n;
  for (let i = 0n; i < kk; i++) {
    res *= nBig - i;
    if (bitLength(res) > MAX_BITS + 64) throw new Error('number too large');
  }
  return makeFrac(res, 1n);
}

const FUNCTIONS: Record<string, (...args: CalcVal[]) => CalcVal> = {
  sqrt: (x) => {
    const xf = toFloat(x);
    if (xf < 0) throw new Error('the result is not a real number');
    return makeFloat(Math.sqrt(xf));
  },
  cbrt: (x) => makeFloat(Math.cbrt(toFloat(x))),
  abs: (x) => {
    if (x.kind === 'frac') return makeFrac(bigAbs(x.num), x.den);
    return makeFloat(Math.abs(x.val));
  },
  round: (x, digitsArg) => {
    const d = digitsArg ? Math.trunc(toFloat(digitsArg)) : 0;
    const xf = toFloat(x);
    if (d === 0) return makeFloat(Math.round(xf));
    const f = Math.pow(10, d);
    return makeFloat(Math.round(xf * f) / f);
  },
  floor: (x) => {
    if (x.kind === 'frac') {
      let q = x.num / x.den;
      if (x.num % x.den !== 0n && x.num < 0n) q -= 1n;
      return makeFrac(q, 1n);
    }
    return makeFloat(Math.floor(x.val));
  },
  ceil: (x) => {
    if (x.kind === 'frac') {
      let q = x.num / x.den;
      if (x.num % x.den !== 0n && x.num > 0n) q += 1n;
      return makeFrac(q, 1n);
    }
    return makeFloat(Math.ceil(x.val));
  },
  exp: (x) => makeFloat(Math.exp(toFloat(x))),
  ln: (x) => {
    const xf = toFloat(x);
    if (xf <= 0) throw new Error('the input is outside what this function accepts');
    return makeFloat(Math.log(xf));
  },
  log: (x, baseArg) => {
    const xf = toFloat(x);
    const base = baseArg ? toFloat(baseArg) : 10;
    if (xf <= 0 || base <= 0 || base === 1) {
      throw new Error('the input is outside what this function accepts');
    }
    return makeFloat(Math.log(xf) / Math.log(base));
  },
  log10: (x) => {
    const xf = toFloat(x);
    if (xf <= 0) throw new Error('the input is outside what this function accepts');
    return makeFloat(Math.log10(xf));
  },
  log2: (x) => {
    const xf = toFloat(x);
    if (xf <= 0) throw new Error('the input is outside what this function accepts');
    return makeFloat(Math.log2(xf));
  },
  pow: (a, b) => powVals(a, b),
  sin: (x) => makeFloat(Math.sin(toFloat(x) * DEG_TO_RAD)),
  cos: (x) => makeFloat(Math.cos(toFloat(x) * DEG_TO_RAD)),
  tan: (x) => makeFloat(Math.tan(toFloat(x) * DEG_TO_RAD)),
  sind: (x) => makeFloat(Math.sin(toFloat(x) * DEG_TO_RAD)),
  cosd: (x) => makeFloat(Math.cos(toFloat(x) * DEG_TO_RAD)),
  tand: (x) => makeFloat(Math.tan(toFloat(x) * DEG_TO_RAD)),
  asin: (x) => {
    const xf = toFloat(x);
    if (xf < -1 || xf > 1) throw new Error('the input is outside what this function accepts');
    return makeFloat(Math.asin(xf) * RAD_TO_DEG);
  },
  acos: (x) => {
    const xf = toFloat(x);
    if (xf < -1 || xf > 1) throw new Error('the input is outside what this function accepts');
    return makeFloat(Math.acos(xf) * RAD_TO_DEG);
  },
  atan: (x) => makeFloat(Math.atan(toFloat(x)) * RAD_TO_DEG),
  atan2: (y, x) => makeFloat(Math.atan2(toFloat(y), toFloat(x)) * RAD_TO_DEG),
  factorial: (n) => bigFactorial(toBigIntExact(n, 'factorial needs whole numbers')),
  comb: (n, k) =>
    bigComb(
      toBigIntExact(n, 'comb needs whole numbers'),
      toBigIntExact(k, 'comb needs whole numbers')
    ),
  perm: (n, k) =>
    bigPerm(
      toBigIntExact(n, 'perm needs whole numbers'),
      k ? toBigIntExact(k, 'perm needs whole numbers') : undefined
    ),
  gcd: (a, b) =>
    makeFrac(
      bigGcd(
        toBigIntExact(a, 'gcd needs whole numbers'),
        toBigIntExact(b, 'gcd needs whole numbers')
      ),
      1n
    ),
  lcm: (a, b) =>
    makeFrac(
      bigLcm(
        toBigIntExact(a, 'lcm needs whole numbers'),
        toBigIntExact(b, 'lcm needs whole numbers')
      ),
      1n
    ),
  min: (...xs) => {
    if (xs.length === 0) throw new Error('invalid expression');
    return xs.reduce((best, cur) => (toFloat(cur) < toFloat(best) ? cur : best));
  },
  max: (...xs) => {
    if (xs.length === 0) throw new Error('invalid expression');
    return xs.reduce((best, cur) => (toFloat(cur) > toFloat(best) ? cur : best));
  },
};

type Token =
  | { kind: 'num'; value: CalcVal }
  | { kind: 'ident'; name: string }
  | { kind: 'op'; op: string }
  | { kind: 'lparen' }
  | { kind: 'rparen' }
  | { kind: 'comma' };

function tokenize(expr: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  while (i < expr.length) {
    const ch = expr[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }
    if (ch === '(') {
      tokens.push({ kind: 'lparen' });
      i++;
      continue;
    }
    if (ch === ')') {
      tokens.push({ kind: 'rparen' });
      i++;
      continue;
    }
    if (ch === ',') {
      tokens.push({ kind: 'comma' });
      i++;
      continue;
    }
    if (expr.startsWith('**', i)) {
      tokens.push({ kind: 'op', op: '**' });
      i += 2;
      continue;
    }
    if (expr.startsWith('//', i)) {
      tokens.push({ kind: 'op', op: '//' });
      i += 2;
      continue;
    }
    if ('+-*/%^×÷'.includes(ch)) {
      const normalized = ch === '^' ? '**' : ch === '×' ? '*' : ch === '÷' ? '/' : ch;
      tokens.push({ kind: 'op', op: normalized });
      i++;
      continue;
    }
    if (/[0-9.]/.test(ch)) {
      const slice = expr.slice(i);
      const m = /^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/.exec(slice);
      if (!m) throw new Error('invalid expression');
      tokens.push({ kind: 'num', value: parseDecimalToFrac(m[0]) });
      i += m[0].length;
      continue;
    }
    if (/[a-zA-Z_]/.test(ch)) {
      const slice = expr.slice(i);
      const m = /^[a-zA-Z_][a-zA-Z0-9_]*/.exec(slice);
      if (!m) throw new Error('invalid expression');
      tokens.push({ kind: 'ident', name: m[0] });
      i += m[0].length;
      continue;
    }
    throw new Error('unsupported expression');
  }
  return tokens;
}

class Parser {
  private pos = 0;

  constructor(private readonly tokens: Token[]) {}

  private peek(): Token | undefined {
    return this.tokens[this.pos];
  }

  private consume(): Token | undefined {
    return this.tokens[this.pos++];
  }

  public parseExpression(): CalcVal {
    const val = this.parseAddSub();
    if (this.pos < this.tokens.length) {
      throw new Error('invalid expression');
    }
    return val;
  }

  private parseAddSub(): CalcVal {
    let left = this.parseMulDiv();
    while (true) {
      const t = this.peek();
      if (t?.kind === 'op' && (t.op === '+' || t.op === '-')) {
        this.consume();
        const right = this.parseMulDiv();
        left = t.op === '+' ? addVals(left, right) : subVals(left, right);
      } else {
        break;
      }
    }
    return left;
  }

  private parseMulDiv(): CalcVal {
    let left = this.parseUnary();
    while (true) {
      const t = this.peek();
      if (
        t?.kind === 'op' &&
        (t.op === '*' || t.op === '/' || t.op === '//' || t.op === '%')
      ) {
        this.consume();
        const right = this.parseUnary();
        if (t.op === '*') {
          left = mulVals(left, right);
        } else if (t.op === '/') {
          left = divVals(left, right);
        } else if (t.op === '//') {
          left = floorDivVals(left, right);
        } else {
          left = modVals(left, right);
        }
      } else {
        break;
      }
    }
    return left;
  }

  private parseUnary(): CalcVal {
    const t = this.peek();
    if (t?.kind === 'op' && (t.op === '+' || t.op === '-')) {
      this.consume();
      const val = this.parseUnary();
      if (t.op === '-') {
        return val.kind === 'frac'
          ? makeFrac(-val.num, val.den)
          : makeFloat(-val.val);
      }
      return val;
    }
    return this.parsePower();
  }

  private parsePower(): CalcVal {
    let base = this.parsePrimary();
    while (this.peek()?.kind === 'op' && (this.peek() as { kind: 'op'; op: string }).op === '%') {
      const afterPct = this.tokens[this.pos + 1];
      const startsOperand =
        afterPct &&
        (afterPct.kind === 'num' ||
          afterPct.kind === 'ident' ||
          afterPct.kind === 'lparen' ||
          (afterPct.kind === 'op' && (afterPct.op === '+' || afterPct.op === '-')));
      if (startsOperand) break;
      this.consume();
      base = divVals(base, makeFrac(100n, 1n));
    }
    const t = this.peek();
    if (t?.kind === 'op' && t.op === '**') {
      this.consume();
      const exp = this.parseUnary();
      return powVals(base, exp);
    }
    return base;
  }

  private parsePrimary(): CalcVal {
    const t = this.peek();
    if (!t) throw new Error('invalid expression');

    if (t.kind === 'num') {
      this.consume();
      if (this.peek()?.kind === 'lparen') {
        throw new Error('write * for multiplication');
      }
      return t.value;
    }

    if (t.kind === 'lparen') {
      this.consume();
      const first = this.parseAddSub();
      if (this.peek()?.kind === 'comma') {
        throw new Error('write numbers without commas, one expression per call');
      }
      if (this.consume()?.kind !== 'rparen') {
        throw new Error('invalid expression');
      }
      return first;
    }

    if (t.kind === 'ident') {
      this.consume();
      const name = t.name;
      if (this.peek()?.kind === 'lparen') {
        this.consume();
        const args: CalcVal[] = [];
        if (this.peek()?.kind !== 'rparen') {
          args.push(this.parseAddSub());
          while (this.peek()?.kind === 'comma') {
            this.consume();
            args.push(this.parseAddSub());
          }
        }
        if (this.consume()?.kind !== 'rparen') {
          throw new Error('invalid expression');
        }
        const fn = FUNCTIONS[name];
        if (!fn) throw new Error(`unknown function '${name}'`);
        if ((name === 'factorial' || name === 'comb' || name === 'perm' || name === 'gcd' || name === 'lcm') &&
            args.some((a) => !isIntegerVal(a))) {
          throw new Error(`${name} needs whole numbers`);
        }
        return fn(...args);
      }
      if (name in CONSTANTS) {
        return CONSTANTS[name];
      }
      throw new Error(`unknown name '${name}'`);
    }

    throw new Error('invalid expression');
  }
}

export function formatCalcResult(val: number): string {
  if (!Number.isFinite(val)) throw new Error('the result is not a finite number');
  if (Math.abs(val) < 1e-12 && val !== 0) {
    return Number(val.toPrecision(12)).toString();
  }
  if (Math.abs(val) < 1e15 && Number.isInteger(val)) {
    return String(val);
  }
  return Number(val.toPrecision(12)).toString();
}

function formatCalcVal(v: CalcVal): string {
  if (v.kind === 'frac') {
    if (v.den === 1n && bigAbs(v.num) < TEN_POW_30) {
      return v.num.toString();
    }
    return formatCalcResult(toFloat(v));
  }
  return formatCalcResult(v.val);
}

export function calculate(expression: string): string {
  if (typeof expression !== 'string' || !expression.trim()) {
    return 'Error: empty expression';
  }
  if (expression.length > MAX_CHARS) {
    return `Error: expression longer than ${MAX_CHARS} characters`;
  }
  try {
    const tokens = tokenize(expression.trim());
    if (tokens.length === 0) return 'Error: empty expression';
    const parser = new Parser(tokens);
    const val = parser.parseExpression();
    return formatCalcVal(val);
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'invalid expression';
    return `Error: ${msg}`;
  }
}
