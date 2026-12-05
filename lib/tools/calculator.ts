/**
 * Safe mathematical expression evaluator (TypeScript port of KLM-1.6-Chat klm_calc.py).
 * Supports + - * / // % ** ^ × ÷, unary +/-, constants (pi, e, tau), and degree-based trig + math functions.
 */

export const CALC_TOOL_DEF = {
  name: 'calculator',
  description:
    'Evaluate an arithmetic expression. Supports + - * / ^ and parentheses, sqrt, cbrt, round, floor, ceil, ln, log, log2, log10, sin/cos/tan in degrees, factorial, comb, perm, gcd, lcm.',
  parameters: {
    expression: 'the expression to evaluate, e.g. (1250 - 200) * 0.18',
  },
} as const;

const MAX_CHARS = 300;
const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;

const CONSTANTS: Record<string, number> = {
  pi: Math.PI,
  e: Math.E,
  tau: Math.PI * 2,
};

function gcd(a: number, b: number): number {
  let x = Math.abs(Math.trunc(a));
  let y = Math.abs(Math.trunc(b));
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

function lcm(a: number, b: number): number {
  if (a === 0 || b === 0) return 0;
  return Math.abs((Math.trunc(a) / gcd(a, b)) * Math.trunc(b));
}

function factorial(n: number): number {
  if (n < 0 || !Number.isInteger(n)) throw new Error('factorial needs whole numbers');
  if (n > 170) throw new Error('number too large');
  let res = 1;
  for (let i = 2; i <= n; i++) res *= i;
  return res;
}

function comb(n: number, k: number): number {
  if (!Number.isInteger(n) || !Number.isInteger(k) || n < 0 || k < 0) {
    throw new Error('comb needs whole numbers');
  }
  if (k > n) return 0;
  const r = Math.min(k, n - k);
  let num = 1;
  for (let i = 1; i <= r; i++) {
    num = (num * (n - r + i)) / i;
    if (!Number.isFinite(num)) throw new Error('number too large');
  }
  return Math.round(num);
}

function perm(n: number, k?: number): number {
  const kk = k === undefined ? n : k;
  if (!Number.isInteger(n) || !Number.isInteger(kk) || n < 0 || kk < 0) {
    throw new Error('perm needs whole numbers');
  }
  if (kk > n) return 0;
  let res = 1;
  for (let i = 0; i < kk; i++) {
    res *= n - i;
    if (!Number.isFinite(res)) throw new Error('number too large');
  }
  return Math.round(res);
}

const FUNCTIONS: Record<string, (...args: number[]) => number> = {
  sqrt: (x) => {
    if (x < 0) throw new Error('the result is not a real number');
    return Math.sqrt(x);
  },
  cbrt: (x) => Math.cbrt(x),
  abs: (x) => Math.abs(x),
  round: (x, digits = 0) => {
    if (digits === 0) return Math.round(x);
    const f = Math.pow(10, Math.trunc(digits));
    return Math.round(x * f) / f;
  },
  floor: (x) => Math.floor(x),
  ceil: (x) => Math.ceil(x),
  exp: (x) => Math.exp(x),
  ln: (x) => {
    if (x <= 0) throw new Error('the input is outside what this function accepts');
    return Math.log(x);
  },
  log: (x, base = 10) => {
    if (x <= 0 || base <= 0 || base === 1) {
      throw new Error('the input is outside what this function accepts');
    }
    return Math.log(x) / Math.log(base);
  },
  log10: (x) => {
    if (x <= 0) throw new Error('the input is outside what this function accepts');
    return Math.log10(x);
  },
  log2: (x) => {
    if (x <= 0) throw new Error('the input is outside what this function accepts');
    return Math.log2(x);
  },
  pow: (a, b) => Math.pow(a, b),
  sin: (x) => Math.sin(x * DEG_TO_RAD),
  cos: (x) => Math.cos(x * DEG_TO_RAD),
  tan: (x) => Math.tan(x * DEG_TO_RAD),
  sind: (x) => Math.sin(x * DEG_TO_RAD),
  cosd: (x) => Math.cos(x * DEG_TO_RAD),
  tand: (x) => Math.tan(x * DEG_TO_RAD),
  asin: (x) => {
    if (x < -1 || x > 1) throw new Error('the input is outside what this function accepts');
    return Math.asin(x) * RAD_TO_DEG;
  },
  acos: (x) => {
    if (x < -1 || x > 1) throw new Error('the input is outside what this function accepts');
    return Math.acos(x) * RAD_TO_DEG;
  },
  atan: (x) => Math.atan(x) * RAD_TO_DEG,
  atan2: (y, x) => Math.atan2(y, x) * RAD_TO_DEG,
  factorial: (n) => factorial(n),
  comb: (n, k) => comb(n, k),
  perm: (n, k) => perm(n, k),
  gcd: (a, b) => gcd(a, b),
  lcm: (a, b) => lcm(a, b),
  min: (...xs) => {
    if (xs.length === 0) throw new Error('invalid expression');
    return Math.min(...xs);
  },
  max: (...xs) => {
    if (xs.length === 0) throw new Error('invalid expression');
    return Math.max(...xs);
  },
};

type Token =
  | { kind: 'num'; value: number }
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
      const val = Number(m[0]);
      if (!Number.isFinite(val)) throw new Error('number too large');
      tokens.push({ kind: 'num', value: val });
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

  public parseExpression(): number {
    const val = this.parseAddSub();
    if (this.pos < this.tokens.length) {
      throw new Error('invalid expression');
    }
    return val;
  }

  private parseAddSub(): number {
    let left = this.parseMulDiv();
    while (true) {
      const t = this.peek();
      if (t?.kind === 'op' && (t.op === '+' || t.op === '-')) {
        this.consume();
        const right = this.parseMulDiv();
        left = t.op === '+' ? left + right : left - right;
      } else {
        break;
      }
    }
    return left;
  }

  private parseMulDiv(): number {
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
          left = left * right;
        } else if (t.op === '/') {
          if (right === 0) throw new Error('division by zero');
          left = left / right;
        } else if (t.op === '//') {
          if (right === 0) throw new Error('division by zero');
          left = Math.floor(left / right);
        } else {
          if (right === 0) throw new Error('division by zero');
          left = ((left % right) + right) % right;
        }
      } else {
        break;
      }
    }
    return left;
  }

  private parseUnary(): number {
    const t = this.peek();
    if (t?.kind === 'op' && (t.op === '+' || t.op === '-')) {
      this.consume();
      const val = this.parseUnary();
      return t.op === '-' ? -val : val;
    }
    return this.parsePower();
  }

  private parsePower(): number {
    let base = this.parsePrimary();
    // Handle postfix percent (e.g. "48%" or "(10 + 5)%") when not acting as binary modulo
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
      base = base / 100;
    }
    const t = this.peek();
    if (t?.kind === 'op' && t.op === '**') {
      this.consume();
      const exp = this.parseUnary();
      if (base === 0 && exp < 0) throw new Error('division by zero');
      const res = Math.pow(base, exp);
      if (Number.isNaN(res)) throw new Error('the result is not a real number');
      return res;
    }
    return base;
  }

  private parsePrimary(): number {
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
        this.consume(); // (
        const args: number[] = [];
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
    // Keep very small scientific numbers clean
    return Number(val.toPrecision(12)).toString();
  }
  if (Math.abs(val) < 1e15 && Number.isInteger(val)) {
    return String(val);
  }
  // Clean floating point noise (e.g., 0.1 + 0.2 = 0.30000000000000004 -> 0.3)
  return Number(val.toPrecision(12)).toString();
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
    if (!Number.isFinite(val)) return 'Error: the result is not a finite number';
    return formatCalcResult(val);
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'invalid expression';
    return `Error: ${msg}`;
  }
}
