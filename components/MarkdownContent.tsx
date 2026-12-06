'use client';

import React, { useState } from 'react';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeHighlight from 'rehype-highlight';
import rehypeSanitize, { defaultSchema } from 'rehype-sanitize';
import { Check, Copy } from 'lucide-react';
import { copyToClipboard } from '../lib/utils';

// Extend sanitize schema to allow KaTeX & highlight.js class names without raw HTML tags
const SAFE_SCHEMA = {
  ...defaultSchema,
  attributes: {
    ...defaultSchema.attributes,
    code: [...(defaultSchema.attributes?.code ?? []), 'className'],
    span: [...(defaultSchema.attributes?.span ?? []), 'className', 'aria-hidden'],
    div: [...(defaultSchema.attributes?.div ?? []), 'className'],
    math: ['xmlns', 'display'],
    semantics: [],
    mrow: [],
    mi: ['mathvariant'],
    mo: ['fence', 'separator', 'stretchy', 'symmetric', 'lspace', 'rspace'],
    mn: [],
    msup: [],
    msub: [],
    msubsup: [],
    mfrac: ['linethickness'],
    msqrt: [],
    mroot: [],
    mtable: [],
    mtr: [],
    mtd: [],
    mtext: [],
    annotation: ['encoding'],
  },
  tagNames: [
    ...(defaultSchema.tagNames ?? []),
    'math',
    'semantics',
    'mrow',
    'mi',
    'mo',
    'mn',
    'msup',
    'msub',
    'msubsup',
    'mfrac',
    'msqrt',
    'mroot',
    'mtable',
    'mtr',
    'mtd',
    'mtext',
    'annotation',
  ],
};

function CodeBlock({ children, className }: { children?: React.ReactNode; className?: string }) {
  const [copied, setCopied] = useState(false);
  const copyTimerRef = React.useRef<ReturnType<typeof setTimeout> | null>(null);

  React.useEffect(() => {
    return () => {
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    };
  }, []);

  const extractText = (node: React.ReactNode): string => {
    if (typeof node === 'string') return node;
    if (Array.isArray(node)) return node.map(extractText).join('');
    if (React.isValidElement(node)) {
      return extractText((node.props as { children?: React.ReactNode }).children);
    }
    return '';
  };

  const handleCopy = async () => {
    const text = extractText(children);
    if (await copyToClipboard(text)) {
      setCopied(true);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopied(false), 1600);
    }
  };

  const langMatch = /language-([a-zA-Z0-9_-]+)/.exec(className || '');

  return (
    <div className="my-3 overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-muted)]">
      <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-3 py-1.5 text-xs text-[var(--text-muted)]">
        <span className="font-mono">{langMatch ? langMatch[1] : 'code'}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
          aria-label="Copy code block"
        >
          {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre className="overflow-x-auto p-3 text-xs leading-relaxed">
        <code className={className}>{children}</code>
      </pre>
    </div>
  );
}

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

function preprocessMathMarkdown(text: string): string {
  const codes: string[] = [];
  const holdCode = (raw: string) => `\uE002${codes.push(raw) - 1}\uE003`;
  let src = text.replace(/```[\s\S]*?```|`[^`\n]+`/g, holdCode);

  const mathSpans: string[] = [];
  const holdMath = (raw: string) => `\uE000${mathSpans.push(raw) - 1}\uE001`;
  src = src.replace(/\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)/g, holdMath);
  src = wrapBareBoxed(src);

  let out = '';
  let last = 0;
  for (let i = 0; i < src.length; i++) {
    if (src[i] !== '$' || src[i - 1] === '\\') continue;
    let close = -1;
    for (let j = i + 1; j < src.length; j++) {
      if (src[j] === '\n') break;
      if (src[j] === '$' && src[j - 1] !== '\\') {
        close = j;
        break;
      }
    }
    const inner = close !== -1 ? src.slice(i + 1, close) : '';
    const startsDigit = /\d/.test(src[i + 1] || '');
    const hasMath =
      inner.length > 0 &&
      (/[\\^_{}=<>±×÷]/.test(inner) ||
        (/^[\d\s.,+\-*/()a-zA-Z]+$/.test(inner) && /[+\-*/=a-zA-Z]/.test(inner)));
    const looksMoneyProse = /\b(?:and|to|or|for|per|from|at|in|of|the|is|are|was|were)\b/i.test(
      inner
    );
    if (startsDigit && (!hasMath || looksMoneyProse)) {
      out += `${src.slice(last, i)}\\$`;
    } else if (close !== -1 && inner.trim().length > 0 && !/^\s|\s$/.test(inner)) {
      out += src.slice(last, i) + holdMath(src.slice(i, close + 1));
      i = close;
    } else {
      continue;
    }
    last = i + 1;
  }
  out += src.slice(last);
  out = out.replace(/\uE000(\d+)\uE001/g, (_, idx) => mathSpans[Number(idx)]);
  out = out.replace(/\uE002(\d+)\uE003/g, (_, idx) => codes[Number(idx)]);
  return out;
}

export const MarkdownContent = React.memo(function MarkdownContent({
  content,
}: {
  content: string;
}) {
  const prepared = preprocessMathMarkdown(content);
  return (
    <div className="null-prose break-words">
      <Markdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[
          [rehypeSanitize, SAFE_SCHEMA],
          rehypeKatex,
          [rehypeHighlight, { ignoreMissing: true }],
        ]}
        components={{
          // Never auto-load remote images (prevents tracking requests)
          img({ src, alt }) {
            const safeUrl = typeof src === 'string' && /^https?:\/\//i.test(src) ? src : null;
            if (!safeUrl) {
              return <span className="text-xs text-[var(--text-muted)]">[Image: {alt || 'omitted'}]</span>;
            }
            return (
              <a
                href={safeUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="text-xs text-[var(--text-secondary)] underline"
              >
                [External image: {alt || safeUrl}]
              </a>
            );
          },
          a({ href, children }) {
            const safe =
              href &&
              (/^https?:\/\//i.test(href) ||
                (href.startsWith('/') && !href.startsWith('//')) ||
                href.startsWith('#'))
                ? href
                : null;
            if (!safe) {
              return (
                <span className="text-[var(--text-muted)]" title="Blocked unsafe link">
                  {children}
                </span>
              );
            }
            if (safe.startsWith('#')) {
              return <a href={safe}>{children}</a>;
            }
            return (
              <a href={safe} target="_blank" rel="noopener noreferrer">
                {children}
              </a>
            );
          },
          pre({ children }) {
            const first = React.Children.toArray(children)[0];
            if (React.isValidElement<{ className?: string; children?: React.ReactNode }>(first)) {
              return <CodeBlock className={first.props?.className}>{first.props?.children}</CodeBlock>;
            }
            return <CodeBlock>{children}</CodeBlock>;
          },
          table({ children }) {
            return (
              <div className="my-3 w-full overflow-x-auto">
                <table>{children}</table>
              </div>
            );
          },
        }}
      >
        {prepared}
      </Markdown>
    </div>
  );
});
