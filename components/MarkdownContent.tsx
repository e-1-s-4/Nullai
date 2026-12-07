'use client';

import React, { useMemo, useState } from 'react';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeHighlight from 'rehype-highlight';
import rehypeSanitize, { defaultSchema } from 'rehype-sanitize';
import { Check, Copy } from 'lucide-react';
import { preprocessMathMarkdown } from '../lib/chat/markdown';
import { copyToClipboard } from '../lib/utils';

// Extend sanitize schema to allow KaTeX, GFM task checkboxes, & highlight.js classes without raw HTML
const SAFE_SCHEMA = {
  ...defaultSchema,
  attributes: {
    ...defaultSchema.attributes,
    code: [...(defaultSchema.attributes?.code ?? []), 'className'],
    span: [...(defaultSchema.attributes?.span ?? []), 'className', 'aria-hidden'],
    div: [...(defaultSchema.attributes?.div ?? []), 'className'],
    li: [...(defaultSchema.attributes?.li ?? []), 'className'],
    ul: [...(defaultSchema.attributes?.ul ?? []), 'className'],
    input: [...(defaultSchema.attributes?.input ?? []), 'type', 'checked', 'disabled'],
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

export const MarkdownContent = React.memo(function MarkdownContent({
  content,
}: {
  content: string;
}) {
  const prepared = useMemo(() => preprocessMathMarkdown(content), [content]);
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
