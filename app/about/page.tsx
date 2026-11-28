'use client';

import React from 'react';
import Link from 'next/link';
import { ArrowLeft } from 'lucide-react';
import { ThemeProvider } from '../../components/ThemeProvider';
import { NullMark } from '../../components/NullMark';
import { BORIS2_THINK_MANIFEST, formatBytes } from '../../lib/model/manifest';

const THIRD_PARTY_LICENSES = [
  { name: 'opencerebral/Boris-2-Think', license: 'Apache-2.0', note: 'Model weights & architecture (144M parameters)' },
  { name: 'Next.js & React', license: 'MIT', note: 'Static UI framework' },
  { name: 'Zustand', license: 'MIT', note: 'Client state store' },
  { name: 'idb', license: 'ISC', note: 'IndexedDB persistence wrapper' },
  { name: 'hash-wasm', license: 'MIT', note: 'Streaming SHA-256 verification' },
  { name: 'MiniSearch', license: 'MIT', note: 'Local full-text conversation search' },
  { name: 'Zod', license: 'MIT', note: 'Import schema validation' },
  { name: 'react-markdown / remark / rehype', license: 'MIT', note: 'Sanitized Markdown rendering' },
  { name: 'KaTeX', license: 'MIT', note: 'Bundled offline math typesetting' },
  { name: 'highlight.js', license: 'BSD-3-Clause', note: 'Bundled syntax highlighting' },
  { name: 'Lucide Icons', license: 'ISC', note: 'UI icons' },
  { name: 'Plus Jakarta Sans & JetBrains Mono', license: 'OFL-1.1', note: 'Self-hosted bundled fonts' },
];

export default function AboutPage() {
  return (
    <ThemeProvider>
      <div className="min-h-dvh bg-[var(--bg-canvas)] text-[var(--text-primary)]">
        <header className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3.5 sm:px-6">
          <div className="mx-auto flex max-w-3xl items-center justify-between gap-4">
            <div className="flex min-w-0 items-center gap-2.5 sm:gap-3">
              <Link
                href="/"
                className="inline-flex min-h-10 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md px-1.5 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
              >
                <ArrowLeft className="h-4 w-4" />
                <span className="hidden sm:inline">Back to chat</span>
                <span className="sm:hidden">Chat</span>
              </Link>
              <span aria-hidden="true" className="text-[var(--border-strong)]">
                /
              </span>
              <div className="flex min-w-0 items-center gap-2 truncate font-semibold">
                <NullMark className="h-4 w-4 shrink-0" />
                <span className="truncate">About &amp; Privacy</span>
              </div>
            </div>
            <Link
              href="/diagnostics"
              className="inline-flex min-h-10 shrink-0 items-center whitespace-nowrap rounded-md px-2 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
            >
              Diagnostics
            </Link>
          </div>
        </header>

        <main className="mx-auto max-w-3xl space-y-6 px-6 py-8">
          <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6">
            <h1 className="text-xl font-semibold">Null AI</h1>
            <p className="mt-1 text-sm text-[var(--text-secondary)]">
              Your AI. Your device. Your data.
            </p>
            <p className="mt-3 text-sm leading-relaxed text-[var(--text-secondary)]">
              Null AI is a static, local-first AI workspace powered by{' '}
              <strong>OpenCerebral / Boris-2-Think</strong> (based on Boris-2 and OpenThink, Apache
              2.0 license). Inference executes strictly inside your browser via WebGPU or
              WebAssembly.
            </p>
            <dl className="mt-4 grid grid-cols-2 gap-4 border-t border-[var(--border-subtle)] pt-4 text-xs sm:grid-cols-3">
              <div>
                <dt className="text-[var(--text-muted)]">Model repository</dt>
                <dd className="mt-0.5 font-mono">{BORIS2_THINK_MANIFEST.repo}</dd>
              </div>
              <div>
                <dt className="text-[var(--text-muted)]">Pinned commit</dt>
                <dd className="mt-0.5 font-mono">{BORIS2_THINK_MANIFEST.commit.slice(0, 12)}</dd>
              </div>
              <div>
                <dt className="text-[var(--text-muted)]">Verified download size</dt>
                <dd className="mt-0.5 font-mono tabular-nums">
                  {formatBytes(BORIS2_THINK_MANIFEST.totalDownloadBytes)}
                </dd>
              </div>
            </dl>
          </section>

          <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6">
            <h2 className="text-base font-semibold">Privacy Architecture</h2>
            <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-[var(--text-secondary)]">
              <li>
                <strong>Zero cloud inference:</strong> Prompts, reasoning traces, answers,
                conversation trees, and settings are stored locally in IndexedDB and OPFS and never
                leave your device.
              </li>
              <li>
                <strong>Honest network boundaries:</strong> When loading the site from a static host
                or downloading model weights from Hugging Face during initial setup, those servers
                see ordinary HTTP request metadata (such as your IP address and requested file URL).
              </li>
              <li>
                <strong>Zero requests after setup:</strong> Once the model files are cached in OPFS,
                Null AI makes zero network requests of its own and runs completely offline. Remote
                Markdown images are rendered as plain links instead of auto-fetching external URLs.
              </li>
              <li>
                <strong>No analytics or CDNs:</strong> Fonts, KaTeX styles, syntax highlighting, and
                WASM kernels are bundled directly into the app.
              </li>
            </ul>
          </section>

          <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6">
            <h2 className="text-base font-semibold">Model &amp; Third-Party Credits</h2>
            <p className="mt-1 text-xs text-[var(--text-muted)]">
              Full license notices are included in the repository&apos;s <code>NOTICE</code> file.
            </p>
            <div className="mt-4 divide-y divide-[var(--border-subtle)] text-xs">
              {THIRD_PARTY_LICENSES.map((item) => (
                <div key={item.name} className="flex items-center justify-between gap-4 py-2.5">
                  <div>
                    <div className="font-medium text-[var(--text-primary)]">{item.name}</div>
                    <div className="text-[var(--text-muted)]">{item.note}</div>
                  </div>
                  <span className="shrink-0 font-mono text-[var(--text-secondary)]">
                    {item.license}
                  </span>
                </div>
              ))}
            </div>
          </section>
        </main>
      </div>
    </ThemeProvider>
  );
}
