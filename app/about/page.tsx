'use client';

import React from 'react';
import Link from 'next/link';
import { ArrowLeft } from 'lucide-react';
import { ThemeProvider } from '../../components/ThemeProvider';
import { NullMark } from '../../components/NullMark';
import { formatBytes, MODEL_LIST } from '../../lib/model/manifest';

const THIRD_PARTY_LICENSES = [
  { name: 'opencerebral/Boris-2-Think', license: 'Apache-2.0', note: 'ChatML thinking & reasoning weights (144M parameters)' },
  { name: 'opencerebral/Boris-2', license: 'Apache-2.0', note: 'Foundation language model weights (144M parameters)' },
  { name: 'MinimaLabs/KLM-1.6', license: 'Apache-2.0', note: 'Hybrid Gated DeltaNet-2 + GQA + AttnRes weights (99M parameters)' },
  { name: 'MinimaLabs/KLM-1.6-Chat', license: 'Apache-2.0', note: 'Hybrid Gated DeltaNet-2 + GQA + AttnRes ChatML weights with YaRN 32K context (99M parameters)' },
  { name: 'Next.js & React', license: 'MIT', note: 'UI & local tool API framework' },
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

        <main className="mx-auto max-w-3xl space-y-6 px-4 py-6 sm:px-6 sm:py-8">
          <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 sm:p-6">
            <h1 className="text-xl font-semibold">Null AI</h1>
            <p className="mt-1 text-sm text-[var(--text-secondary)]">
              Your AI. Your device. Your data.
            </p>
            <p className="mt-3 text-sm leading-relaxed text-[var(--text-secondary)]">
              Null AI is a local-first AI workspace powered by OpenCerebral&apos;s{' '}
              <strong>Boris-2-Think</strong> &amp; <strong>Boris-2</strong> and MinimaLabs&apos;{' '}
              <strong>KLM 1.6</strong> &amp; <strong>KLM 1.6 Chat</strong> (Apache 2.0 license). All
              neural inference executes strictly inside your browser via WebGPU or WebAssembly, with
              optional Agent Swarm consensus, side-by-side comparison, and tool calling.
            </p>

            <div className="mt-4 grid gap-4 border-t border-[var(--border-subtle)] pt-4 sm:grid-cols-2">
              {MODEL_LIST.map((m) => {
                const rec = m.recommendedSettings;
                return (
                  <div
                    key={m.id}
                    className="flex flex-col rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3.5 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-[var(--text-primary)]">{m.displayName}</span>
                      <span className="font-mono text-[10px] text-[var(--text-muted)]">{m.paramLabel}</span>
                    </div>
                    <div className="mt-1 truncate font-mono text-[var(--text-secondary)]">{m.repo}</div>
                    <p className="mt-2 flex-1 leading-relaxed text-[var(--text-secondary)]">
                      {m.description}
                    </p>
                    <div className="mt-2 flex items-center justify-between text-[var(--text-muted)]">
                      <span className="font-mono">commit {m.commit.slice(0, 10)}</span>
                      <span className="font-mono tabular-nums">{formatBytes(m.totalDownloadBytes)}</span>
                    </div>
                    <div className="mt-2 flex flex-wrap gap-x-2.5 gap-y-0.5 border-t border-[var(--border-subtle)] pt-1.5 font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                      {rec.doSample ? (
                        <>
                          <span>HF: temp={rec.temperature}</span>
                          <span>top_p={rec.topP}</span>
                        </>
                      ) : (
                        <span>HF: do_sample=False (temp=0)</span>
                      )}
                      <span>rep={rec.repetitionPenalty}</span>
                      <span>max={rec.maxNewTokens}</span>
                      <span>{m.supportsChatML ? 'ChatML' : 'Continue'}</span>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 sm:p-6">
            <h2 className="text-base font-semibold">Privacy &amp; Tool Architecture</h2>
            <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-[var(--text-secondary)]">
              <li>
                <strong>Zero cloud inference:</strong> Model weights, prompts, reasoning traces,
                answers, conversation trees, and settings are stored locally in IndexedDB and OPFS
                and never sent to external LLM APIs.
              </li>
              <li>
                <strong>Local vs. network tools:</strong> The <strong>Calculator</strong> and{' '}
                <strong>Clock / Timezone</strong> tools run 100% locally in your browser. Optional
                internet tools (<strong>Web Search</strong>, <strong>Read Web Page</strong>, and{' '}
                <strong>Weather</strong>) are disabled by default and make direct client-side CORS
                requests from your browser only when explicitly enabled.
              </li>
              <li>
                <strong>Honest network boundaries:</strong> When initially downloading model weights
                from Hugging Face, Hugging Face receives standard HTTP download requests. Once cached
                in OPFS, inference works completely offline.
              </li>
              <li>
                <strong>No analytics or CDNs:</strong> Fonts, KaTeX styles, syntax highlighting, and
                WASM kernels are bundled directly into the app.
              </li>
            </ul>
          </section>

          <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 sm:p-6">
            <h2 className="text-base font-semibold">Model &amp; Third-Party Credits</h2>
            <p className="mt-1 text-xs text-[var(--text-muted)]">
              Full license notices are included in the repository&apos;s <code>NOTICE</code> file.
            </p>
            <div className="mt-4 divide-y divide-[var(--border-subtle)] text-xs">
              {THIRD_PARTY_LICENSES.map((item) => (
                <div key={item.name} className="flex flex-wrap items-center justify-between gap-2 py-2.5 sm:gap-4">
                  <div className="min-w-0">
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
