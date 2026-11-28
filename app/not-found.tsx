'use client';

import React from 'react';
import Link from 'next/link';
import { ArrowLeft } from 'lucide-react';
import { ThemeProvider } from '../components/ThemeProvider';
import { NullMark } from '../components/NullMark';

export default function NotFoundPage() {
  return (
    <ThemeProvider>
      <div className="flex min-h-dvh flex-col items-center justify-center bg-[var(--bg-canvas)] px-6 text-center text-[var(--text-primary)]">
        <div className="max-w-md rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-8">
          <div className="mx-auto mb-4 flex h-10 w-10 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)]">
            <NullMark className="h-5 w-5" />
          </div>
          <h1 className="text-lg font-semibold">Page not found</h1>
          <p className="mt-2 text-sm text-[var(--text-secondary)]">
            This route does not exist in Null AI. All chat inference and history remain local on your device.
          </p>
          <Link
            href="/"
            className="mt-6 inline-flex items-center gap-2 rounded-lg bg-[var(--accent)] px-4 py-2 text-sm font-medium text-[var(--accent-fg)] transition-colors hover:bg-[var(--accent-hover)]"
          >
            <ArrowLeft className="h-4 w-4" />
            <span>Back to chat</span>
          </Link>
        </div>
      </div>
    </ThemeProvider>
  );
}
