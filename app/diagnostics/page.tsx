'use client';

import React, { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import { ArrowLeft, Check, Copy, Play } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { ThemeProvider } from '../../components/ThemeProvider';
import { NullMark } from '../../components/NullMark';
import { useAppStore } from '../../lib/store/app-store';
import { inferenceClient } from '../../lib/inference/client';
import { copyToClipboard } from '../../lib/utils';
import { withBasePath } from '../../lib/base-path';
import { getModelManifest, MODEL_LIST, type ModelId } from '../../lib/model/manifest';
import type { BackendKind } from '../../lib/inference/types';
import type {
  DiagnosticsBundle,
  DiagnosticsReport,
} from '../../lib/inference/worker-protocol';

const FIXTURE_PATHS: Partial<Record<ModelId, { bundle: string; logits: string }>> = {
  'boris-2-think': {
    bundle: '/fixtures/diagnostics-fixtures.json',
    logits: '/fixtures/full-logits.bin',
  },
  'boris-2': {
    bundle: '/fixtures/diagnostics-fixtures-boris-2.json',
    logits: '/fixtures/full-logits-boris-2.bin',
  },
  'klm-1.6': {
    bundle: '/fixtures/diagnostics-fixtures-klm-1.6.json',
    logits: '/fixtures/full-logits-klm-1.6.bin',
  },
};

export default function DiagnosticsPage() {
  const {
    hydrated,
    cachedModels,
    engineStatus,
    capabilities,
    preferredBackend,
    loadProgress,
    isDownloadingOrLoading,
    downloadAndStart,
    loadCachedModel,
  } = useAppStore(
    useShallow((s) => ({
      hydrated: s.hydrated,
      cachedModels: s.cachedModels,
      engineStatus: s.engineStatus,
      capabilities: s.capabilities,
      preferredBackend: s.settings.preferredBackend,
      loadProgress: s.loadProgress,
      isDownloadingOrLoading: s.isDownloadingOrLoading,
      downloadAndStart: s.downloadAndStart,
      loadCachedModel: s.loadCachedModel,
    }))
  );

  const [running, setRunning] = useState(false);
  const [progressMsg, setProgressMsg] = useState<string | null>(null);
  const [diagPct, setDiagPct] = useState<number>(0);
  const [report, setReport] = useState<DiagnosticsReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [selectedBackend, setSelectedBackend] = useState<'auto' | BackendKind>('auto');
  const [selectedModelId, setSelectedModelId] = useState<ModelId>('boris-2-think');
  const syncedPrefRef = useRef(false);

  useEffect(() => {
    if (hydrated && !syncedPrefRef.current) {
      syncedPrefRef.current = true;
      setSelectedBackend(preferredBackend);
    }
  }, [hydrated, preferredBackend]);

  const selectedManifest = getModelManifest(selectedModelId);
  const selectedModelCached = Boolean(cachedModels[selectedModelId]?.ready);
  const supportsSelectedWebGpu = Boolean(
    capabilities?.hasWebGpu &&
      (selectedManifest.architecture.modelType === 'klm' || capabilities?.hasFullBorisWebGpu)
  );

  const handleRunDiagnostics = async () => {
    setError(null);
    setReport(null);
    setDiagPct(0);
    setRunning(true);
    try {
      if (selectedBackend === 'webgpu' && capabilities && !supportsSelectedWebGpu) {
        throw new Error(
          !capabilities.hasWebGpu
            ? 'No WebGPU adapter found.'
            : `${selectedManifest.displayName} requires >=64 MiB WebGPU storage buffers.`
        );
      }

      const effectiveTargetBackend: BackendKind =
        selectedBackend === 'auto'
          ? supportsSelectedWebGpu
            ? 'webgpu'
            : 'wasm-cpu'
          : selectedBackend;
      const needSwitchModel = engineStatus.modelId !== selectedModelId;
      const needSwitchBackend = engineStatus.backend !== effectiveTargetBackend;
      if (engineStatus.state !== 'ready' || needSwitchModel || needSwitchBackend) {
        setProgressMsg(`Preparing local ${selectedManifest.displayName} engine…`);
        if (selectedModelCached) {
          await loadCachedModel(selectedBackend, selectedModelId);
        } else {
          await downloadAndStart(selectedBackend, selectedModelId);
        }
        const postLoadState = useAppStore.getState();
        if (postLoadState.runtimeError || postLoadState.engineStatus.state !== 'ready') {
          throw new Error(
            postLoadState.runtimeError ||
              postLoadState.engineStatus.error ||
              'Failed to initialize inference backend.'
          );
        }
      }

      const fixtureSpec = FIXTURE_PATHS[selectedModelId];
      let bundle: DiagnosticsBundle | null = null;
      let fullLogitsBuf: ArrayBuffer | null = null;
      if (fixtureSpec) {
        setProgressMsg(`Loading ${selectedManifest.displayName} PyTorch FP32 reference fixtures…`);
        const [bundleResp, binResp] = await Promise.all([
          fetch(withBasePath(fixtureSpec.bundle)),
          fetch(withBasePath(fixtureSpec.logits)),
        ]);
        if (!bundleResp.ok || !binResp.ok) {
          throw new Error(`Failed to load bundled ${selectedManifest.displayName} diagnostics fixtures.`);
        }
        bundle = (await bundleResp.json()) as DiagnosticsBundle;
        fullLogitsBuf = await binResp.arrayBuffer();
      } else {
        setProgressMsg(`Running ${selectedManifest.displayName} native browser self-check…`);
      }

      const res = await inferenceClient.runDiagnostics(
        bundle,
        fullLogitsBuf,
        (msg, completed, total) => {
          setProgressMsg(msg);
          if (total > 0) {
            setDiagPct(Math.min(100, Math.round((completed / total) * 100)));
          }
        }
      );
      setReport(res);
      setDiagPct(100);
      setProgressMsg(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setProgressMsg(null);
    } finally {
      setRunning(false);
    }
  };

  const handleCopyReport = async () => {
    if (!report) return;
    if (await copyToClipboard(JSON.stringify(report, null, 2))) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  };

  return (
    <ThemeProvider>
      <div className="min-h-dvh bg-[var(--bg-canvas)] text-[var(--text-primary)]">
        <header className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3.5 sm:px-6">
          <div className="mx-auto flex max-w-4xl items-center justify-between gap-4">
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
                <span className="truncate">Inference Diagnostics</span>
              </div>
            </div>
            <Link
              href="/about"
              className="inline-flex min-h-10 shrink-0 items-center whitespace-nowrap rounded-md px-2 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
            >
              <span className="hidden sm:inline">About &amp; Privacy</span>
              <span className="sm:hidden">About</span>
            </Link>
          </div>
        </header>

        <main className="mx-auto max-w-4xl space-y-6 px-4 py-6 sm:px-6 sm:py-8">
          <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 sm:p-6">
            <h1 className="text-lg font-semibold">Browser Parity &amp; Hardware Verification</h1>
            <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
              <strong>Boris-2-Think</strong>, <strong>Boris-2</strong>, and{' '}
              <strong>KLM 1.6</strong> run pinned PyTorch FP32 reference fixture verification
              in-browser, and <strong>KLM 1.6 Chat</strong> runs a native browser ChatML &amp;
              cache equivalence self-check: tokenizer round-trip parity, teacher-forced logits,
              full-vocab logits, KV / recurrent cache equivalence, greedy generation, and stop,
              abort &amp; context-limit checks.
            </p>

            <div className="mt-4 grid gap-4 border-t border-[var(--border-subtle)] pt-4 text-xs sm:grid-cols-3">
              <div>
                <div className="text-[var(--text-muted)]">WebGPU Adapter</div>
                <div className="mt-0.5 font-medium">
                  {!hydrated
                    ? 'Checking…'
                    : capabilities?.hasFullBorisWebGpu
                      ? 'Available (≥64 MiB)'
                      : capabilities?.hasWebGpu
                        ? 'Available (KLM only · <64 MiB)'
                        : capabilities?.hasWebGpuApi
                          ? 'No GPU adapter (CPU fallback)'
                          : 'Not available'}
                </div>
              </div>
              <div>
                <div className="text-[var(--text-muted)]">Active Engine</div>
                <div className="mt-0.5 font-medium">
                  {engineStatus.backend
                    ? `${engineStatus.modelId ?? 'boris-2-think'} · ${engineStatus.backend} (${engineStatus.precision})`
                    : 'Not loaded'}
                </div>
              </div>
              <div>
                <div className="text-[var(--text-muted)]">OPFS Model Cache</div>
                <div className="mt-0.5 font-medium">
                  {MODEL_LIST.map(
                    (m) => `${m.shortName}: ${cachedModels[m.id]?.ready ? 'Cached' : 'No'}`
                  ).join(' · ')}
                </div>
              </div>
            </div>

            <div className="mt-5 flex flex-col items-stretch gap-3 sm:flex-row sm:flex-wrap sm:items-center">
              <label className="flex items-center justify-between gap-2 text-xs text-[var(--text-secondary)] sm:justify-start">
                <span>Model:</span>
                <select
                  value={selectedModelId}
                  onChange={(e) => setSelectedModelId(e.target.value as ModelId)}
                  disabled={running || isDownloadingOrLoading}
                  className="min-h-10 flex-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] sm:flex-none"
                >
                  {MODEL_LIST.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.displayName} ({m.paramLabel})
                    </option>
                  ))}
                </select>
              </label>

              <label className="flex items-center justify-between gap-2 text-xs text-[var(--text-secondary)] sm:justify-start">
                <span>Backend:</span>
                <select
                  value={selectedBackend}
                  onChange={(e) => setSelectedBackend(e.target.value as 'auto' | BackendKind)}
                  disabled={running || isDownloadingOrLoading}
                  className="min-h-10 flex-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] sm:flex-none"
                >
                  <option value="auto">Auto (WebGPU preferred)</option>
                  <option value="webgpu">WebGPU only</option>
                  <option value="wasm-cpu">WASM / CPU fallback</option>
                </select>
              </label>

              <button
                type="button"
                disabled={running || isDownloadingOrLoading}
                onClick={() => void handleRunDiagnostics()}
                className="inline-flex min-h-10 items-center justify-center gap-2 rounded-lg bg-[var(--accent)] px-4 py-2 text-xs font-medium text-[var(--accent-fg)] hover:bg-[var(--accent-hover)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                <span>
                  {running
                    ? 'Running diagnostics…'
                    : selectedModelCached
                      ? FIXTURE_PATHS[selectedModelId]
                        ? `Run ${selectedManifest.displayName} parity suite`
                        : `Run ${selectedManifest.displayName} self-check`
                      : `Download ${selectedManifest.displayName} & run`}
                </span>
              </button>

              {report && (
                <button
                  type="button"
                  onClick={() => void handleCopyReport()}
                  className="inline-flex min-h-10 items-center justify-center gap-1.5 rounded-lg border border-[var(--border-subtle)] px-3.5 py-2 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-muted)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                >
                  {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                  <span>{copied ? 'Report copied' : 'Copy JSON report'}</span>
                </button>
              )}
            </div>

            {(progressMsg || loadProgress?.message) && (
              <div className="mt-4 space-y-1.5">
                <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
                  <span>{progressMsg || loadProgress?.message}</span>
                  {running && diagPct > 0 && (
                    <span className="font-mono tabular-nums text-[var(--text-muted)]">
                      {diagPct}%
                    </span>
                  )}
                </div>
                {running && (
                  <div
                    role="progressbar"
                    aria-label="Diagnostics suite progress"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={diagPct}
                    className="h-1.5 w-full overflow-hidden rounded bg-[var(--border-subtle)]"
                  >
                    <div
                      className="h-full bg-[var(--accent)] transition-all duration-150"
                      style={{ width: `${diagPct}%` }}
                    />
                  </div>
                )}
              </div>
            )}
            {error && (
              <p role="alert" className="mt-3 text-xs text-red-600 dark:text-red-400">
                {error}
              </p>
            )}
          </section>

          {report && (
            <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 sm:p-6">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-4">
                <div>
                  <h2 className="text-base font-semibold">
                    {report.referenceType === 'native_self_check'
                      ? 'Native Browser Self-Check'
                      : 'PyTorch Fixture Parity'}
                    : {report.overallPassed ? 'PASSED' : 'CHECK DETAILS'}
                  </h2>
                  <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
                    Model: {report.modelId}
                    {report.commit ? ` (${report.commit.slice(0, 7)})` : ''} · Backend:{' '}
                    {report.backend} · Precision: {report.precision} · Tokenizer:{' '}
                    {report.tokenizerCasesPassed}/{report.tokenizerCasesTotal} · Stop:{' '}
                    {report.stopBehaviorPassed ? 'PASS' : 'FAIL'} · Abort:{' '}
                    {report.abortBehaviorPassed ? 'PASS' : 'FAIL'} · Context Limit:{' '}
                    {report.contextLimitBehaviorPassed ? 'PASS' : 'FAIL'}
                  </p>
                </div>
                {report.adapterInfo && (
                  <div className="text-right font-mono text-[11px] text-[var(--text-muted)]">
                    <div>
                      {report.adapterInfo.vendor || 'unknown'} ·{' '}
                      {report.adapterInfo.architecture || 'unknown'}
                    </div>
                    <div>
                      fallback={String(Boolean(report.adapterInfo.isFallbackAdapter))} · maxBuf=
                      {report.adapterInfo.maxStorageBufferBindingSize}
                    </div>
                  </div>
                )}
              </div>

              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                      <th className="py-2 pr-3 font-medium">Fixture</th>
                      <th className="py-2 pr-3 font-medium">Tok</th>
                      <th className="py-2 pr-3 font-medium">TF Max Diff</th>
                      <th className="py-2 pr-3 font-medium">Top-1</th>
                      <th className="py-2 pr-3 font-medium">Full Logits</th>
                      <th className="py-2 pr-3 font-medium">Greedy</th>
                      <th className="py-2 font-medium text-right">tok/s</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)] font-mono tabular-nums">
                    {report.prompts.map((p) => (
                      <tr key={p.id}>
                        <td className="py-2 pr-3 font-sans font-medium text-[var(--text-primary)]">
                          {p.id}
                        </td>
                        <td className="py-2 pr-3">{p.tokenizerExact ? 'PASS' : 'FAIL'}</td>
                        <td className="py-2 pr-3">{p.teacherForcedMaxAbsDiff.toExponential(2)}</td>
                        <td className="py-2 pr-3">
                          {(p.teacherForcedTop1Agreement * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 pr-3">
                          {p.fullLogitsMaxAbsDiff !== null
                            ? p.fullLogitsMaxAbsDiff.toExponential(2)
                            : '—'}
                        </td>
                        <td className="py-2 pr-3">
                          {p.greedyExactMatch
                            ? 'EXACT'
                            : `DIV@${p.firstDivergingStep} (Δ=${p.top1Top2MarginAtDivergence?.toFixed(3)})`}
                        </td>
                        <td className="py-2 text-right">{p.tokensPerSec.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </main>
      </div>
    </ThemeProvider>
  );
}
