'use client';

import React from 'react';
import { AlertTriangle, Cpu, Download, HardDrive, ShieldCheck, WifiOff, X } from 'lucide-react';
import { useAppStore } from '../lib/store/app-store';
import { BORIS2_THINK_MANIFEST, formatBytes } from '../lib/model/manifest';
import { NullMark } from './NullMark';

export function FirstRunScreen() {
  const {
    modelCached,
    cacheCorruptOrIncomplete,
    partialCacheBytes,
    quotaInfo,
    capabilities,
    isDownloadingOrLoading,
    loadProgress,
    runtimeError,
    multiTabConflict,
    downloadAndStart,
    loadCachedModel,
    clearModelCacheOnly,
    abortLoadOrGeneration,
    setSettingsOpen,
  } = useAppStore();

  const totalBytes = loadProgress?.totalBytes || BORIS2_THINK_MANIFEST.totalDownloadBytes;
  const loadedBytes = loadProgress?.loadedBytes || 0;
  const pct = totalBytes > 0 ? Math.min(100, Math.round((loadedBytes / totalBytes) * 100)) : 0;

  const formatEta = (sec?: number) => {
    if (!sec || !Number.isFinite(sec)) return null;
    if (sec < 60) return `${Math.ceil(sec)}s left`;
    const mins = Math.floor(sec / 60);
    const rem = Math.ceil(sec % 60);
    return `${mins}m ${rem}s left`;
  };

  return (
    <div className="mx-auto flex w-full max-w-[640px] flex-col justify-center px-5 py-10 sm:px-6 sm:py-12">
      <div className="mb-8 flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-primary)]">
          <NullMark className="h-5 w-5" />
        </div>
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-balance text-[var(--text-primary)]">
            Null AI
          </h1>
          <p className="text-sm text-[var(--text-secondary)]">
            Your AI. Your device. Your data.
          </p>
        </div>
      </div>

      <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6">
        <h2 className="text-base font-semibold text-balance text-[var(--text-primary)]">
          Local reasoning with Boris-2-Think
        </h2>
        <p className="mt-2 text-sm leading-relaxed text-[var(--text-secondary)]">
          Null AI runs the 144M-parameter <strong>Boris-2-Think</strong> model completely inside your
          browser using WebGPU or WebAssembly. There are no accounts, no cloud APIs, and no
          telemetry. Once downloaded, the weights stay in your browser&apos;s local storage and work
          offline.
        </p>

        <dl className="mt-5 grid grid-cols-2 gap-4 border-t border-[var(--border-subtle)] pt-5 text-sm sm:grid-cols-3">
          <div>
            <dt className="text-xs text-[var(--text-muted)]">Download size</dt>
            <dd className="mt-0.5 font-medium tabular-nums text-[var(--text-primary)]">
              {formatBytes(BORIS2_THINK_MANIFEST.totalDownloadBytes)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-[var(--text-muted)]">Precision</dt>
            <dd className="mt-0.5 font-medium text-[var(--text-primary)]">FP32 (exact)</dd>
          </div>
          <div className="col-span-2 sm:col-span-1">
            <dt className="text-xs text-[var(--text-muted)]">Detected runtime</dt>
            <dd className="mt-0.5 font-medium text-[var(--text-primary)]">
              {capabilities?.hasWebGpu
                ? 'WebGPU available'
                : capabilities?.hasWebGpuApi
                  ? 'CPU / WASM (no GPU adapter)'
                  : 'CPU / WASM fallback'}
            </dd>
          </div>
        </dl>

        {capabilities && !capabilities.isChromiumDesktopLikely && (
          <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-muted)] p-3 text-xs text-[var(--text-secondary)]">
            <Cpu className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-primary)]" />
            <span>
              Primary verified targets are desktop Chrome and Edge. Your current browser can still run
              capability detection and CPU/WASM fallback, though performance may be slower.
            </span>
          </div>
        )}

        {capabilities && !capabilities.opfsSupported && (
          <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-red-300 bg-red-50 p-3 text-xs text-red-900 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              Origin Private File System (OPFS) is unavailable in this context. Secure HTTPS or
              localhost in Chrome/Edge is required to store the 581 MB model locally.
            </span>
          </div>
        )}

        {quotaInfo?.lowSpaceWarning && (
          <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200">
            <HardDrive className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              Low browser storage space ({formatBytes(quotaInfo.availableBytes)} available). At least
              750 MB of free quota is recommended for Boris-2-Think.
            </span>
          </div>
        )}

        {cacheCorruptOrIncomplete && !isDownloadingOrLoading && (
          <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              {partialCacheBytes > 0
                ? `Found an interrupted download (${formatBytes(partialCacheBytes)} saved in OPFS). Click below to resume and verify.`
                : 'Cached model files appear incomplete or evicted by the browser. Click below to re-download and verify integrity.'}
            </span>
          </div>
        )}

        {runtimeError && (
          <div
            role="alert"
            className="mt-4 flex items-start gap-2.5 rounded-lg border border-red-300 bg-red-50 p-3 text-xs text-red-900 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-200"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div className="flex-1">
              <p className="font-medium">{multiTabConflict ? 'Active in another tab' : 'Setup error'}</p>
              <p className="mt-0.5">{runtimeError}</p>
            </div>
          </div>
        )}

        {isDownloadingOrLoading && loadProgress && (
          <div className="mt-5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-muted)] p-4">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-[var(--text-primary)]">
                {loadProgress.message || 'Preparing…'}
              </span>
              <span className="font-mono tabular-nums text-[var(--text-secondary)]">
                {loadProgress.stage === 'downloading' || loadProgress.stage === 'verifying'
                  ? `${pct}%`
                  : `${loadedBytes}/${totalBytes}`}
              </span>
            </div>
            <div
              role="progressbar"
              aria-label="Model download and verification progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={pct}
              className="mt-2 h-2 w-full overflow-hidden rounded-md bg-[var(--border-subtle)]"
            >
              <div
                className="h-full bg-[var(--accent)] transition-all duration-150"
                style={{ width: `${pct}%` }}
              />
            </div>
            <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs tabular-nums text-[var(--text-muted)]">
              <span>
                {loadProgress.stage === 'downloading'
                  ? `${formatBytes(loadedBytes)} / ${formatBytes(totalBytes)}`
                  : loadProgress.stage === 'verifying'
                    ? 'Checking SHA-256 checksum'
                    : 'Initializing tensor buffers'}
              </span>
              <span className="flex items-center gap-3">
                {loadProgress.speedBytesPerSec ? (
                  <span>{(loadProgress.speedBytesPerSec / (1000 * 1000)).toFixed(1)} MB/s</span>
                ) : null}
                {formatEta(loadProgress.etaSeconds) ? (
                  <span>{formatEta(loadProgress.etaSeconds)}</span>
                ) : null}
              </span>
            </div>
          </div>
        )}

        <div className="mt-6 flex flex-wrap items-center gap-3">
          {!isDownloadingOrLoading ? (
            <>
              <button
                type="button"
                onClick={() => (modelCached ? loadCachedModel('auto') : downloadAndStart('auto'))}
                disabled={capabilities ? !capabilities.opfsSupported : false}
                className="inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-[var(--accent)] px-5 py-2.5 text-sm font-medium text-[var(--accent-fg)] transition-colors hover:bg-[var(--accent-hover)] disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
              >
                <Download className="h-4 w-4" />
                <span>
                  {modelCached
                    ? 'Load cached model'
                    : partialCacheBytes > 0
                      ? 'Resume download and start'
                      : 'Download and start'}
                </span>
              </button>

              {capabilities?.hasWebGpu && (
                <button
                  type="button"
                  onClick={() =>
                    modelCached ? loadCachedModel('wasm-cpu') : downloadAndStart('wasm-cpu')
                  }
                  disabled={!capabilities.opfsSupported}
                  className="inline-flex min-h-[44px] items-center rounded-lg border border-[var(--border-subtle)] px-4 py-2 text-sm font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
                >
                  Use CPU / WASM
                </button>
              )}

              {cacheCorruptOrIncomplete && (
                <button
                  type="button"
                  onClick={() => void clearModelCacheOnly()}
                  className="inline-flex min-h-[44px] items-center rounded-lg border border-[var(--border-subtle)] px-4 py-2 text-sm font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
                >
                  Clear incomplete cache
                </button>
              )}
            </>
          ) : (
            <button
              type="button"
              onClick={() => abortLoadOrGeneration()}
              className="inline-flex min-h-[44px] items-center gap-2 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-4 py-2 text-sm font-medium text-[var(--text-primary)] hover:bg-[var(--bg-muted)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
            >
              <X className="h-4 w-4" />
              <span>Cancel</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            className="inline-flex min-h-[44px] items-center rounded-lg border border-[var(--border-subtle)] px-4 py-2 text-sm font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
          >
            Settings
          </button>
        </div>

        <div className="mt-5 flex flex-wrap items-center gap-x-4 gap-y-1.5 border-t border-[var(--border-subtle)] pt-4 text-xs text-[var(--text-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <ShieldCheck className="h-3.5 w-3.5" />
            Verified SHA-256 weights
          </span>
          <span aria-hidden="true" className="hidden sm:inline">·</span>
          <span className="inline-flex items-center gap-1.5">
            <WifiOff className="h-3.5 w-3.5" />
            Works offline after setup
          </span>
          <span aria-hidden="true" className="hidden sm:inline">·</span>
          <span className="font-mono">commit {BORIS2_THINK_MANIFEST.commit.slice(0, 7)}</span>
        </div>
      </div>
    </div>
  );
}
