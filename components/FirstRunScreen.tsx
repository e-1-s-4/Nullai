'use client';

import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  HardDrive,
  ShieldCheck,
  WifiOff,
  X,
} from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useAppStore } from '../lib/store/app-store';
import { formatBytes, getModelManifest, MODEL_LIST } from '../lib/model/manifest';
import { NullMark } from './NullMark';

export function FirstRunScreen() {
  const {
    activeModelId,
    preferredBackend,
    cachedModels,
    modelCached,
    cacheCorruptOrIncomplete,
    partialCacheBytes,
    quotaInfo,
    capabilities,
    isDownloadingOrLoading,
    loadProgress,
    runtimeError,
    multiTabConflict,
    selectActiveModel,
    updateSettings,
    downloadAndStart,
    loadCachedModel,
    clearModelCacheOnly,
    abortLoadOrGeneration,
    setSettingsOpen,
  } = useAppStore(
    useShallow((s) => ({
      activeModelId: s.settings.activeModelId,
      preferredBackend: s.settings.preferredBackend,
      cachedModels: s.cachedModels,
      modelCached: s.modelCached,
      cacheCorruptOrIncomplete: s.cacheCorruptOrIncomplete,
      partialCacheBytes: s.partialCacheBytes,
      quotaInfo: s.quotaInfo,
      capabilities: s.capabilities,
      isDownloadingOrLoading: s.isDownloadingOrLoading,
      loadProgress: s.loadProgress,
      runtimeError: s.runtimeError,
      multiTabConflict: s.multiTabConflict,
      selectActiveModel: s.selectActiveModel,
      updateSettings: s.updateSettings,
      downloadAndStart: s.downloadAndStart,
      loadCachedModel: s.loadCachedModel,
      clearModelCacheOnly: s.clearModelCacheOnly,
      abortLoadOrGeneration: s.abortLoadOrGeneration,
      setSettingsOpen: s.setSettingsOpen,
    }))
  );

  const activeManifest = getModelManifest(activeModelId);
  const totalBytes = loadProgress?.totalBytes || activeManifest.totalDownloadBytes;
  const loadedBytes = loadProgress?.loadedBytes || 0;
  const pct = totalBytes > 0 ? Math.min(100, Math.round((loadedBytes / totalBytes) * 100)) : 0;

  const formatEta = (sec?: number) => {
    if (!sec || !Number.isFinite(sec)) return null;
    if (sec < 60) return `${Math.ceil(sec)}s left`;
    const mins = Math.floor(sec / 60);
    const rem = Math.ceil(sec % 60);
    return `${mins}m ${rem}s left`;
  };

  const supportsSelectedWebGpu = Boolean(
    capabilities?.hasWebGpu &&
      (activeManifest.architecture.modelType === 'klm' || capabilities?.hasFullBorisWebGpu)
  );

  return (
    <div className="mx-auto my-auto flex w-full max-w-[980px] flex-col px-4 py-6 sm:px-6 sm:py-10">
      <div className="mb-6 flex items-center gap-3 sm:mb-8">
        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-primary)]">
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

      <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 sm:p-6">
        <h2 className="text-base font-semibold text-balance text-[var(--text-primary)]">
          Choose a local model
        </h2>
        <p className="mt-1.5 text-sm leading-relaxed text-[var(--text-secondary)]">
          Null AI runs OpenCerebral&apos;s <strong>Boris-2-Think</strong> &amp;{' '}
          <strong>Boris-2</strong> and MinimaLabs&apos; <strong>KLM 1.6</strong> &amp;{' '}
          <strong>KLM 1.6 Chat</strong> completely inside your browser via WebGPU or WebAssembly —
          each preconfigured with its Hugging Face recommended sampling settings.
        </p>

        {/* Four-model selector cards */}
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4" role="radiogroup" aria-label="Select local model">
          {MODEL_LIST.map((m) => {
            const selected = activeModelId === m.id;
            const c = cachedModels[m.id];
            const isCached = Boolean(c?.ready);
            const rec = m.recommendedSettings;
            return (
              <button
                key={m.id}
                type="button"
                role="radio"
                aria-checked={selected}
                disabled={isDownloadingOrLoading}
                onClick={() => void selectActiveModel(m.id)}
                className={`flex flex-col rounded-xl border p-3.5 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:opacity-60 ${
                  selected
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-canvas)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-muted)]'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-[var(--text-primary)]">
                    {m.displayName}
                  </span>
                  <span
                    className={`inline-flex shrink-0 items-center gap-1 font-mono text-[11px] font-medium tabular-nums ${
                      isCached
                        ? 'text-emerald-700 dark:text-emerald-400'
                        : 'text-[var(--text-muted)]'
                    }`}
                  >
                    {isCached && <CheckCircle2 className="h-3 w-3" />}
                    {isCached ? 'Cached' : formatBytes(m.totalDownloadBytes)}
                  </span>
                </div>
                <div className="mt-0.5 text-[11px] font-mono text-[var(--text-muted)]">
                  {m.paramLabel} ·{' '}
                  {m.supportsChatML
                    ? m.id === 'klm-1.6-chat'
                      ? 'AttnRes · ChatML'
                      : 'ChatML'
                    : m.id === 'klm-1.6'
                      ? 'AttnRes · Continuation'
                      : 'Continuation'}
                </div>
                <p className="mt-1.5 flex-1 text-xs leading-snug text-[var(--text-secondary)]">
                  {m.description}
                </p>
                <div className="mt-2.5 border-t border-[var(--border-subtle)] pt-2 font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                  HF:{' '}
                  {rec.doSample
                    ? `temp ${rec.temperature} · p ${rec.topP}`
                    : 'greedy (do_sample=False)'}{' '}
                  · max {rec.maxNewTokens}
                </div>
              </button>
            );
          })}
        </div>

        <dl className="mt-5 grid grid-cols-2 gap-4 border-t border-[var(--border-subtle)] pt-5 text-sm sm:grid-cols-3">
          <div>
            <dt className="text-xs text-[var(--text-muted)]">Download size</dt>
            <dd className="mt-0.5 font-medium tabular-nums text-[var(--text-primary)]">
              {formatBytes(activeManifest.totalDownloadBytes)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-[var(--text-muted)]">Precision</dt>
            <dd className="mt-0.5 font-medium text-[var(--text-primary)]">FP32 (exact)</dd>
          </div>
          <div className="col-span-2 sm:col-span-1">
            <dt className="text-xs text-[var(--text-muted)]">Detected runtime</dt>
            <dd className="mt-0.5 font-medium text-[var(--text-primary)]">
              {supportsSelectedWebGpu
                ? 'WebGPU available'
                : capabilities?.hasWebGpu
                  ? 'CPU / WASM (GPU <64 MiB buffer)'
                  : capabilities?.hasWebGpuApi
                    ? 'CPU / WASM (no GPU adapter)'
                    : 'CPU / WASM fallback'}
            </dd>
          </div>
        </dl>

        <div className="mt-4 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3.5 py-2.5 text-xs text-[var(--text-secondary)]">
          <div className="font-medium text-[var(--text-primary)]">
            {activeManifest.displayName} notes
          </div>
          <ul className="mt-1 list-disc space-y-0.5 pl-4 leading-relaxed">
            {activeManifest.limitations.map((note, idx) => (
              <li key={idx}>{note}</li>
            ))}
          </ul>
        </div>

        {capabilities && !capabilities.isChromiumDesktopLikely && (
          <div className="mt-4 flex items-start gap-2.5 border-t border-[var(--border-subtle)] pt-3.5 text-xs text-[var(--text-secondary)]">
            <Cpu className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-primary)]" />
            <span>
              Primary verified targets are desktop Chrome and Edge. Your current browser can still run
              capability detection and CPU/WASM fallback, though performance may be slower.
            </span>
          </div>
        )}

        {capabilities && !capabilities.opfsSupported && (
          <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-red-300 bg-red-500/8 px-3 py-2.5 text-xs text-red-900 dark:border-red-900/60 dark:text-red-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              Origin Private File System (OPFS) is unavailable in this context. Secure HTTPS or
              localhost in Chrome/Edge is required to store the{' '}
              {formatBytes(activeManifest.totalDownloadBytes)} model locally.
            </span>
          </div>
        )}

        {quotaInfo?.lowSpaceWarning && (
          <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-amber-300 bg-amber-500/8 px-3 py-2.5 text-xs text-amber-900 dark:border-amber-900/60 dark:text-amber-200">
            <HardDrive className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              Low browser storage space ({formatBytes(quotaInfo.availableBytes)} available). At least{' '}
              {formatBytes(Math.ceil(activeManifest.totalDownloadBytes * 1.25))} of free quota is
              recommended for {activeManifest.displayName}.
            </span>
          </div>
        )}

        {cacheCorruptOrIncomplete && !isDownloadingOrLoading && (
          <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-amber-300 bg-amber-500/8 px-3 py-2.5 text-xs text-amber-900 dark:border-amber-900/60 dark:text-amber-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              {partialCacheBytes > 0
                ? `Found an interrupted download for ${activeManifest.displayName} (${formatBytes(partialCacheBytes)} saved in OPFS). Click below to resume and verify.`
                : `Cached ${activeManifest.displayName} files appear incomplete or evicted. Click below to re-download and verify integrity.`}
            </span>
          </div>
        )}

        {runtimeError && (
          <div
            role="alert"
            className="mt-4 flex items-start gap-2.5 rounded-lg border border-red-300 bg-red-500/8 px-3 py-2.5 text-xs text-red-900 dark:border-red-900/60 dark:text-red-200"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div className="flex-1">
              <p className="font-medium">{multiTabConflict ? 'Active in another tab' : 'Setup error'}</p>
              <p className="mt-0.5">{runtimeError}</p>
            </div>
          </div>
        )}

        {isDownloadingOrLoading && loadProgress && (
          <div className="mt-5 border-t border-[var(--border-subtle)] pt-4">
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
              className="mt-2 h-2 w-full overflow-hidden rounded-sm bg-[var(--border-subtle)]"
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

        <div className="mt-6 flex flex-col items-stretch gap-2.5 sm:flex-row sm:flex-wrap sm:items-center sm:gap-3">
          {!isDownloadingOrLoading ? (
            <>
              <button
                type="button"
                onClick={() =>
                  modelCached
                    ? void loadCachedModel(preferredBackend, activeManifest.id)
                    : void downloadAndStart(preferredBackend, activeManifest.id)
                }
                disabled={capabilities ? !capabilities.opfsSupported : false}
                className="inline-flex min-h-[44px] items-center justify-center gap-2 rounded-lg bg-[var(--accent)] px-5 py-2.5 text-sm font-medium text-[var(--accent-fg)] transition-colors hover:bg-[var(--accent-hover)] disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
              >
                <Download className="h-4 w-4" />
                <span>
                  {modelCached
                    ? `Load ${activeManifest.displayName}`
                    : partialCacheBytes > 0
                      ? `Resume ${activeManifest.displayName}`
                      : `Download ${activeManifest.displayName}`}
                </span>
              </button>

              {supportsSelectedWebGpu && preferredBackend !== 'wasm-cpu' && (
                <button
                  type="button"
                  onClick={() => {
                    void updateSettings({ preferredBackend: 'wasm-cpu' }).then(() =>
                      modelCached
                        ? loadCachedModel('wasm-cpu', activeManifest.id)
                        : downloadAndStart('wasm-cpu', activeManifest.id)
                    );
                  }}
                  disabled={!capabilities?.opfsSupported}
                  className="inline-flex min-h-[44px] items-center justify-center rounded-lg border border-[var(--border-subtle)] px-4 py-2 text-sm font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
                >
                  Use CPU / WASM
                </button>
              )}

              {cacheCorruptOrIncomplete && (
                <button
                  type="button"
                  onClick={() => void clearModelCacheOnly(activeManifest.id)}
                  className="inline-flex min-h-[44px] items-center justify-center rounded-lg border border-[var(--border-subtle)] px-4 py-2 text-sm font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
                >
                  Clear incomplete cache
                </button>
              )}
            </>
          ) : (
            <button
              type="button"
              onClick={() => void abortLoadOrGeneration()}
              className="inline-flex min-h-[44px] items-center justify-center gap-2 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-4 py-2 text-sm font-medium text-[var(--text-primary)] hover:bg-[var(--bg-muted)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
            >
              <X className="h-4 w-4" />
              <span>Cancel</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            className="inline-flex min-h-[44px] items-center justify-center rounded-lg border border-[var(--border-subtle)] px-4 py-2 text-sm font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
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
          <span className="font-mono">
            {activeManifest.displayName} ({activeManifest.commit.slice(0, 7)})
          </span>
        </div>
      </div>
    </div>
  );
}
