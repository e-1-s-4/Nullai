'use client';

import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { CheckCircle2, Download, Trash2, X } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useAppStore } from '../lib/store/app-store';
import {
  resolveGenerationSettings,
  type AccentId,
  type FontSizeId,
  type PreferredBackend,
  type ThemeMode,
} from '../lib/chat/db';
import {
  formatBytes,
  getModelManifest,
  MODEL_LIST,
  type ModelId,
  type SettingProvenance,
} from '../lib/model/manifest';

function provenanceLabel(prov: SettingProvenance, usingRecommended: boolean): string {
  if (!usingRecommended) return 'Custom';
  if (prov === 'generation_config') return 'HF generation_config';
  if (prov === 'model_card') return 'HF Model Card';
  return 'App Default';
}

export function SettingsModal() {
  const {
    settingsOpen,
    setSettingsOpen,
    settings,
    updateSettings,
    switchBackend,
    resetModelSettingsToRecommended,
    applyGenerationConfigPreset,
    resetSettings,
    cachedModels,
    quotaInfo,
    capabilities,
    engineStatus,
    isDownloadingOrLoading,
    isGenerating,
    selectActiveModel,
    downloadAndStart,
    loadCachedModel,
    clearModelCacheOnly,
    deleteAllUserData,
    exportAllJson,
  } = useAppStore(
    useShallow((s) => ({
      settingsOpen: s.settingsOpen,
      setSettingsOpen: s.setSettingsOpen,
      settings: s.settings,
      updateSettings: s.updateSettings,
      switchBackend: s.switchBackend,
      resetModelSettingsToRecommended: s.resetModelSettingsToRecommended,
      applyGenerationConfigPreset: s.applyGenerationConfigPreset,
      resetSettings: s.resetSettings,
      cachedModels: s.cachedModels,
      quotaInfo: s.quotaInfo,
      capabilities: s.capabilities,
      engineStatus: s.engineStatus,
      isDownloadingOrLoading: s.isDownloadingOrLoading,
      isGenerating: s.isGenerating,
      selectActiveModel: s.selectActiveModel,
      downloadAndStart: s.downloadAndStart,
      loadCachedModel: s.loadCachedModel,
      clearModelCacheOnly: s.clearModelCacheOnly,
      deleteAllUserData: s.deleteAllUserData,
      exportAllJson: s.exportAllJson,
    }))
  );

  const [confirmDeleteAll, setConfirmDeleteAll] = useState(false);
  const [cacheNotice, setCacheNotice] = useState<string | null>(null);
  const [multiTurnDraft, setMultiTurnDraft] = useState<string | null>(null);
  const [seedDraft, setSeedDraft] = useState<string | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);

  const closeSettings = React.useCallback(() => {
    setConfirmDeleteAll(false);
    setCacheNotice(null);
    setMultiTurnDraft(null);
    setSeedDraft(null);
    setSettingsOpen(false);
  }, [setSettingsOpen]);

  useEffect(() => {
    if (!settingsOpen) {
      if (prevFocusRef.current && document.contains(prevFocusRef.current)) {
        prevFocusRef.current.focus();
      }
      prevFocusRef.current = null;
      return;
    }
    prevFocusRef.current = document.activeElement as HTMLElement | null;
    const focusTimer = setTimeout(() => closeBtnRef.current?.focus(), 10);

    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        closeSettings();
        return;
      }
      if (e.key === 'Tab' && dialogRef.current) {
        const focusable = Array.from(
          dialogRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]), input:not([disabled]), textarea:not([disabled]), select:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])'
          )
        );
        if (focusable.length === 0) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      clearTimeout(focusTimer);
      window.removeEventListener('keydown', onKey);
    };
  }, [settingsOpen, closeSettings]);

  const activeManifest = getModelManifest(settings.activeModelId);
  const resolvedGen = resolveGenerationSettings(settings, activeManifest.id);
  const isGreedy = !resolvedGen.doSample || resolvedGen.temperature === 0;
  const gcDefaults = activeManifest.recommendedSettings.generationConfigDefaults;
  const hasSeparateGenConfigProfile =
    gcDefaults.doSample !== activeManifest.recommendedSettings.doSample ||
    gcDefaults.temperature !== activeManifest.recommendedSettings.temperature ||
    gcDefaults.topP !== activeManifest.recommendedSettings.topP ||
    gcDefaults.repetitionPenalty !== activeManifest.recommendedSettings.repetitionPenalty ||
    gcDefaults.maxNewTokens !== activeManifest.recommendedSettings.maxNewTokens;
  const anyModelCached = MODEL_LIST.some(
    (m) => cachedModels[m.id]?.ready || (cachedModels[m.id]?.partialBytes ?? 0) > 0
  );
  const supportsSelectedWebGpu = Boolean(
    capabilities?.hasWebGpu &&
      (activeManifest.architecture.modelType === 'klm' || capabilities?.hasFullBorisWebGpu)
  );

  return (
    <AnimatePresence>
      {settingsOpen && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.14 }}
          className="fixed inset-0 z-50 flex items-end justify-center bg-black/60 p-0 backdrop-blur-[1px] sm:items-center sm:p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="settings-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) closeSettings();
          }}
        >
          <motion.div
            ref={dialogRef}
            initial={{ opacity: 0, scale: 0.98, y: 12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.98, y: 12 }}
            transition={{ duration: 0.14 }}
            className="flex max-h-[92dvh] w-full max-w-lg flex-col overflow-hidden rounded-t-2xl border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-2xl sm:max-h-[88vh] sm:rounded-xl"
          >
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-3 sm:px-5">
              <h2 id="settings-title" className="text-base font-semibold text-[var(--text-primary)]">
                Settings
              </h2>
              <button
                ref={closeBtnRef}
                type="button"
                onClick={closeSettings}
                aria-label="Close settings"
                className="inline-flex h-10 w-10 items-center justify-center rounded-md text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex-1 space-y-6 overflow-y-auto px-4 py-5 pb-[max(1.25rem,env(safe-area-inset-bottom))] text-sm sm:px-5">
              {/* Models & Comparison */}
              <section>
                <h3 className="text-xs font-semibold text-[var(--text-muted)]">
                  Models &amp; Side-by-Side Comparison
                </h3>
                <div className="mt-3 space-y-2.5">
                  {MODEL_LIST.map((m) => {
                    const c = cachedModels[m.id];
                    const isActive = settings.activeModelId === m.id;
                    const isLoaded =
                      engineStatus.state === 'ready' && engineStatus.modelId === m.id;
                    const mResolved = resolveGenerationSettings(settings, m.id);
                    return (
                      <div
                        key={m.id}
                        className={`rounded-lg border p-3 text-xs ${
                          isActive
                            ? 'border-[var(--accent)] bg-[var(--accent-soft)]/50'
                            : 'border-[var(--border-subtle)] bg-[var(--bg-canvas)]'
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div>
                            <div className="flex flex-wrap items-center gap-1.5 font-semibold text-[var(--text-primary)]">
                              <span>{m.displayName}</span>
                              <span
                                className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                                  mResolved.modified
                                    ? 'bg-amber-500/15 text-amber-800 dark:text-amber-300'
                                    : 'bg-[var(--bg-muted)] text-[var(--text-muted)]'
                                }`}
                              >
                                {mResolved.modified ? 'Modified' : 'HF Preset'}
                              </span>
                              {isLoaded && (
                                <span className="font-mono text-[11px] font-medium text-emerald-700 dark:text-emerald-400">
                                  · Loaded
                                </span>
                              )}
                            </div>
                            <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                              {m.paramLabel} · {formatBytes(m.totalDownloadBytes)}
                            </div>
                            <div className="mt-1 font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                              HF:{' '}
                              {m.recommendedSettings.doSample
                                ? `sample temp ${m.recommendedSettings.temperature} · top_p ${m.recommendedSettings.topP}`
                                : 'greedy (do_sample=False)'}{' '}
                              · rep {m.recommendedSettings.repetitionPenalty} · max{' '}
                              {m.recommendedSettings.maxNewTokens}
                            </div>
                          </div>
                          <div className="flex items-center gap-1.5">
                            {!isActive && (
                              <button
                                type="button"
                                disabled={isDownloadingOrLoading}
                                onClick={() => void selectActiveModel(m.id)}
                                className="min-h-8 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1 font-medium text-[var(--text-primary)] hover:bg-[var(--bg-muted)] disabled:opacity-40"
                              >
                                Use
                              </button>
                            )}
                            {c?.ready ? (
                              <>
                                {!isLoaded && isActive && (
                                  <button
                                    type="button"
                                    disabled={isDownloadingOrLoading}
                                    onClick={() => void loadCachedModel(settings.preferredBackend, m.id)}
                                    className="min-h-8 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1 font-medium text-[var(--text-primary)] hover:bg-[var(--bg-muted)]"
                                  >
                                    Load
                                  </button>
                                )}
                                <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-400">
                                  <CheckCircle2 className="h-3.5 w-3.5" />
                                  <span>Cached</span>
                                </span>
                                <button
                                  type="button"
                                  onClick={() =>
                                    void clearModelCacheOnly(m.id).then(() =>
                                      setCacheNotice(`Cleared ${m.displayName} OPFS cache.`)
                                    )
                                  }
                                  aria-label={`Clear ${m.displayName} cache`}
                                  className="rounded p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-muted)] hover:text-red-600"
                                >
                                  <Trash2 className="h-3.5 w-3.5" />
                                </button>
                              </>
                            ) : (
                              <button
                                type="button"
                                disabled={isDownloadingOrLoading}
                                onClick={() => void downloadAndStart(settings.preferredBackend, m.id)}
                                className="inline-flex min-h-8 items-center gap-1 rounded bg-[var(--accent)] px-2.5 py-1 font-medium text-[var(--accent-fg)] hover:bg-[var(--accent-hover)] disabled:opacity-40"
                              >
                                <Download className="h-3 w-3" />
                                <span>Download</span>
                              </button>
                            )}
                          </div>
                        </div>
                      </div>
                    );
                  })}

                  <div className="flex flex-col gap-2 pt-1 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
                    <label htmlFor="compare-select" className="text-[var(--text-primary)]">
                      Compare side-by-side with
                    </label>
                    <select
                      id="compare-select"
                      value={settings.compareModelId ?? ''}
                      onChange={(e) =>
                        void updateSettings({
                          compareModelId: (e.target.value || null) as ModelId | null,
                        })
                      }
                      className="min-h-9 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-xs text-[var(--text-primary)]"
                    >
                      <option value="">Disabled</option>
                      {MODEL_LIST.filter((m) => m.id !== settings.activeModelId).map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.displayName}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex flex-col gap-2 pt-1 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
                    <div>
                      <span className="text-[var(--text-primary)]">Inference backend</span>
                      <span className="block text-[11px] text-[var(--text-muted)]">
                        {supportsSelectedWebGpu
                          ? `Both WebGPU and CPU / WASM SIMD are available (${
                              engineStatus.backend
                                ? `active: ${engineStatus.backend === 'webgpu' ? 'WebGPU' : 'CPU / WASM'}`
                                : 'idle'
                            }).`
                          : capabilities?.hasWebGpu
                            ? `GPU buffer limit is under 64 MiB; ${activeManifest.displayName} runs on CPU / WASM SIMD (KLM 1.6 supports WebGPU).`
                            : 'WebGPU unavailable here; running on CPU / WASM SIMD.'}
                      </span>
                    </div>
                    <div
                      role="group"
                      aria-label="Inference backend"
                      className="inline-flex self-start rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5 sm:self-auto"
                    >
                      {(
                        [
                          ['auto', 'Auto', false],
                          ['webgpu', 'WebGPU', !supportsSelectedWebGpu],
                          ['wasm-cpu', 'CPU / WASM', false],
                        ] as Array<[PreferredBackend, string, boolean]>
                      ).map(([mode, label, unsupported]) => (
                        <button
                          key={mode}
                          type="button"
                          disabled={isDownloadingOrLoading || isGenerating || unsupported}
                          aria-pressed={settings.preferredBackend === mode}
                          title={
                            unsupported
                              ? `${activeManifest.displayName} cannot use WebGPU on this device`
                              : undefined
                          }
                          onClick={() => void switchBackend(mode)}
                          className={`min-h-8 rounded-md px-2.5 text-xs font-medium whitespace-nowrap disabled:cursor-not-allowed disabled:opacity-45 ${
                            settings.preferredBackend === mode
                              ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
                    <div>
                      <span className="text-[var(--text-primary)]">
                        Base model prompt mode ({activeManifest.supportsChatML ? 'Boris-2 / KLM 1.6' : activeManifest.displayName})
                      </span>
                      <span className="block text-[11px] text-[var(--text-muted)]">
                        {activeManifest.supportsChatML
                          ? 'Applies to base models; select Boris-2 or KLM 1.6 to switch between native Continuation and Q&A.'
                          : 'Continuation is the native HF default; Q&A adds a User/Assistant wrapper.'}
                      </span>
                    </div>
                    <div className="inline-flex self-start rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5 sm:self-auto">
                      {(
                        [
                          ['qa', 'Q&A'],
                          ['completion', 'Continuation'],
                        ] as const
                      ).map(([mode, label]) => (
                        <button
                          key={mode}
                          type="button"
                          disabled={activeManifest.supportsChatML}
                          aria-pressed={resolvedGen.boris2PromptMode === mode}
                          onClick={() => void updateSettings({ boris2PromptMode: mode })}
                          className={`min-h-8 rounded-md px-2.5 text-xs font-medium whitespace-nowrap disabled:cursor-not-allowed disabled:opacity-45 ${
                            resolvedGen.boris2PromptMode === mode
                              ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </section>

              {/* Reasoning & Tools */}
              <section className="border-t border-[var(--border-subtle)] pt-5">
                <h3 className="text-xs font-semibold text-[var(--text-muted)]">
                  Reasoning &amp; Tools
                </h3>
                <div className="mt-3 space-y-2.5">
                  <label className="flex items-center justify-between gap-4">
                    <span className="text-[var(--text-primary)]">
                      Enable reasoning (&lt;think&gt;)
                      {!activeManifest.isReasoningModel && (
                        <span className="block text-[11px] text-[var(--text-muted)]">
                          Supported on reasoning models (Boris-2-Think, KLM 1.6 Chat);{' '}
                          {activeManifest.displayName} is a base continuation model.
                        </span>
                      )}
                    </span>
                    <input
                      type="checkbox"
                      disabled={!activeManifest.isReasoningModel}
                      checked={resolvedGen.reasoningEnabled}
                      onChange={(e) =>
                        void updateSettings({ reasoningEnabled: e.target.checked })
                      }
                      className="h-4 w-4 shrink-0 accent-[var(--accent)] disabled:opacity-45"
                    />
                  </label>
                  <label className="flex items-center justify-between gap-4">
                    <span className="text-[var(--text-primary)]">Keep reasoning in history</span>
                    <input
                      type="checkbox"
                      checked={settings.keepReasoning}
                      onChange={(e) =>
                        void updateSettings({ keepReasoning: e.target.checked })
                      }
                      className="h-4 w-4 shrink-0 accent-[var(--accent)]"
                    />
                  </label>
                  <label className="flex items-center justify-between gap-4">
                    <span className="text-[var(--text-primary)]">Expand thinking by default</span>
                    <input
                      type="checkbox"
                      checked={settings.expandThinkingByDefault}
                      onChange={(e) =>
                        void updateSettings({ expandThinkingByDefault: e.target.checked })
                      }
                      className="h-4 w-4 shrink-0 accent-[var(--accent)]"
                    />
                  </label>

                  <div className="space-y-3 pt-2 text-xs">
                    <div>
                      <div className="mb-1.5 text-[11px] font-medium text-[var(--text-muted)]">
                        Local Offline Tools (100% on-device)
                      </div>
                      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                        {(
                          [
                            { key: 'toolCalculator', label: 'Calculator', val: settings.toolCalculator },
                            { key: 'toolClock', label: 'Clock / timezone', val: settings.toolClock },
                          ] as const
                        ).map((tool) => (
                          <label
                            key={tool.key}
                            className="flex items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-2"
                          >
                            <span className="text-[var(--text-primary)]">{tool.label}</span>
                            <input
                              type="checkbox"
                              checked={tool.val}
                              onChange={(e) =>
                                void updateSettings({ [tool.key]: e.target.checked })
                              }
                              className="h-3.5 w-3.5 accent-[var(--accent)]"
                            />
                          </label>
                        ))}
                      </div>
                    </div>

                    <div>
                      <div className="mb-1.5 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                        <span className="font-medium">Optional Internet Tools (Off by default)</span>
                        <span>Direct browser CORS</span>
                      </div>
                      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                        {(
                          [
                            { key: 'toolSearch', label: 'Web search', val: settings.toolSearch },
                            { key: 'toolWebPage', label: 'Read web pages', val: settings.toolWebPage },
                            { key: 'toolWeather', label: 'Weather forecast', val: settings.toolWeather },
                          ] as const
                        ).map((tool) => (
                          <label
                            key={tool.key}
                            className="flex items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-2"
                          >
                            <span className="text-[var(--text-primary)]">{tool.label}</span>
                            <input
                              type="checkbox"
                              checked={tool.val}
                              onChange={(e) =>
                                void updateSettings({ [tool.key]: e.target.checked })
                              }
                              className="h-3.5 w-3.5 accent-[var(--accent)]"
                            />
                          </label>
                        ))}
                      </div>
                      <p className="mt-1.5 text-[11px] leading-snug text-[var(--text-muted)]">
                        Web search (Wikipedia / DuckDuckGo) and Weather (Open-Meteo) query public endpoints directly from your browser; some websites block direct page fetches via CORS.
                      </p>
                    </div>
                  </div>
                </div>
              </section>

              {/* Agent Swarm */}
              <section className="border-t border-[var(--border-subtle)] pt-5">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-semibold text-[var(--text-muted)]">
                    Agent Swarm Mode
                  </h3>
                  <input
                    type="checkbox"
                    aria-label="Enable Agent Swarm"
                    checked={settings.agentMode}
                    onChange={(e) => void updateSettings({ agentMode: e.target.checked })}
                    className="h-4 w-4 accent-[var(--accent)]"
                  />
                </div>
                <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-secondary)]">
                  Generates multiple candidate trajectories, routes tool decisions, deduplicates
                  answers, and runs bidirectional model judgment to pick the strongest reply.
                </p>
                <div className="mt-3 space-y-2.5">
                  <div>
                    <label
                      htmlFor="swarm-count"
                      className="flex items-center justify-between text-xs text-[var(--text-primary)]"
                    >
                      <span>Swarm candidates</span>
                      <span className="font-mono tabular-nums text-[var(--text-muted)]">
                        {settings.agentInstances}
                      </span>
                    </label>
                    <input
                      id="swarm-count"
                      type="range"
                      min={2}
                      max={20}
                      step={1}
                      disabled={!settings.agentMode}
                      value={settings.agentInstances}
                      onChange={(e) =>
                        void updateSettings({ agentInstances: parseInt(e.target.value, 10) })
                      }
                      className="mt-1.5 w-full accent-[var(--accent)] disabled:opacity-40"
                    />
                  </div>
                  <label className="flex items-center justify-between gap-4 text-xs">
                    <span
                      className={
                        settings.agentMode ? 'text-[var(--text-primary)]' : 'text-[var(--text-muted)]'
                      }
                    >
                      Save full trajectory trace
                    </span>
                    <input
                      type="checkbox"
                      disabled={!settings.agentMode}
                      checked={settings.agentTrace}
                      onChange={(e) => void updateSettings({ agentTrace: e.target.checked })}
                      className="h-3.5 w-3.5 accent-[var(--accent)] disabled:opacity-40"
                    />
                  </label>
                </div>
              </section>

              {/* Appearance */}
              <section className="border-t border-[var(--border-subtle)] pt-5">
                <h3 className="text-xs font-semibold text-[var(--text-muted)]">
                  Appearance
                </h3>
                <div className="mt-3 space-y-3">
                  <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
                    <span className="text-[var(--text-primary)]">Theme</span>
                    <div className="inline-flex self-start rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5 sm:self-auto">
                      {(['light', 'dark', 'system'] as ThemeMode[]).map((t) => (
                        <button
                          key={t}
                          type="button"
                          aria-pressed={settings.theme === t}
                          onClick={() => void updateSettings({ theme: t })}
                          className={`min-h-9 rounded-md px-3 text-xs font-medium capitalize whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[var(--accent)] ${
                            settings.theme === t
                              ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                          }`}
                        >
                          {t}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
                    <span className="text-[var(--text-primary)]">Accent</span>
                    <div className="inline-flex flex-wrap self-start rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5 sm:self-auto">
                      {(['slate', 'emerald', 'indigo', 'amber'] as AccentId[]).map((a) => (
                        <button
                          key={a}
                          type="button"
                          aria-pressed={settings.accent === a}
                          onClick={() => void updateSettings({ accent: a })}
                          className={`min-h-9 rounded-md px-2.5 text-xs font-medium capitalize whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[var(--accent)] ${
                            settings.accent === a
                              ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                          }`}
                        >
                          {a}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
                    <span className="text-[var(--text-primary)]">Font size</span>
                    <div className="inline-flex self-start rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5 sm:self-auto">
                      {([
                        ['sm', 'Small'],
                        ['md', 'Medium'],
                        ['lg', 'Large'],
                      ] as Array<[FontSizeId, string]>).map(([fs, label]) => (
                        <button
                          key={fs}
                          type="button"
                          aria-pressed={settings.fontSize === fs}
                          onClick={() => void updateSettings({ fontSize: fs })}
                          className={`min-h-9 rounded-md px-2.5 text-xs font-medium whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[var(--accent)] ${
                            settings.fontSize === fs
                              ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </section>

              {/* Generation */}
              <section className="border-t border-[var(--border-subtle)] pt-5">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-xs font-semibold text-[var(--text-muted)]">
                    Generation (FP32)
                  </h3>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                      resolvedGen.modified
                        ? 'bg-amber-500/15 text-amber-800 dark:text-amber-300'
                        : 'bg-[var(--bg-muted)] text-[var(--text-muted)]'
                    }`}
                  >
                    {resolvedGen.modified ? 'Modified' : 'HF Preset'}
                  </span>
                </div>
                <div className="mt-3 space-y-4">
                  <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3 text-xs">
                    <label className="flex items-center justify-between gap-3">
                      <div>
                        <span className="font-medium text-[var(--text-primary)]">
                          Use Hugging Face recommended settings per model
                        </span>
                        <p className="mt-0.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                          {activeManifest.recommendedSettings.notes}
                        </p>
                      </div>
                      <input
                        type="checkbox"
                        checked={settings.useRecommendedSettings}
                        onChange={(e) =>
                          void updateSettings({ useRecommendedSettings: e.target.checked })
                        }
                        className="h-4 w-4 shrink-0 accent-[var(--accent)]"
                      />
                    </label>
                    <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-2">
                      <span className="font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                        {resolvedGen.modified ? 'Custom' : 'HF Preset'} ({activeManifest.shortName}):{' '}
                        {isGreedy
                          ? 'greedy'
                          : `sample t=${resolvedGen.temperature} p=${resolvedGen.topP}`}
                        {resolvedGen.topK > 0 ? ` k=${resolvedGen.topK}` : ''} · rep=
                        {resolvedGen.repetitionPenalty} · max={resolvedGen.maxNewTokens}
                        {resolvedGen.seed !== null ? ` · seed=${resolvedGen.seed}` : ''}
                      </span>
                      <div className="flex flex-wrap items-center gap-3">
                        {hasSeparateGenConfigProfile && (
                          <button
                            type="button"
                            onClick={() => void applyGenerationConfigPreset(activeManifest.id)}
                            className="font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:underline"
                          >
                            Apply HF generation_config (t={gcDefaults.temperature}, max={gcDefaults.maxNewTokens})
                          </button>
                        )}
                        {settings.useRecommendedSettings ? (
                          <button
                            type="button"
                            onClick={() => void updateSettings({ useRecommendedSettings: false })}
                            className="font-medium text-[var(--accent)] hover:underline"
                          >
                            Customize manually
                          </button>
                        ) : (
                          <button
                            type="button"
                            onClick={() => void resetModelSettingsToRecommended(activeManifest.id)}
                            className="font-medium text-[var(--accent)] hover:underline"
                          >
                            Reset {activeManifest.shortName} to HF Model Card
                          </button>
                        )}
                      </div>
                    </div>
                  </div>

                  <div>
                    <label
                      htmlFor="sys-prompt"
                      className="block text-sm text-[var(--text-primary)]"
                    >
                      System prompt (optional)
                    </label>
                    <textarea
                      id="sys-prompt"
                      rows={2}
                      value={settings.systemPrompt}
                      onChange={(e) => void updateSettings({ systemPrompt: e.target.value })}
                      placeholder="Leave blank for default behavior…"
                      className="mt-1.5 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                    />
                  </div>

                  <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
                    <div>
                      <span className="text-xs font-medium text-[var(--text-primary)]">
                        Decoding strategy{' '}
                        <span className="font-mono text-[10px] font-normal text-[var(--text-muted)]">
                          ({provenanceLabel(activeManifest.recommendedSettings.provenance.doSample, settings.useRecommendedSettings)})
                        </span>
                      </span>
                      <span className="block text-[11px] text-[var(--text-muted)]">
                        Greedy picks the top token deterministically; Sampling uses temperature, top-p, and top-k.
                      </span>
                    </div>
                    <div className="inline-flex self-start rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5 sm:self-auto">
                      <button
                        type="button"
                        disabled={settings.useRecommendedSettings}
                        aria-pressed={isGreedy}
                        onClick={() =>
                          void updateSettings({
                            useRecommendedSettings: false,
                            doSample: false,
                            temperature: 0,
                          })
                        }
                        className={`min-h-8 rounded-md px-2.5 text-xs font-medium whitespace-nowrap disabled:cursor-not-allowed disabled:opacity-45 ${
                          isGreedy
                            ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                            : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                        }`}
                      >
                        Greedy
                      </button>
                      <button
                        type="button"
                        disabled={settings.useRecommendedSettings}
                        aria-pressed={!isGreedy}
                        onClick={() =>
                          void updateSettings({
                            useRecommendedSettings: false,
                            doSample: true,
                            temperature:
                              resolvedGen.temperature > 0
                                ? resolvedGen.temperature
                                : gcDefaults.temperature > 0
                                  ? gcDefaults.temperature
                                  : 0.7,
                          })
                        }
                        className={`min-h-8 rounded-md px-2.5 text-xs font-medium whitespace-nowrap disabled:cursor-not-allowed disabled:opacity-45 ${
                          !isGreedy
                            ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                            : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                        }`}
                      >
                        Sampling
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor="temp-input"
                        className={`flex items-center justify-between text-xs ${
                          settings.useRecommendedSettings
                            ? 'text-[var(--text-muted)]'
                            : 'text-[var(--text-primary)]'
                        }`}
                      >
                        <span>
                          Temperature{' '}
                          <span className="font-mono text-[10px] text-[var(--text-muted)]">
                            ({provenanceLabel(activeManifest.recommendedSettings.provenance.temperature, settings.useRecommendedSettings)})
                          </span>
                        </span>
                        <span className="font-mono tabular-nums text-[var(--text-muted)]">
                          {isGreedy ? '0 (greedy)' : resolvedGen.temperature.toFixed(2)}
                        </span>
                      </label>
                      <input
                        id="temp-input"
                        type="range"
                        min={0}
                        max={1.5}
                        step={0.05}
                        disabled={settings.useRecommendedSettings}
                        value={resolvedGen.temperature}
                        onChange={(e) => {
                          const nextTemp = parseFloat(e.target.value);
                          void updateSettings({
                            temperature: nextTemp,
                            doSample: nextTemp > 0,
                          });
                        }}
                        className="mt-1.5 w-full accent-[var(--accent)] disabled:opacity-40"
                      />
                    </div>

                    <div>
                      <label
                        htmlFor="topp-input"
                        className={`flex items-center justify-between text-xs ${
                          isGreedy || settings.useRecommendedSettings
                            ? 'text-[var(--text-muted)]'
                            : 'text-[var(--text-primary)]'
                        }`}
                      >
                        <span>
                          Top-p{' '}
                          <span className="font-mono text-[10px] text-[var(--text-muted)]">
                            ({provenanceLabel(activeManifest.recommendedSettings.provenance.topP, settings.useRecommendedSettings)})
                          </span>
                        </span>
                        <span className="font-mono tabular-nums">
                          {isGreedy ? 'Disabled (greedy)' : resolvedGen.topP.toFixed(2)}
                        </span>
                      </label>
                      <input
                        id="topp-input"
                        type="range"
                        min={0.1}
                        max={1.0}
                        step={0.05}
                        disabled={isGreedy || settings.useRecommendedSettings}
                        value={resolvedGen.topP}
                        onChange={(e) =>
                          void updateSettings({ topP: parseFloat(e.target.value) })
                        }
                        className="mt-1.5 w-full accent-[var(--accent)] disabled:opacity-40"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor="topk-input"
                        className={`flex items-center justify-between text-xs ${
                          isGreedy || settings.useRecommendedSettings
                            ? 'text-[var(--text-muted)]'
                            : 'text-[var(--text-primary)]'
                        }`}
                      >
                        <span>
                          Top-k{' '}
                          <span className="font-mono text-[10px] text-[var(--text-muted)]">
                            ({provenanceLabel(activeManifest.recommendedSettings.provenance.topK, settings.useRecommendedSettings)})
                          </span>
                        </span>
                        <span className="font-mono tabular-nums text-[var(--text-muted)]">
                          {isGreedy
                            ? 'Disabled (greedy)'
                            : resolvedGen.topK <= 0
                              ? '0 (off)'
                              : resolvedGen.topK}
                        </span>
                      </label>
                      <input
                        id="topk-input"
                        type="range"
                        min={0}
                        max={100}
                        step={5}
                        disabled={isGreedy || settings.useRecommendedSettings}
                        value={resolvedGen.topK}
                        onChange={(e) =>
                          void updateSettings({ topK: parseInt(e.target.value, 10) })
                        }
                        className="mt-1.5 w-full accent-[var(--accent)] disabled:opacity-40"
                      />
                    </div>

                    <div>
                      <label
                        htmlFor="seed-input"
                        className={`flex items-center justify-between text-xs ${
                          isGreedy ? 'text-[var(--text-muted)]' : 'text-[var(--text-primary)]'
                        }`}
                      >
                        <span>Sampling seed</span>
                        <span className="font-mono text-[10px] text-[var(--text-muted)]">
                          {isGreedy
                            ? 'Not used (greedy)'
                            : resolvedGen.seed === null
                              ? 'Random'
                              : `Fixed (${resolvedGen.seed})`}
                        </span>
                      </label>
                      <input
                        id="seed-input"
                        type="number"
                        step={1}
                        disabled={isGreedy}
                        placeholder="Random"
                        value={seedDraft ?? (resolvedGen.seed === null ? '' : String(resolvedGen.seed))}
                        onChange={(e) => {
                          const raw = e.target.value;
                          setSeedDraft(raw);
                          if (raw.trim() === '') {
                            void updateSettings({ seed: null });
                            return;
                          }
                          const parsed = Number.parseInt(raw, 10);
                          if (!Number.isNaN(parsed)) {
                            void updateSettings({ seed: parsed });
                          }
                        }}
                        onBlur={() => setSeedDraft(null)}
                        className="mt-1.5 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1 font-mono text-xs tabular-nums text-[var(--text-primary)] disabled:opacity-40"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor="rep-penalty-input"
                        className={`flex items-center justify-between text-xs ${
                          settings.useRecommendedSettings
                            ? 'text-[var(--text-muted)]'
                            : 'text-[var(--text-primary)]'
                        }`}
                      >
                        <span>
                          Repetition penalty{' '}
                          <span className="font-mono text-[10px] text-[var(--text-muted)]">
                            ({provenanceLabel(activeManifest.recommendedSettings.provenance.repetitionPenalty, settings.useRecommendedSettings)})
                          </span>
                        </span>
                        <span className="font-mono tabular-nums text-[var(--text-muted)]">
                          {resolvedGen.repetitionPenalty <= 1.0
                            ? '1.00 (off)'
                            : resolvedGen.repetitionPenalty.toFixed(2)}
                        </span>
                      </label>
                      <input
                        id="rep-penalty-input"
                        type="range"
                        min={1.0}
                        max={1.5}
                        step={0.05}
                        disabled={settings.useRecommendedSettings}
                        value={resolvedGen.repetitionPenalty}
                        onChange={(e) =>
                          void updateSettings({
                            repetitionPenalty: parseFloat(e.target.value),
                          })
                        }
                        className="mt-1.5 w-full accent-[var(--accent)] disabled:opacity-40"
                      />
                    </div>

                    <div>
                      <label
                        htmlFor="max-tokens-input"
                        className={`flex items-center justify-between text-xs ${
                          settings.useRecommendedSettings
                            ? 'text-[var(--text-muted)]'
                            : 'text-[var(--text-primary)]'
                        }`}
                      >
                        <span>
                          Max new tokens{' '}
                          <span className="font-mono text-[10px] text-[var(--text-muted)]">
                            ({provenanceLabel(activeManifest.recommendedSettings.provenance.maxNewTokens, settings.useRecommendedSettings)})
                          </span>
                        </span>
                        <span className="font-mono tabular-nums text-[var(--text-muted)]">
                          {resolvedGen.maxNewTokens}
                        </span>
                      </label>
                      <input
                        id="max-tokens-input"
                        type="range"
                        min={16}
                        max={activeManifest.contextLength > 2048 ? Math.min(activeManifest.contextLength, 16384) : 1536}
                        step={activeManifest.contextLength > 2048 ? 64 : 8}
                        disabled={settings.useRecommendedSettings}
                        value={resolvedGen.maxNewTokens}
                        onChange={(e) =>
                          void updateSettings({ maxNewTokens: parseInt(e.target.value, 10) })
                        }
                        className="mt-1.5 w-full accent-[var(--accent)] disabled:opacity-40"
                      />
                    </div>
                  </div>
                </div>
              </section>

              {/* Multi-Turn */}
              <section className="border-t border-[var(--border-subtle)] pt-5">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <h3 className="text-xs font-semibold text-[var(--text-muted)]">
                      Multi-turn context
                    </h3>
                  </div>
                  <input
                    type="checkbox"
                    aria-label="Enable multi-turn context"
                    checked={settings.multiTurnEnabled}
                    onChange={(e) =>
                      void updateSettings({ multiTurnEnabled: e.target.checked })
                    }
                    className="h-4 w-4 accent-[var(--accent)]"
                  />
                </div>

                <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-secondary)]">
                  Includes prior turns on the active branch up to the{' '}
                  {activeManifest.contextLength.toLocaleString()}-token context window.
                </p>

                <div className="mt-3 flex items-center justify-between gap-4">
                  <label
                    htmlFor="multiturn-count"
                    className={`text-sm ${
                      settings.multiTurnEnabled
                        ? 'text-[var(--text-primary)]'
                        : 'text-[var(--text-muted)]'
                    }`}
                  >
                    Previous messages to include
                  </label>
                  <input
                    id="multiturn-count"
                    type="number"
                    min={1}
                    max={20}
                    disabled={!settings.multiTurnEnabled}
                    value={multiTurnDraft ?? String(settings.multiTurnCount)}
                    onChange={(e) => {
                      const val = e.target.value;
                      setMultiTurnDraft(val);
                      const parsed = Number.parseInt(val, 10);
                      if (!Number.isNaN(parsed) && parsed >= 1 && parsed <= 20) {
                        void updateSettings({ multiTurnCount: parsed });
                      }
                    }}
                    onBlur={() => {
                      const currentText = multiTurnDraft ?? String(settings.multiTurnCount);
                      const parsed = Number.parseInt(currentText, 10);
                      const clamped = Number.isNaN(parsed) ? 1 : Math.max(1, Math.min(20, parsed));
                      setMultiTurnDraft(null);
                      if (clamped !== settings.multiTurnCount) {
                        void updateSettings({ multiTurnCount: clamped });
                      }
                    }}
                    className="w-20 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1 text-right font-mono text-sm tabular-nums text-[var(--text-primary)] disabled:opacity-40"
                  />
                </div>
              </section>

              {/* Storage & Data */}
              <section className="border-t border-[var(--border-subtle)] pt-5">
                <h3 className="text-xs font-semibold text-[var(--text-muted)]">
                  Local storage &amp; data
                </h3>
                <p className="mt-1.5 text-xs text-[var(--text-secondary)]">
                  Backend: {engineStatus.backend ?? 'Not loaded'}
                  {capabilities?.hasFullBorisWebGpu
                    ? ' · WebGPU (≥64 MiB)'
                    : capabilities?.hasWebGpu
                      ? ' · WebGPU (KLM only)'
                      : ' · CPU/WASM'}
                  {quotaInfo?.supported ? ` · ${formatBytes(quotaInfo.usageBytes)} OPFS used` : ''}
                </p>
                {cacheNotice && (
                  <p role="status" className="mt-1.5 text-xs text-[var(--text-muted)]">
                    {cacheNotice}
                  </p>
                )}

                <div className="mt-3 flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      const json = exportAllJson();
                      const blob = new Blob([json], { type: 'application/json' });
                      const url = URL.createObjectURL(blob);
                      const a = document.createElement('a');
                      a.href = url;
                      a.download = `null-ai-backup-${new Date().toISOString().slice(0, 10)}.json`;
                      a.click();
                      URL.revokeObjectURL(url);
                    }}
                    className="min-h-9 rounded-lg border border-[var(--border-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-muted)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                  >
                    Export JSON backup
                  </button>

                  <button
                    type="button"
                    disabled={!anyModelCached}
                    onClick={() => {
                      void clearModelCacheOnly().then(() =>
                        setCacheNotice('All model caches cleared.')
                      );
                    }}
                    className="min-h-9 rounded-lg border border-[var(--border-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-muted)] disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                  >
                    Clear all model caches
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      void resetSettings();
                      setCacheNotice('Settings reset to defaults.');
                    }}
                    className="min-h-9 rounded-lg border border-[var(--border-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                  >
                    Reset settings
                  </button>

                  {!confirmDeleteAll ? (
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteAll(true)}
                      className="inline-flex min-h-9 items-center gap-1.5 rounded-lg border border-red-300 px-3 py-1.5 text-xs font-medium text-red-700 hover:bg-red-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-500 dark:border-red-900/60 dark:text-red-400 dark:hover:bg-red-950/40"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      <span>Delete all data</span>
                    </button>
                  ) : (
                    <div className="flex w-full items-center justify-between gap-3 rounded-lg border border-red-300 bg-red-50 p-2.5 text-xs dark:border-red-900/60 dark:bg-red-950/40">
                      <span className="text-red-900 dark:text-red-200">
                        Delete all chats, settings, and cached weights?
                      </span>
                      <div className="flex shrink-0 gap-2">
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteAll(false)}
                          className="min-h-8 rounded px-2.5 py-1 text-[var(--text-secondary)] hover:bg-white/60 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[var(--accent)] dark:hover:bg-black/30"
                        >
                          Cancel
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setConfirmDeleteAll(false);
                            void deleteAllUserData();
                            setSettingsOpen(false);
                          }}
                          className="min-h-8 rounded bg-red-600 px-2.5 py-1 font-medium text-white hover:bg-red-700 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-red-500"
                        >
                          Confirm delete
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </section>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
