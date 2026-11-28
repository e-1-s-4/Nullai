'use client';

import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Trash2, X } from 'lucide-react';
import { useAppStore } from '../lib/store/app-store';
import type { AccentId, FontSizeId, ThemeMode } from '../lib/chat/db';
import { formatBytes } from '../lib/model/manifest';

export function SettingsModal() {
  const {
    settingsOpen,
    setSettingsOpen,
    settings,
    updateSettings,
    resetSettings,
    modelCached,
    partialCacheBytes,
    quotaInfo,
    engineStatus,
    clearModelCacheOnly,
    deleteAllUserData,
    exportAllJson,
  } = useAppStore();

  const [confirmDeleteAll, setConfirmDeleteAll] = useState(false);
  const [cacheNotice, setCacheNotice] = useState<string | null>(null);
  const [multiTurnDraft, setMultiTurnDraft] = useState<string | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);

  const closeSettings = React.useCallback(() => {
    setConfirmDeleteAll(false);
    setCacheNotice(null);
    setMultiTurnDraft(null);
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

  const isGreedy = settings.temperature === 0;

  return (
    <AnimatePresence>
      {settingsOpen && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.14 }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="settings-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) closeSettings();
          }}
        >
          <motion.div
            ref={dialogRef}
            initial={{ opacity: 0, scale: 0.98, y: 6 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.98, y: 6 }}
            transition={{ duration: 0.14 }}
            className="flex max-h-[88vh] w-full max-w-lg flex-col overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]"
          >
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-5 py-3">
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

            <div className="flex-1 space-y-6 overflow-y-auto px-5 py-5 text-sm">
              {/* Appearance */}
              <section>
                <h3 className="text-xs font-semibold text-[var(--text-muted)]">
                  Appearance
                </h3>
                <div className="mt-3 space-y-3">
                  <div className="flex items-center justify-between gap-4">
                    <span className="text-[var(--text-primary)]">Theme</span>
                    <div className="flex rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5">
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

                  <div className="flex items-center justify-between gap-4">
                    <span className="text-[var(--text-primary)]">Accent</span>
                    <div className="flex rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5">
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

                  <div className="flex items-center justify-between gap-4">
                    <span className="text-[var(--text-primary)]">Font size</span>
                    <div className="flex rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5">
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
            <h3 className="text-xs font-semibold text-[var(--text-muted)]">
              Generation (FP32)
            </h3>
            <div className="mt-3 space-y-4">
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
                  placeholder="Leave blank for default Boris-2-Think Q&A behavior…"
                  className="mt-1.5 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                />
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label
                    htmlFor="temp-input"
                    className="flex items-center justify-between text-xs text-[var(--text-primary)]"
                  >
                    <span>Temperature</span>
                    <span className="font-mono tabular-nums text-[var(--text-muted)]">
                      {settings.temperature === 0 ? '0 (greedy)' : settings.temperature.toFixed(2)}
                    </span>
                  </label>
                  <input
                    id="temp-input"
                    type="range"
                    min={0}
                    max={1.2}
                    step={0.05}
                    value={settings.temperature}
                    onChange={(e) =>
                      void updateSettings({ temperature: parseFloat(e.target.value) })
                    }
                    className="mt-1.5 w-full accent-[var(--accent)]"
                  />
                </div>

                <div>
                  <label
                    htmlFor="topp-input"
                    className={`flex items-center justify-between text-xs ${
                      isGreedy ? 'text-[var(--text-muted)]' : 'text-[var(--text-primary)]'
                    }`}
                  >
                    <span>Top-p</span>
                    <span className="font-mono tabular-nums">
                      {isGreedy ? 'Disabled (greedy)' : settings.topP.toFixed(2)}
                    </span>
                  </label>
                  <input
                    id="topp-input"
                    type="range"
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    disabled={isGreedy}
                    value={settings.topP}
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
                    htmlFor="rep-penalty-input"
                    className="flex items-center justify-between text-xs text-[var(--text-primary)]"
                  >
                    <span>Repetition penalty</span>
                    <span className="font-mono tabular-nums text-[var(--text-muted)]">
                      {settings.repetitionPenalty <= 1.0
                        ? '1.00 (off)'
                        : settings.repetitionPenalty.toFixed(2)}
                    </span>
                  </label>
                  <input
                    id="rep-penalty-input"
                    type="range"
                    min={1.0}
                    max={1.5}
                    step={0.05}
                    value={settings.repetitionPenalty}
                    onChange={(e) =>
                      void updateSettings({ repetitionPenalty: parseFloat(e.target.value) })
                    }
                    className="mt-1.5 w-full accent-[var(--accent)]"
                  />
                </div>

                <div>
                  <label
                    htmlFor="max-tokens-input"
                    className="flex items-center justify-between text-xs text-[var(--text-primary)]"
                  >
                    <span>Max new tokens</span>
                    <span className="font-mono tabular-nums text-[var(--text-muted)]">
                      {settings.maxNewTokens}
                    </span>
                  </label>
                  <input
                    id="max-tokens-input"
                    type="range"
                    min={64}
                    max={1024}
                    step={32}
                    value={settings.maxNewTokens}
                    onChange={(e) =>
                      void updateSettings({ maxNewTokens: parseInt(e.target.value, 10) })
                    }
                    className="mt-1.5 w-full accent-[var(--accent)]"
                  />
                </div>
              </div>

              <label className="flex items-center justify-between gap-4">
                <span className="text-sm text-[var(--text-primary)]">
                  Expand thinking by default
                </span>
                <input
                  type="checkbox"
                  checked={settings.expandThinkingByDefault}
                  onChange={(e) =>
                    void updateSettings({ expandThinkingByDefault: e.target.checked })
                  }
                  className="h-4 w-4 accent-[var(--accent)]"
                />
              </label>
            </div>
          </section>

          {/* Experimental Multi-Turn */}
          <section className="border-t border-[var(--border-subtle)] pt-5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <h3 className="text-xs font-semibold text-[var(--text-muted)]">
                  Multi-turn context
                </h3>
                <span className="text-[11px] font-medium text-amber-700 dark:text-amber-400">
                  Experimental
                </span>
              </div>
              <input
                type="checkbox"
                aria-label="Enable experimental multi-turn context"
                checked={settings.multiTurnEnabled}
                onChange={(e) =>
                  void updateSettings({ multiTurnEnabled: e.target.checked })
                }
                className="h-4 w-4 accent-[var(--accent)]"
              />
            </div>

            <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-secondary)]">
              Allows Null AI to include previous messages when answering. Boris-2-Think was
              primarily trained for single-turn questions, so additional context may reduce answer
              quality.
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
              Backend: {engineStatus.backend ?? 'Not loaded'} · Cache:{' '}
              {modelCached ? 'Verified in OPFS' : 'Not downloaded'}
              {quotaInfo?.supported ? ` · ${formatBytes(quotaInfo.usageBytes)} used` : ''}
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
                disabled={!modelCached && partialCacheBytes === 0}
                onClick={() => {
                  void clearModelCacheOnly().then(() => setCacheNotice('Model cache cleared.'));
                }}
                className="min-h-9 rounded-lg border border-[var(--border-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-muted)] disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
              >
                Clear model cache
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
