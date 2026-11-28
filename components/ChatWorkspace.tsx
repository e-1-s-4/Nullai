'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Download,
  Menu,
  PanelLeft,
  Plus,
  RefreshCw,
  Search,
  Settings,
  Square,
  WifiOff,
  X,
} from 'lucide-react';
import { useAppStore } from '../lib/store/app-store';
import { getActiveBranchNodes } from '../lib/chat/tree';
import { useOnlineStatus } from '../hooks/use-pwa-install';
import { FirstRunScreen } from './FirstRunScreen';
import { MessageItem } from './MessageItem';
import { NullMark } from './NullMark';

const EXAMPLE_PROMPTS = [
  {
    label: 'Word problem',
    prompt: 'Tom has 3 boxes with 6 pencils each. He gives away 5 pencils. How many are left?',
  },
  {
    label: 'Multi-step travel',
    prompt: 'A train travels at 60 km/h for 2.5 hours, then 80 km/h for 1.5 hours. What is the total distance?',
  },
  {
    label: 'Proportions',
    prompt: 'A recipe for 4 servings uses 300 grams of flour. How many grams of flour are needed for 10 servings?',
  },
  {
    label: 'Arithmetic',
    prompt: 'Sara has 48 apples. She puts them equally into 6 baskets, then eats 2 apples from one basket. How many apples are in that basket?',
  },
  {
    label: 'Cause and effect',
    prompt: 'The street became slippery because freezing rain fell all night. What caused the street to become slippery?',
  },
];

export function ChatWorkspace() {
  const {
    hydrated,
    conversations,
    nodesById,
    activeConversationId,
    settings,
    modelCached,
    isDownloadingOrLoading,
    loadProgress,
    engineStatus,
    isGenerating,
    liveTokensPerSec,
    liveWarning,
    runtimeError,
    sidebarOpen,
    setSidebarOpen,
    setSearchOpen,
    setSettingsOpen,
    createNewChat,
    loadCachedModel,
    sendPrompt,
    abortLoadOrGeneration,
    updateSettings,
    exportCurrentMarkdown,
    dismissRuntimeError,
    dismissLiveWarning,
  } = useAppStore();

  const isOnline = useOnlineStatus();
  const [composerText, setComposerText] = useState('');
  const [scrollPausedConvId, setScrollPausedConvId] = useState<string | null>(null);
  const [isScrollable, setIsScrollable] = useState(false);
  const [swWaiting, setSwWaiting] = useState<ServiceWorker | null>(null);
  const convKey = activeConversationId ?? '__none__';
  const autoScrollEnabled = scrollPausedConvId !== convKey;

  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const activeConv = useMemo(
    () => conversations.find((c) => c.id === activeConversationId) ?? null,
    [conversations, activeConversationId]
  );

  const visibleNodes = useMemo(() => {
    if (!activeConv) return [];
    return getActiveBranchNodes(activeConv, nodesById);
  }, [activeConv, nodesById]);

  // Register Service Worker in production only; in development, unregister stale SWs so dev chunks stay fresh
  useEffect(() => {
    if (typeof window === 'undefined' || !('serviceWorker' in navigator)) return;
    if (process.env.NODE_ENV !== 'production') {
      void navigator.serviceWorker
        .getRegistrations()
        .then((regs) => Promise.all(regs.map((r) => r.unregister())))
        .catch(() => {});
      if ('caches' in window) {
        void caches
          .keys()
          .then((keys) =>
            Promise.all(
              keys.filter((k) => k.startsWith('null-ai-shell-')).map((k) => caches.delete(k))
            )
          )
          .catch(() => {});
      }
      return;
    }
    navigator.serviceWorker
      .register('/sw.js')
      .then((reg) => {
        if (reg.waiting) setSwWaiting(reg.waiting);
        reg.addEventListener('updatefound', () => {
          const nw = reg.installing;
          if (!nw) return;
          nw.addEventListener('statechange', () => {
            if (nw.state === 'installed' && navigator.serviceWorker.controller) {
              setSwWaiting(nw);
            }
          });
        });
        void navigator.serviceWorker.ready.then((readyReg) => {
          const activeSw = readyReg.active || navigator.serviceWorker.controller;
          if (!activeSw) return;
          const origin = window.location.origin;
          const warm = () => {
            const urls = performance
              .getEntriesByType('resource')
              .map((e) => e.name)
              .filter((name) => name.startsWith(`${origin}/_next/static/`));
            if (urls.length > 0) {
              activeSw.postMessage({ type: 'CACHE_URLS', urls });
            }
          };
          warm();
          void document.fonts?.ready?.then(warm);
        });
      })
      .catch(() => {
        // SW registration optional in unsupported environments
      });
  }, []);

  // Auto-resize composer textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [composerText]);

  // Auto-scroll when streaming if user has not scrolled up, and track whether container overflows
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    if (autoScrollEnabled) {
      el.scrollTop = el.scrollHeight;
    }
    const rafId = window.requestAnimationFrame(() => {
      setIsScrollable(el.scrollHeight - el.clientHeight > 24);
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [visibleNodes, autoScrollEnabled, isGenerating]);

  // Esc aborts active generation
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isGenerating) {
        void abortLoadOrGeneration();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isGenerating, abortLoadOrGeneration]);

  const handleScroll = () => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    setIsScrollable(el.scrollHeight - el.clientHeight > 24);
    setScrollPausedConvId(distanceFromBottom < 48 ? null : convKey);
  };

  const jumpToLatest = () => {
    const el = scrollContainerRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    setScrollPausedConvId(null);
  };

  const handleSubmit = (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!composerText.trim() || isGenerating || engineStatus.state !== 'ready') return;
    const text = composerText;
    setComposerText('');
    setScrollPausedConvId(null);
    void sendPrompt(text);
  };

  const handleExportCurrentMd = () => {
    const md = exportCurrentMarkdown();
    if (!md) return;
    const blob = new Blob([md], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(activeConv?.title || 'conversation').replace(/[^a-z0-9-_]+/gi, '_')}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const statusLabel =
    engineStatus.state === 'ready' || engineStatus.state === 'generating'
      ? engineStatus.backend === 'webgpu'
        ? 'Running locally on your device (WebGPU)'
        : 'Running locally on your device (CPU fallback)'
      : engineStatus.state === 'loading'
        ? 'Initializing local model…'
        : 'Local runtime idle';

  const isModelReady = engineStatus.state === 'ready' || engineStatus.state === 'generating';

  return (
    <div className="flex min-w-0 flex-1 flex-col bg-[var(--bg-canvas)]">
      {/* Top Workspace Header */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-4 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4">
        <div className="flex min-w-0 items-center gap-1.5 sm:gap-2.5">
          {!sidebarOpen && (
            <div className="hidden items-center gap-1 md:flex">
              <button
                type="button"
                onClick={() => setSidebarOpen(true)}
                aria-label="Open sidebar"
                aria-expanded={sidebarOpen}
                className="flex h-10 w-10 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
              >
                <PanelLeft className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setSearchOpen(true)}
                aria-label="Search conversations (Ctrl+K)"
                title="Search (Ctrl+K)"
                className="flex h-10 w-10 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
              >
                <Search className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={createNewChat}
                aria-label="New chat"
                title="New chat"
                className="flex h-10 w-10 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
              >
                <Plus className="h-4 w-4" />
              </button>
            </div>
          )}
          <button
            type="button"
            onClick={() => setSidebarOpen(true)}
            aria-label="Open menu"
            aria-expanded={sidebarOpen}
            className="flex h-10 w-10 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] md:hidden"
          >
            <Menu className="h-4 w-4" />
          </button>
          <span className="truncate text-sm font-medium text-[var(--text-primary)]">
            {activeConv ? activeConv.title : 'Null AI'}
          </span>
        </div>

        <div className="flex items-center gap-2 sm:gap-3 text-xs text-[var(--text-secondary)]">
          <span className="hidden truncate sm:inline">{statusLabel}</span>
          {isGenerating && liveTokensPerSec > 0 && (
            <span className="font-mono tabular-nums text-[var(--text-muted)] whitespace-nowrap">
              {liveTokensPerSec.toFixed(1)} tok/s
            </span>
          )}
          {activeConv && (
            <button
              type="button"
              onClick={handleExportCurrentMd}
              aria-label="Export conversation as Markdown"
              title="Export Markdown"
              className="inline-flex h-10 items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Markdown</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            aria-label="Open settings"
            className="flex h-10 w-10 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
          >
            <Settings className="h-4 w-4" />
          </button>
        </div>
      </header>

      {/* Banners (offline, SW update, CPU fallback notice) */}
      {!isOnline && (
        <div className="flex items-center justify-center gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-muted)] px-4 py-1.5 text-xs text-[var(--text-secondary)]">
          <WifiOff className="h-3.5 w-3.5" />
          <span>Offline — Null AI continues running from your local browser cache.</span>
        </div>
      )}

      {swWaiting && !isGenerating && (
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] bg-[var(--accent-soft)] px-4 py-1.5 text-xs text-[var(--text-primary)]">
          <span>Update available for Null AI app shell.</span>
          <button
            type="button"
            onClick={() => {
              let reloaded = false;
              const reloadOnce = () => {
                if (reloaded) return;
                reloaded = true;
                window.location.reload();
              };
              navigator.serviceWorker?.addEventListener('controllerchange', reloadOnce, { once: true });
              swWaiting.postMessage({ type: 'SKIP_WAITING' });
              setTimeout(reloadOnce, 600);
            }}
            className="inline-flex items-center gap-1 font-medium underline"
          >
            <RefreshCw className="h-3 w-3" />
            <span>Update available, reload</span>
          </button>
        </div>
      )}

      {/* Main Content Area */}
      {!hydrated ? (
        <div className="flex flex-1 items-center justify-center text-sm text-[var(--text-muted)]">
          Loading workspace…
        </div>
      ) : !isModelReady && visibleNodes.length === 0 ? (
        <main className="flex flex-1 overflow-y-auto">
          <FirstRunScreen />
        </main>
      ) : (
        <main className="relative flex min-h-0 flex-1 flex-col">
          {/* Limitations Notice */}
          {!settings.limitationsDismissed && (
            <div className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-2 text-xs text-[var(--text-secondary)]">
              <div className="mx-auto flex max-w-[720px] items-start justify-between gap-3">
                <p>
                  Boris-2-Think is a 144M-parameter research model designed primarily for short
                  questions, arithmetic, and simple reasoning. It can make mistakes and is not
                  designed for general-purpose conversation.
                </p>
                <button
                  type="button"
                  onClick={() => void updateSettings({ limitationsDismissed: true })}
                  aria-label="Dismiss limitations notice"
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md text-[var(--text-muted)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {/* If model not loaded yet while viewing an existing conversation */}
          {!isModelReady && visibleNodes.length > 0 && (
            <div className="border-b border-[var(--border-subtle)] bg-[var(--bg-muted)] px-4 py-2.5">
              <div className="mx-auto flex max-w-[720px] flex-wrap items-center justify-between gap-2 text-xs">
                <span className="text-[var(--text-secondary)]">
                  {isDownloadingOrLoading
                    ? loadProgress?.message || 'Loading cached Boris-2-Think weights…'
                    : modelCached
                      ? 'Cached model is idle. Load Boris-2-Think into memory to continue this chat.'
                      : 'Model not downloaded yet. Set up Boris-2-Think to continue this conversation.'}
                </span>
                {!isDownloadingOrLoading && (
                  <button
                    type="button"
                    onClick={() => {
                      if (modelCached) {
                        void loadCachedModel('auto');
                      } else {
                        useAppStore.getState().createNewChat();
                      }
                    }}
                    className="font-medium text-[var(--text-primary)] underline"
                  >
                    {modelCached ? 'Load cached model' : 'Go to setup'}
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Message Stream */}
          <div
            ref={scrollContainerRef}
            onScroll={handleScroll}
            className="flex-1 overflow-y-auto px-4 py-6"
          >
            <div className="mx-auto w-full max-w-[720px]">
              {visibleNodes.length === 0 ? (
                <div className="py-10">
                  <div className="flex items-center gap-2.5 text-[var(--text-primary)]">
                    <NullMark className="h-6 w-6" />
                    <h1 className="text-xl font-semibold tracking-tight">Ask Boris-2-Think</h1>
                  </div>
                  <p className="mt-2 text-sm text-[var(--text-secondary)]">
                    {settings.multiTurnEnabled
                      ? `Experimental multi-turn enabled (up to ${settings.multiTurnCount} prior messages).`
                      : 'Single-turn Q&A mode — each question is answered independently.'}
                  </p>
                  {engineStatus.backend === 'wasm-cpu' && (
                    <p className="mt-1.5 text-xs text-[var(--text-muted)]">
                      Running locally on your device (CPU fallback). Generation may be slower.
                    </p>
                  )}

                  <div className="mt-6 grid gap-2 sm:grid-cols-2">
                    {EXAMPLE_PROMPTS.map((ex) => (
                      <button
                        key={ex.label}
                        type="button"
                        disabled={!isModelReady || isGenerating}
                        onClick={() => {
                          setScrollPausedConvId(null);
                          void sendPrompt(ex.prompt);
                        }}
                        className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5 text-left transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--bg-muted)] disabled:opacity-50"
                      >
                        <div className="text-xs font-medium text-[var(--text-muted)]">
                          {ex.label}
                        </div>
                        <div className="mt-1 line-clamp-2 text-sm text-[var(--text-primary)]">
                          {ex.prompt}
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="space-y-6">
                  {visibleNodes.map((node) => (
                    <MessageItem
                      key={node.id}
                      node={node}
                      conversationId={activeConv!.id}
                    />
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Jump to latest button */}
          {!autoScrollEnabled && isScrollable && visibleNodes.length > 0 && (
            <div className="pointer-events-none absolute bottom-28 left-0 right-0 flex justify-center">
              <button
                type="button"
                onClick={jumpToLatest}
                className="pointer-events-auto inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] shadow-sm hover:bg-[var(--bg-muted)]"
              >
                <ArrowDown className="h-3.5 w-3.5" />
                <span>Jump to latest</span>
              </button>
            </div>
          )}

          {/* Composer */}
          <div className="shrink-0 border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-4 py-3">
            <div className="mx-auto w-full max-w-[720px]">
              {(runtimeError || liveWarning) && (
                <div
                  role={runtimeError ? 'alert' : 'status'}
                  className={`mb-2 flex items-start justify-between gap-2 rounded-lg border px-3 py-2 text-xs ${
                    runtimeError
                      ? 'border-red-300 bg-red-50 text-red-900 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-200'
                      : 'border-amber-300 bg-amber-50 text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200'
                  }`}
                >
                  <span>
                    <strong>{runtimeError ? 'Error: ' : 'Notice: '}</strong>
                    {runtimeError || liveWarning}
                  </span>
                  <button
                    type="button"
                    aria-label="Dismiss notice"
                    onClick={() => {
                      if (runtimeError) dismissRuntimeError();
                      else dismissLiveWarning();
                    }}
                    className="shrink-0 rounded p-0.5 opacity-80 hover:opacity-100"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              )}

              <form
                onSubmit={handleSubmit}
                className="flex items-end gap-2 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-2 focus-within:border-[var(--accent)]"
              >
                <label htmlFor="chat-composer" className="sr-only">
                  Ask a question
                </label>
                <textarea
                  id="chat-composer"
                  ref={textareaRef}
                  rows={1}
                  value={composerText}
                  onChange={(e) => setComposerText(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault();
                      handleSubmit();
                    }
                  }}
                  placeholder={
                    isModelReady
                      ? 'Ask a math, logic, or short reasoning question…'
                      : 'Load the model to start chatting…'
                  }
                  disabled={!isModelReady}
                  className="max-h-[180px] min-h-[38px] flex-1 resize-none bg-transparent px-2 py-1.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none disabled:opacity-50"
                />

                {isGenerating ? (
                  <button
                    type="button"
                    onClick={() => void abortLoadOrGeneration()}
                    aria-label="Stop generation"
                    className="inline-flex h-10 shrink-0 items-center gap-1.5 rounded-lg bg-red-600 px-3.5 text-xs font-medium text-white hover:bg-red-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-600 whitespace-nowrap"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" />
                    <span>Stop</span>
                  </button>
                ) : (
                  <button
                    type="submit"
                    disabled={!isModelReady || !composerText.trim()}
                    aria-label="Send message"
                    className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-[var(--accent)] text-[var(--accent-fg)] transition-colors hover:bg-[var(--accent-hover)] disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                  >
                    <ArrowUp className="h-4 w-4" />
                  </button>
                )}
              </form>

              <div className="mt-1.5 flex items-center justify-between gap-2 px-1 text-[11px] text-[var(--text-muted)]">
                <span>
                  {settings.multiTurnEnabled
                    ? `Experimental multi-turn (last ${settings.multiTurnCount} msgs)`
                    : 'Single-turn mode · Answers generated locally'}
                </span>
                <span className="hidden sm:inline whitespace-nowrap">
                  Enter to send · Shift+Enter newline · Ctrl+K search
                </span>
              </div>
            </div>
          </div>
        </main>
      )}
    </div>
  );
}
