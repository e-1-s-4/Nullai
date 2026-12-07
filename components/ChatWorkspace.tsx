'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Brain,
  Calculator,
  Clock,
  CloudSun,
  Columns2,
  Download,
  FileText,
  GitBranch,
  Globe,
  Menu,
  PanelLeft,
  Plus,
  RefreshCw,
  Search,
  Settings,
  SlidersHorizontal,
  Square,
  Trash2,
  Undo2,
  WifiOff,
  X,
} from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useAppStore } from '../lib/store/app-store';
import { resolveGenerationSettings } from '../lib/chat/db';
import { getActiveBranchNodes } from '../lib/chat/tree';
import { useOnlineStatus } from '../hooks/use-pwa-install';
import { formatBytes, getModelManifest, MODEL_LIST, type ModelId } from '../lib/model/manifest';
import { BASE_PATH, withBasePath } from '../lib/base-path';
import { FirstRunScreen } from './FirstRunScreen';
import { MessageItem } from './MessageItem';
import { NullMark } from './NullMark';

const THINK_EXAMPLE_PROMPTS = [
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

const BASE_QA_PROMPTS = [
  {
    label: 'Physics',
    prompt: 'Explain in two clear sentences why the sky appears blue during the day.',
  },
  {
    label: 'History',
    prompt: 'Who invented the movable-type printing press in Europe and around what year?',
  },
  {
    label: 'Word problem',
    prompt: 'A bakery bakes 14 loaves per hour for 6 hours and sells 59 loaves. How many remain?',
  },
  {
    label: 'Comparison',
    prompt: 'What is the main difference between RAM and long-term storage on a computer?',
  },
];

const BASE_COMPLETION_PROMPTS = [
  {
    label: 'Science prose',
    prompt: 'On a clear winter night away from city lights, the most striking feature of the sky is',
  },
  {
    label: 'Story opening',
    prompt: 'The old lighthouse keeper checked the barometer one last time before opening the heavy brass door to',
  },
  {
    label: 'Technical note',
    prompt: 'When designing a browser-based inference engine, keeping tensor buffers resident in GPU memory matters because',
  },
];

const LiveTokensPerSecBadge = React.memo(function LiveTokensPerSecBadge() {
  const { isGenerating, liveTokensPerSec } = useAppStore(
    useShallow((s) => ({
      isGenerating: s.isGenerating,
      liveTokensPerSec: s.liveTokensPerSec,
    }))
  );
  if (!isGenerating || liveTokensPerSec <= 0) return null;
  return (
    <span className="font-mono tabular-nums text-[var(--text-muted)] whitespace-nowrap">
      {liveTokensPerSec.toFixed(1)} tok/s
    </span>
  );
});

const LiveContextMeter = React.memo(function LiveContextMeter() {
  const { liveContextUsed, liveContextWindow } = useAppStore(
    useShallow((s) => ({
      liveContextUsed: s.liveContextUsed,
      liveContextWindow: s.liveContextWindow,
    }))
  );
  const ctxRatio = liveContextWindow > 0 ? Math.min(1, liveContextUsed / liveContextWindow) : 0;
  const ctxPct = Math.round(ctxRatio * 100);
  const ctxColor =
    ctxRatio >= 0.95
      ? 'bg-red-500'
      : ctxRatio >= 0.75
        ? 'bg-amber-500'
        : 'bg-[var(--accent)]';

  return (
    <div
      title={`Prompt & active context: ${liveContextUsed} / ${liveContextWindow} tokens (${ctxPct}%)`}
      className="flex items-center gap-2 text-[11px] font-mono tabular-nums text-[var(--text-muted)]"
    >
      <div className="h-1.5 w-16 overflow-hidden rounded bg-[var(--border-subtle)] sm:w-24">
        <div
          className={`h-full transition-all duration-150 ${ctxColor}`}
          style={{ width: `${ctxPct}%` }}
        />
      </div>
      <span>
        {liveContextUsed} / {liveContextWindow} tok
      </span>
    </div>
  );
});

export function ChatWorkspace() {
  const {
    hydrated,
    conversations,
    nodesById,
    activeConversationId,
    settings,
    cachedModels,
    modelCached,
    capabilities,
    isDownloadingOrLoading,
    loadProgress,
    engineStatus,
    isGenerating,
    liveWarning,
    swarmProgress,
    undoClearData,
    runtimeError,
    sidebarOpen,
    setSidebarOpen,
    setSearchOpen,
    setSettingsOpen,
    createNewChat,
    selectActiveModel,
    downloadAndStart,
    loadCachedModel,
    sendPrompt,
    abortLoadOrGeneration,
    updateSettings,
    updateModelConfig,
    resetModelSettingsToRecommended,
    clearCurrentChatWithUndo,
    undoClearChat,
    dismissUndoClear,
    estimateContextTokens,
    exportCurrentMarkdown,
    dismissRuntimeError,
    dismissLiveWarning,
  } = useAppStore(
    useShallow((s) => ({
      hydrated: s.hydrated,
      conversations: s.conversations,
      nodesById: s.nodesById,
      activeConversationId: s.activeConversationId,
      settings: s.settings,
      cachedModels: s.cachedModels,
      modelCached: s.modelCached,
      capabilities: s.capabilities,
      isDownloadingOrLoading: s.isDownloadingOrLoading,
      loadProgress: s.loadProgress,
      engineStatus: s.engineStatus,
      isGenerating: s.isGenerating,
      liveWarning: s.liveWarning,
      swarmProgress: s.swarmProgress,
      undoClearData: s.undoClearData,
      runtimeError: s.runtimeError,
      sidebarOpen: s.sidebarOpen,
      setSidebarOpen: s.setSidebarOpen,
      setSearchOpen: s.setSearchOpen,
      setSettingsOpen: s.setSettingsOpen,
      createNewChat: s.createNewChat,
      selectActiveModel: s.selectActiveModel,
      downloadAndStart: s.downloadAndStart,
      loadCachedModel: s.loadCachedModel,
      sendPrompt: s.sendPrompt,
      abortLoadOrGeneration: s.abortLoadOrGeneration,
      updateSettings: s.updateSettings,
      updateModelConfig: s.updateModelConfig,
      resetModelSettingsToRecommended: s.resetModelSettingsToRecommended,
      clearCurrentChatWithUndo: s.clearCurrentChatWithUndo,
      undoClearChat: s.undoClearChat,
      dismissUndoClear: s.dismissUndoClear,
      estimateContextTokens: s.estimateContextTokens,
      exportCurrentMarkdown: s.exportCurrentMarkdown,
      dismissRuntimeError: s.dismissRuntimeError,
      dismissLiveWarning: s.dismissLiveWarning,
    }))
  );

  const isOnline = useOnlineStatus();
  const [composerText, setComposerText] = useState('');
  const [quickToolsOpen, setQuickToolsOpen] = useState(false);
  const [quickSeedDraft, setQuickSeedDraft] = useState<string | null>(null);
  const [scrollPausedConvId, setScrollPausedConvId] = useState<string | null>(null);
  const [isScrollable, setIsScrollable] = useState(false);
  const [swWaiting, setSwWaiting] = useState<ServiceWorker | null>(null);
  const convKey = activeConversationId ?? '__none__';
  const autoScrollEnabled = scrollPausedConvId !== convKey;

  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);

  const activeConv = useMemo(
    () => conversations.find((c) => c.id === activeConversationId) ?? null,
    [conversations, activeConversationId]
  );

  const visibleNodes = useMemo(() => {
    if (!activeConv) return [];
    return getActiveBranchNodes(activeConv, nodesById);
  }, [activeConv, nodesById]);

  const activeManifest = getModelManifest(settings.activeModelId);
  const compareManifest = settings.compareModelId
    ? getModelManifest(settings.compareModelId)
    : null;
  const resolvedActive = resolveGenerationSettings(settings, activeManifest.id);
  const isActiveGreedy = !resolvedActive.doSample || resolvedActive.temperature === 0;
  const basePromptTargetId = !activeManifest.supportsChatML
    ? activeManifest.id
    : compareManifest && !compareManifest.supportsChatML
      ? compareManifest.id
      : null;
  const usesBasePromptMode = Boolean(basePromptTargetId);
  const resolvedBasePromptMode = basePromptTargetId
    ? resolveGenerationSettings(settings, basePromptTargetId).boris2PromptMode
    : resolvedActive.boris2PromptMode;
  const reasoningTargetId = activeManifest.isReasoningModel
    ? activeManifest.id
    : compareManifest?.isReasoningModel
      ? compareManifest.id
      : null;
  const usesThinkingModel = Boolean(reasoningTargetId);
  const resolvedReasoningEnabled = reasoningTargetId
    ? resolveGenerationSettings(settings, reasoningTargetId).reasoningEnabled
    : resolvedActive.reasoningEnabled;

  const activeToolCount = [
    settings.toolSearch,
    settings.toolCalculator,
    settings.toolWebPage,
    settings.toolClock,
    settings.toolWeather,
  ].filter(Boolean).length;

  const examplePrompts = !activeManifest.supportsChatML
    ? resolvedActive.boris2PromptMode === 'completion'
      ? BASE_COMPLETION_PROMPTS
      : BASE_QA_PROMPTS
    : THINK_EXAMPLE_PROMPTS;

  // Register Service Worker in production only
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
      .register(withBasePath('/sw.js'), { scope: withBasePath('/') })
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
              .filter((name) => name.startsWith(`${origin}${BASE_PATH}/_next/static/`));
            if (urls.length > 0) {
              activeSw.postMessage({ type: 'CACHE_URLS', urls });
            }
          };
          warm();
          void document.fonts?.ready?.then(warm);
        });
      })
      .catch(() => {});
  }, []);

  // Debounced live context window calculation
  useEffect(() => {
    if (!hydrated || isGenerating) return;
    const t = setTimeout(() => {
      void estimateContextTokens(composerText);
    }, 180);
    return () => clearTimeout(t);
  }, [
    hydrated,
    isGenerating,
    composerText,
    activeConversationId,
    settings.activeModelId,
    settings.boris2PromptMode,
    settings.useRecommendedSettings,
    settings.doSample,
    settings.topK,
    settings.seed,
    settings.maxNewTokens,
    settings.modelConfigs,
    settings.multiTurnEnabled,
    settings.multiTurnCount,
    settings.reasoningEnabled,
    settings.keepReasoning,
    settings.systemPrompt,
    settings.toolSearch,
    settings.toolCalculator,
    settings.toolWebPage,
    settings.toolClock,
    settings.toolWeather,
    estimateContextTokens,
  ]);

  // Close popover on outside click
  useEffect(() => {
    if (!quickToolsOpen) return;
    const onDown = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setQuickToolsOpen(false);
      }
    };
    window.addEventListener('mousedown', onDown);
    return () => window.removeEventListener('mousedown', onDown);
  }, [quickToolsOpen]);

  // Auto-resize composer textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [composerText]);

  // Auto-scroll when streaming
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
  }, [visibleNodes, autoScrollEnabled, isGenerating, swarmProgress]);

  // Esc aborts active generation or closes popover
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (quickToolsOpen) {
          setQuickToolsOpen(false);
        } else if (isGenerating) {
          void abortLoadOrGeneration();
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isGenerating, quickToolsOpen, abortLoadOrGeneration]);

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

  const isActiveModelReady =
    (engineStatus.state === 'ready' || engineStatus.state === 'generating') &&
    engineStatus.modelId === settings.activeModelId;
  const canSubmitPrompt =
    Boolean(cachedModels[settings.activeModelId]?.ready) || isActiveModelReady;

  const handleSubmit = (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!composerText.trim() || isGenerating || !canSubmitPrompt) return;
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
        ? 'Local · WebGPU'
        : settings.preferredBackend === 'wasm-cpu'
          ? 'Local · CPU / WASM'
          : 'Local · CPU fallback'
      : engineStatus.state === 'loading'
        ? 'Loading model…'
        : 'Runtime idle';

  const compareNotCached =
    Boolean(compareManifest) && !cachedModels[compareManifest!.id]?.ready;
  const maxWidthClass =
    settings.compareModelId || visibleNodes.some((n) => Boolean(n.compareResult))
      ? 'max-w-[1160px]'
      : 'max-w-[740px]';

  const showFirstRun =
    !isActiveModelReady && !modelCached && visibleNodes.length === 0;

  return (
    <div className="flex min-w-0 flex-1 flex-col overflow-x-hidden bg-[var(--bg-canvas)]">
      {/* Top Workspace Header */}
      <header className="flex min-h-12 shrink-0 items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 sm:min-h-14 sm:px-4 sm:py-2">
        <div className="flex min-w-0 items-center gap-1.5 sm:gap-2">
          {!sidebarOpen && (
            <div className="hidden items-center gap-1 md:flex">
              <button
                type="button"
                onClick={() => setSidebarOpen(true)}
                aria-label="Open sidebar"
                aria-expanded={sidebarOpen}
                className="flex h-9 w-9 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
              >
                <PanelLeft className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setSearchOpen(true)}
                aria-label="Search conversations (Ctrl+K)"
                title="Search (Ctrl+K)"
                className="flex h-9 w-9 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
              >
                <Search className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={createNewChat}
                aria-label="New chat"
                title="New chat"
                className="flex h-9 w-9 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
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
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] md:hidden"
          >
            <Menu className="h-4 w-4" />
          </button>

          {/* Primary Model Selector */}
          <label className="flex min-w-0 items-center gap-1.5 text-xs">
            <span className="sr-only">Active model</span>
            <select
              aria-label="Active model"
              disabled={isGenerating || isDownloadingOrLoading}
              value={settings.activeModelId}
              onChange={(e) => void selectActiveModel(e.target.value as ModelId)}
              className="h-10 min-w-0 max-w-[168px] truncate rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 text-xs font-semibold text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] disabled:opacity-50 sm:h-9 sm:max-w-none"
            >
              {MODEL_LIST.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.displayName}
                  {cachedModels[m.id]?.ready ? '' : ' (not downloaded)'}
                </option>
              ))}
            </select>
          </label>

          {/* Compare With Selector (Desktop) */}
          <label className="hidden items-center gap-1 text-xs sm:flex">
            <Columns2 className="h-3.5 w-3.5 text-[var(--text-muted)]" />
            <span className="sr-only">Compare with model</span>
            <select
              aria-label="Compare with model"
              disabled={isGenerating}
              value={settings.compareModelId ?? ''}
              onChange={(e) =>
                void updateSettings({
                  compareModelId: (e.target.value || null) as ModelId | null,
                })
              }
              className="h-9 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 text-xs text-[var(--text-secondary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] disabled:opacity-50"
            >
              <option value="">No compare</option>
              {MODEL_LIST.filter((m) => m.id !== settings.activeModelId).map((m) => (
                <option key={m.id} value={m.id}>
                  vs {m.displayName}
                  {cachedModels[m.id]?.ready ? '' : ' (download needed)'}
                </option>
              ))}
            </select>
          </label>

          {/* Base-model prompt mode toggle (Desktop) */}
          {usesBasePromptMode && basePromptTargetId && (
            <div
              className="hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5 text-[11px] sm:inline-flex"
              role="group"
              aria-label="Base model prompt mode"
            >
              <button
                type="button"
                disabled={isGenerating}
                onClick={() => void updateModelConfig(basePromptTargetId, { promptMode: 'qa' })}
                className={`rounded-md px-2 py-1 font-medium transition-colors ${
                  resolvedBasePromptMode === 'qa'
                    ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                Q&amp;A
              </button>
              <button
                type="button"
                disabled={isGenerating}
                onClick={() =>
                  void updateModelConfig(basePromptTargetId, { promptMode: 'completion' })
                }
                className={`rounded-md px-2 py-1 font-medium transition-colors ${
                  resolvedBasePromptMode === 'completion'
                    ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                Continue
              </button>
            </div>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1 text-xs text-[var(--text-secondary)] sm:gap-2">
          <span className="hidden truncate md:inline">{statusLabel}</span>
          <LiveTokensPerSecBadge />
          {activeConv && visibleNodes.length > 0 && (
            <button
              type="button"
              onClick={() => void clearCurrentChatWithUndo()}
              aria-label="Clear conversation"
              title="Clear chat (with undo)"
              className="inline-flex h-10 items-center gap-1 rounded-lg border border-[var(--border-subtle)] px-2.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] whitespace-nowrap sm:h-9"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span className="hidden lg:inline">Clear</span>
            </button>
          )}
          {activeConv && (
            <button
              type="button"
              onClick={handleExportCurrentMd}
              aria-label="Export conversation as Markdown"
              title="Export Markdown"
              className="inline-flex h-10 items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] px-2.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] whitespace-nowrap sm:h-9"
            >
              <Download className="h-3.5 w-3.5" />
              <span className="hidden lg:inline">Markdown</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            aria-label="Open settings"
            className="flex h-10 w-10 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] sm:h-9 sm:w-9"
          >
            <Settings className="h-4 w-4" />
          </button>
        </div>
      </header>

      {/* Mobile Secondary Controls Bar (Compare + Base Prompt Mode) */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]/70 px-3 py-1 text-xs sm:hidden">
        <label className="flex min-w-0 flex-1 items-center gap-1.5">
          <Columns2 className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
          <span className="sr-only">Compare with model (mobile)</span>
          <select
            aria-label="Compare with model (mobile)"
            disabled={isGenerating}
            value={settings.compareModelId ?? ''}
            onChange={(e) =>
              void updateSettings({
                compareModelId: (e.target.value || null) as ModelId | null,
              })
            }
            className="h-8 min-w-0 flex-1 truncate rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 text-xs text-[var(--text-secondary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] disabled:opacity-50"
          >
            <option value="">Compare: Off</option>
            {MODEL_LIST.filter((m) => m.id !== settings.activeModelId).map((m) => (
              <option key={m.id} value={m.id}>
                vs {m.displayName}
                {cachedModels[m.id]?.ready ? '' : ' (download)'}
              </option>
            ))}
          </select>
        </label>

        {usesBasePromptMode && basePromptTargetId ? (
          <div
            className="inline-flex shrink-0 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5 text-[11px]"
            role="group"
            aria-label="Base model prompt mode (mobile)"
          >
            <button
              type="button"
              disabled={isGenerating}
              onClick={() => void updateModelConfig(basePromptTargetId, { promptMode: 'qa' })}
              className={`rounded px-2 py-1 font-medium transition-colors ${
                resolvedBasePromptMode === 'qa'
                  ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              Q&amp;A
            </button>
            <button
              type="button"
              disabled={isGenerating}
              onClick={() =>
                void updateModelConfig(basePromptTargetId, { promptMode: 'completion' })
              }
              className={`rounded px-2 py-1 font-medium transition-colors ${
                resolvedBasePromptMode === 'completion'
                  ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              Continue
            </button>
          </div>
        ) : (
          <span className="shrink-0 font-mono text-[10px] text-[var(--text-muted)]">
            {resolvedActive.reasoningEnabled ? 'ChatML · Think' : 'ChatML'}
          </span>
        )}
      </div>

      {/* Banners (offline, SW update, compare cache prompt) */}
      {!isOnline && (
        <div className="flex items-center justify-center gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-muted)] px-4 py-1.5 text-xs text-[var(--text-secondary)]">
          <WifiOff className="h-3.5 w-3.5" />
          <span>Offline — Local inference continues from browser OPFS cache.</span>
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

      {compareNotCached && compareManifest && !showFirstRun && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-amber-50/70 px-4 py-2 text-xs text-amber-900 dark:bg-amber-950/30 dark:text-amber-200">
          <span>
            Compare model <strong>{compareManifest.displayName}</strong> is not cached locally yet (
            {formatBytes(compareManifest.totalDownloadBytes)}).
          </span>
          <div className="flex items-center gap-3">
            {!isDownloadingOrLoading && (
              <button
                type="button"
                onClick={() =>
                  void downloadAndStart(settings.preferredBackend, compareManifest.id)
                }
                className="font-semibold underline"
              >
                Download {compareManifest.displayName}
              </button>
            )}
            <button
              type="button"
              onClick={() => void updateSettings({ compareModelId: null })}
              className="opacity-80 hover:opacity-100"
            >
              Disable compare
            </button>
          </div>
        </div>
      )}

      {/* Main Content Area */}
      {!hydrated ? (
        <div className="flex flex-1 items-center justify-center text-sm text-[var(--text-muted)]">
          Loading workspace…
        </div>
      ) : showFirstRun ? (
        <main className="flex flex-1 overflow-y-auto">
          <FirstRunScreen />
        </main>
      ) : (
        <main className="relative flex min-h-0 flex-1 flex-col">
          {/* Limitations Notice */}
          {!settings.limitationsDismissed && (
            <div className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-2 text-xs text-[var(--text-secondary)]">
              <div className={`mx-auto flex ${maxWidthClass} items-start justify-between gap-3`}>
                <p>
                  {activeManifest.displayName} ({activeManifest.paramLabel}) is a local model running
                  completely in your browser. It excels at short questions, arithmetic, tool-assisted
                  lookups, and swarm verification, and can still make mistakes.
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
          {!isActiveModelReady && visibleNodes.length > 0 && (
            <div className="border-b border-[var(--border-subtle)] bg-[var(--bg-muted)] px-4 py-2.5">
              <div className={`mx-auto flex ${maxWidthClass} flex-wrap items-center justify-between gap-2 text-xs`}>
                <span className="text-[var(--text-secondary)]">
                  {isDownloadingOrLoading
                    ? loadProgress?.message || `Loading ${activeManifest.displayName}…`
                    : modelCached
                      ? `Cached ${activeManifest.displayName} is idle. Load weights to continue.`
                      : `${activeManifest.displayName} is not downloaded yet (${formatBytes(activeManifest.totalDownloadBytes)}).`}
                </span>
                {!isDownloadingOrLoading && (
                  <button
                    type="button"
                    onClick={() => {
                      if (modelCached) {
                        void loadCachedModel(settings.preferredBackend, activeManifest.id);
                      } else {
                        void downloadAndStart(settings.preferredBackend, activeManifest.id);
                      }
                    }}
                    className="font-medium text-[var(--text-primary)] underline"
                  >
                    {modelCached
                      ? `Load ${activeManifest.displayName}`
                      : `Download ${activeManifest.displayName}`}
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Download/load progress bar inside workspace */}
          {isDownloadingOrLoading && loadProgress && (
            <div className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-2 text-xs">
              <div className={`mx-auto ${maxWidthClass} space-y-1.5`}>
                <div className="flex items-center justify-between">
                  <span className="font-medium text-[var(--text-primary)]">
                    {loadProgress.message || 'Loading…'}
                  </span>
                  <button
                    type="button"
                    onClick={() => void abortLoadOrGeneration()}
                    className="text-[var(--text-muted)] hover:text-[var(--text-primary)] underline"
                  >
                    Cancel
                  </button>
                </div>
                {loadProgress.totalBytes > 0 && (
                  <div className="h-1.5 w-full overflow-hidden rounded bg-[var(--border-subtle)]">
                    <div
                      className="h-full bg-[var(--accent)] transition-all duration-150"
                      style={{
                        width: `${Math.min(100, Math.round((loadProgress.loadedBytes / loadProgress.totalBytes) * 100))}%`,
                      }}
                    />
                  </div>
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
            <div className={`mx-auto w-full ${maxWidthClass}`}>
              {visibleNodes.length === 0 ? (
                <div className="py-10">
                  <div className="flex items-center gap-2.5 text-[var(--text-primary)]">
                    <NullMark className="h-6 w-6" />
                    <h1 className="text-xl font-semibold tracking-tight">
                      Ask {activeManifest.displayName}
                      {compareManifest ? ` vs ${compareManifest.displayName}` : ''}
                    </h1>
                  </div>
                  <p className="mt-2 text-sm text-[var(--text-secondary)]">
                    {activeManifest.description}{' '}
                    {settings.multiTurnEnabled
                      ? `Multi-turn enabled (last ${settings.multiTurnCount} messages).`
                      : 'Single-turn mode.'}
                  </p>
                  <p className="mt-1.5 font-mono text-[11px] text-[var(--text-muted)]">
                    {resolvedActive.modified ? 'Custom' : 'HF preset'}:{' '}
                    {isActiveGreedy
                      ? 'greedy (t=0)'
                      : `t=${resolvedActive.temperature} · p=${resolvedActive.topP}`}
                    {resolvedActive.topK > 0 ? ` · k=${resolvedActive.topK}` : ''} · rep=
                    {resolvedActive.repetitionPenalty} · max={resolvedActive.maxNewTokens}
                    {resolvedActive.seed !== null ? ` · seed=${resolvedActive.seed}` : ''}
                    {activeManifest.supportsChatML
                      ? ' · ChatML'
                      : ` · ${resolvedActive.boris2PromptMode === 'qa' ? 'Q&A' : 'Continue'}`}
                  </p>
                  {engineStatus.backend === 'wasm-cpu' && (
                    <p className="mt-1.5 text-xs text-[var(--text-muted)]">
                      {capabilities?.hasWebGpu &&
                      !capabilities.hasFullBorisWebGpu &&
                      activeManifest.architecture.modelType === 'boris2'
                        ? 'GPU buffer limit is under 64 MiB; Boris-2 uses CPU/WASM while KLM 1.6 models support WebGPU.'
                        : settings.preferredBackend === 'wasm-cpu'
                          ? 'Running locally on CPU / WASM SIMD (selected in Settings).'
                          : 'Running locally on CPU/WASM fallback.'}
                    </p>
                  )}

                  <div className="mt-6 grid gap-2 sm:grid-cols-2">
                    {examplePrompts.map((ex) => (
                      <button
                        key={ex.label}
                        type="button"
                        disabled={!canSubmitPrompt || isGenerating}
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

              {/* Live Agent Swarm progress card */}
              {swarmProgress && (
                <div className="mt-6 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 font-medium text-[var(--text-primary)]">
                      <GitBranch className="h-4 w-4 text-[var(--accent)]" />
                      <span>
                        Agent Swarm ·{' '}
                        {swarmProgress.phase === 'routing'
                          ? 'Evaluating tool need…'
                          : swarmProgress.phase === 'judging'
                            ? 'Comparing & judging candidates…'
                            : `Running candidates (${swarmProgress.done}/${swarmProgress.total})`}
                      </span>
                    </div>
                    <span className="font-mono text-[11px] text-[var(--text-muted)]">
                      tools:{swarmProgress.toolMode}
                      {swarmProgress.toolProb !== null
                        ? ` (${Math.round(swarmProgress.toolProb * 100)}%)`
                        : ''}
                      {swarmProgress.tools > 0 ? ` · ${swarmProgress.tools} calls` : ''}
                    </span>
                  </div>

                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {swarmProgress.agentStates.map((st, idx) => (
                      <span
                        key={idx}
                        className={`inline-flex h-6 w-8 items-center justify-center rounded border font-mono text-[11px] ${
                          st === 'done'
                            ? 'border-emerald-400/50 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                            : st === 'running'
                              ? 'border-[var(--accent)] bg-[var(--accent-soft)] font-semibold text-[var(--text-primary)]'
                              : st === 'error'
                                ? 'border-red-400/50 bg-red-500/15 text-red-700 dark:text-red-300'
                                : 'border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[var(--text-muted)]'
                        }`}
                      >
                        {idx + 1}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Undo clear conversation toast */}
          {undoClearData && (
            <div className="pointer-events-none fixed bottom-28 left-0 right-0 z-30 flex justify-center px-4">
              <div
                role="status"
                className="pointer-events-auto flex items-center gap-3 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3.5 py-2 text-xs shadow-lg"
              >
                <span className="text-[var(--text-primary)]">
                  Cleared &ldquo;{undoClearData.conv.title}&rdquo;
                </span>
                <button
                  type="button"
                  onClick={() => void undoClearChat()}
                  className="inline-flex items-center gap-1 font-semibold text-[var(--accent)] hover:underline"
                >
                  <Undo2 className="h-3.5 w-3.5" />
                  <span>Undo</span>
                </button>
                <button
                  type="button"
                  onClick={dismissUndoClear}
                  aria-label="Dismiss undo notification"
                  className="rounded p-0.5 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {/* Jump to latest button */}
          {!autoScrollEnabled && isScrollable && visibleNodes.length > 0 && (
            <div className="pointer-events-none absolute bottom-36 left-0 right-0 flex justify-center">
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

          {/* Composer + Controls Strip */}
          <div className="shrink-0 border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2.5 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:px-4 sm:py-3">
            <div className={`mx-auto w-full ${maxWidthClass}`}>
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

              {/* Quick KLM Controls Bar & Context Meter */}
              <div className="relative mb-2 flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    aria-pressed={settings.agentMode}
                    onClick={() => void updateSettings({ agentMode: !settings.agentMode })}
                    className={`inline-flex min-h-9 items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition-colors sm:min-h-8 ${
                      settings.agentMode
                        ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text-primary)]'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    <GitBranch className="h-3.5 w-3.5" />
                    <span>Swarm · {settings.agentInstances}</span>
                  </button>

                  {usesThinkingModel && reasoningTargetId && (
                    <button
                      type="button"
                      aria-pressed={resolvedReasoningEnabled}
                      onClick={() =>
                        void updateModelConfig(reasoningTargetId, {
                          reasoningEnabled: !resolvedReasoningEnabled,
                        })
                      }
                      className={`inline-flex min-h-9 items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition-colors sm:min-h-8 ${
                        resolvedReasoningEnabled
                          ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text-primary)]'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)]'
                      }`}
                    >
                      <Brain className="h-3.5 w-3.5" />
                      <span>Think {resolvedReasoningEnabled ? 'On' : 'Off'}</span>
                    </button>
                  )}

                  <div ref={popoverRef} className="relative">
                    <button
                      type="button"
                      aria-expanded={quickToolsOpen}
                      onClick={() => setQuickToolsOpen((o) => !o)}
                      className={`inline-flex min-h-9 items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition-colors sm:min-h-8 ${
                        activeToolCount > 0 || settings.systemPrompt.trim().length > 0
                          ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text-primary)]'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)]'
                      }`}
                    >
                      <SlidersHorizontal className="h-3.5 w-3.5" />
                      <span>
                        Tools &amp; Params{activeToolCount > 0 ? ` (${activeToolCount})` : ''}
                      </span>
                    </button>

                    {quickToolsOpen && (
                      <div className="fixed inset-x-3 bottom-24 z-40 max-h-[68dvh] overflow-y-auto rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-3.5 text-xs shadow-xl sm:absolute sm:inset-x-auto sm:bottom-10 sm:left-0 sm:max-h-[74vh] sm:w-[340px]">
                        <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-2">
                          <span className="font-semibold text-[var(--text-primary)]">
                            Tools &amp; Generation
                          </span>
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() => {
                                setQuickToolsOpen(false);
                                setSettingsOpen(true);
                              }}
                              className="text-[11px] font-medium text-[var(--accent)] hover:underline"
                            >
                              All settings
                            </button>
                            <button
                              type="button"
                              aria-label="Close tools popover"
                              onClick={() => setQuickToolsOpen(false)}
                              className="flex h-7 w-7 items-center justify-center rounded-md text-[var(--text-muted)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)]"
                            >
                              <X className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </div>

                        <div className="mt-2.5 space-y-2.5">
                          <div className="flex items-center justify-between text-[11px] font-medium text-[var(--text-muted)]">
                            <span>Local Tools</span>
                            <span>100% offline</span>
                          </div>
                          <div className="grid grid-cols-2 gap-1.5">
                            {(
                              [
                                {
                                  key: 'toolCalculator',
                                  label: 'Calculator',
                                  icon: Calculator,
                                  val: settings.toolCalculator,
                                },
                                {
                                  key: 'toolClock',
                                  label: 'Clock',
                                  icon: Clock,
                                  val: settings.toolClock,
                                },
                              ] as const
                            ).map((t) => {
                              const Icon = t.icon;
                              return (
                                <button
                                  key={t.key}
                                  type="button"
                                  aria-pressed={t.val}
                                  onClick={() => void updateSettings({ [t.key]: !t.val })}
                                  className={`flex min-h-9 items-center gap-1.5 rounded-md border px-2 py-1.5 text-left transition-colors ${
                                    t.val
                                      ? 'border-[var(--accent)] bg-[var(--accent-soft)] font-medium text-[var(--text-primary)]'
                                      : 'border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[var(--text-secondary)] hover:bg-[var(--bg-muted)]'
                                  }`}
                                >
                                  <Icon className="h-3.5 w-3.5 shrink-0" />
                                  <span className="truncate">{t.label}</span>
                                </button>
                              );
                            })}
                          </div>

                          <div className="flex items-center justify-between text-[11px] font-medium text-[var(--text-muted)]">
                            <span>Internet Tools</span>
                            <span>Direct CORS</span>
                          </div>
                          <div className="grid grid-cols-2 gap-1.5">
                            {(
                              [
                                {
                                  key: 'toolSearch',
                                  label: 'Web search',
                                  icon: Globe,
                                  val: settings.toolSearch,
                                },
                                {
                                  key: 'toolWebPage',
                                  label: 'Web pages',
                                  icon: FileText,
                                  val: settings.toolWebPage,
                                },
                                {
                                  key: 'toolWeather',
                                  label: 'Weather',
                                  icon: CloudSun,
                                  val: settings.toolWeather,
                                },
                              ] as const
                            ).map((t) => {
                              const Icon = t.icon;
                              return (
                                <button
                                  key={t.key}
                                  type="button"
                                  aria-pressed={t.val}
                                  onClick={() => void updateSettings({ [t.key]: !t.val })}
                                  className={`flex min-h-9 items-center gap-1.5 rounded-md border px-2 py-1.5 text-left transition-colors ${
                                    t.val
                                      ? 'border-[var(--accent)] bg-[var(--accent-soft)] font-medium text-[var(--text-primary)]'
                                      : 'border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[var(--text-secondary)] hover:bg-[var(--bg-muted)]'
                                  }`}
                                >
                                  <Icon className="h-3.5 w-3.5 shrink-0" />
                                  <span className="truncate">{t.label}</span>
                                </button>
                              );
                            })}
                          </div>

                          <div className="space-y-2.5 border-t border-[var(--border-subtle)] pt-2.5">
                            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5">
                              <label className="flex items-center justify-between gap-2">
                                <span className="font-medium text-[var(--text-primary)]">
                                  HF recommended settings
                                </span>
                                <input
                                  type="checkbox"
                                  checked={settings.useRecommendedSettings}
                                  onChange={(e) =>
                                    void updateSettings({
                                      useRecommendedSettings: e.target.checked,
                                    })
                                  }
                                  className="h-4 w-4 accent-[var(--accent)]"
                                />
                              </label>
                              <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                                <span>
                                  {activeManifest.shortName}:{' '}
                                  {activeManifest.recommendedSettings.doSample
                                    ? `t=${activeManifest.recommendedSettings.temperature} · p=${activeManifest.recommendedSettings.topP}`
                                    : 'greedy'}{' '}
                                  · rep={activeManifest.recommendedSettings.repetitionPenalty} · max=
                                  {activeManifest.recommendedSettings.maxNewTokens}
                                </span>
                                {settings.useRecommendedSettings ? (
                                  <button
                                    type="button"
                                    onClick={() => void updateSettings({ useRecommendedSettings: false })}
                                    className="shrink-0 font-sans font-medium text-[var(--accent)] hover:underline"
                                  >
                                    Customize
                                  </button>
                                ) : (
                                  <button
                                    type="button"
                                    onClick={() => void resetModelSettingsToRecommended(activeManifest.id)}
                                    className="shrink-0 font-sans font-medium text-[var(--accent)] hover:underline"
                                  >
                                    Reset HF
                                  </button>
                                )}
                              </div>
                              {activeToolCount > 0 && !activeManifest.supportsChatML && (
                                <p className="mt-1.5 border-t border-[var(--border-subtle)] pt-1.5 text-[11px] leading-snug text-[var(--text-secondary)]">
                                  Tool-calling is tuned for ChatML models (Boris-2-Think, KLM 1.6 Chat); base models ({activeManifest.shortName}) use prompt wrappers and may omit tool tags.
                                </p>
                              )}
                            </div>

                            <label className="flex items-center justify-between">
                              <span className="text-[var(--text-primary)]">Keep thinking in history</span>
                              <input
                                type="checkbox"
                                checked={settings.keepReasoning}
                                onChange={(e) =>
                                  void updateSettings({ keepReasoning: e.target.checked })
                                }
                                className="h-3.5 w-3.5 accent-[var(--accent)]"
                              />
                            </label>
                            <label className="flex items-center justify-between">
                              <span className="text-[var(--text-primary)]">Multi-turn context</span>
                              <input
                                type="checkbox"
                                checked={settings.multiTurnEnabled}
                                onChange={(e) =>
                                  void updateSettings({ multiTurnEnabled: e.target.checked })
                                }
                                className="h-3.5 w-3.5 accent-[var(--accent)]"
                              />
                            </label>

                            <div className="flex items-center justify-between gap-2">
                              <span className="text-[var(--text-secondary)]">Decoding</span>
                              <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5">
                                <button
                                  type="button"
                                  disabled={settings.useRecommendedSettings}
                                  aria-pressed={isActiveGreedy}
                                  onClick={() =>
                                    void updateSettings({
                                      useRecommendedSettings: false,
                                      doSample: false,
                                      temperature: 0,
                                    })
                                  }
                                  className={`rounded px-2 py-0.5 text-[11px] font-medium disabled:opacity-45 ${
                                    isActiveGreedy
                                      ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                                      : 'text-[var(--text-secondary)]'
                                  }`}
                                >
                                  Greedy
                                </button>
                                <button
                                  type="button"
                                  disabled={settings.useRecommendedSettings}
                                  aria-pressed={!isActiveGreedy}
                                  onClick={() =>
                                    void updateSettings({
                                      useRecommendedSettings: false,
                                      doSample: true,
                                      temperature:
                                        resolvedActive.temperature > 0
                                          ? resolvedActive.temperature
                                          : activeManifest.recommendedSettings.generationConfigDefaults.temperature || 0.7,
                                    })
                                  }
                                  className={`rounded px-2 py-0.5 text-[11px] font-medium disabled:opacity-45 ${
                                    !isActiveGreedy
                                      ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs'
                                      : 'text-[var(--text-secondary)]'
                                  }`}
                                >
                                  Sample
                                </button>
                              </div>
                            </div>

                            <div className="grid grid-cols-2 gap-2.5">
                              <div>
                                <div className="flex justify-between text-[var(--text-secondary)]">
                                  <span>Temp</span>
                                  <span className="font-mono">
                                    {isActiveGreedy
                                      ? '0 (greedy)'
                                      : resolvedActive.temperature.toFixed(2)}
                                  </span>
                                </div>
                                <input
                                  type="range"
                                  min={0}
                                  max={1.5}
                                  step={0.05}
                                  disabled={settings.useRecommendedSettings}
                                  value={resolvedActive.temperature}
                                  onChange={(e) => {
                                    const val = parseFloat(e.target.value);
                                    void updateSettings({
                                      temperature: val,
                                      doSample: val > 0,
                                    });
                                  }}
                                  className="mt-1 w-full accent-[var(--accent)] disabled:opacity-45"
                                />
                              </div>
                              <div>
                                <div className="flex justify-between text-[var(--text-secondary)]">
                                  <span>Top-p</span>
                                  <span className="font-mono">
                                    {isActiveGreedy
                                      ? 'Off'
                                      : resolvedActive.topP.toFixed(2)}
                                  </span>
                                </div>
                                <input
                                  type="range"
                                  min={0.1}
                                  max={1.0}
                                  step={0.05}
                                  disabled={settings.useRecommendedSettings || isActiveGreedy}
                                  value={resolvedActive.topP}
                                  onChange={(e) =>
                                    void updateSettings({
                                      topP: parseFloat(e.target.value),
                                    })
                                  }
                                  className="mt-1 w-full accent-[var(--accent)] disabled:opacity-45"
                                />
                              </div>
                              <div>
                                <div className="flex justify-between text-[var(--text-secondary)]">
                                  <span>Top-k</span>
                                  <span className="font-mono">
                                    {isActiveGreedy || resolvedActive.topK <= 0
                                      ? 'Off'
                                      : resolvedActive.topK}
                                  </span>
                                </div>
                                <input
                                  type="range"
                                  min={0}
                                  max={100}
                                  step={5}
                                  disabled={settings.useRecommendedSettings || isActiveGreedy}
                                  value={resolvedActive.topK}
                                  onChange={(e) =>
                                    void updateSettings({
                                      topK: parseInt(e.target.value, 10),
                                    })
                                  }
                                  className="mt-1 w-full accent-[var(--accent)] disabled:opacity-45"
                                />
                              </div>
                              <div>
                                <div className="flex justify-between text-[var(--text-secondary)]">
                                  <span>Max tokens</span>
                                  <span className="font-mono">{resolvedActive.maxNewTokens}</span>
                                </div>
                                <input
                                  type="range"
                                  min={16}
                                  max={activeManifest.contextLength > 2048 ? Math.min(activeManifest.contextLength, 16384) : 1536}
                                  step={activeManifest.contextLength > 2048 ? 64 : 8}
                                  disabled={settings.useRecommendedSettings}
                                  value={resolvedActive.maxNewTokens}
                                  onChange={(e) =>
                                    void updateSettings({
                                      maxNewTokens: parseInt(e.target.value, 10),
                                    })
                                  }
                                  className="mt-1 w-full accent-[var(--accent)] disabled:opacity-45"
                                />
                              </div>
                              <div>
                                <div className="flex justify-between text-[var(--text-secondary)]">
                                  <span>Rep penalty</span>
                                  <span className="font-mono">
                                    {resolvedActive.repetitionPenalty.toFixed(2)}
                                  </span>
                                </div>
                                <input
                                  type="range"
                                  min={1.0}
                                  max={1.5}
                                  step={0.05}
                                  disabled={settings.useRecommendedSettings}
                                  value={resolvedActive.repetitionPenalty}
                                  onChange={(e) =>
                                    void updateSettings({
                                      repetitionPenalty: parseFloat(e.target.value),
                                    })
                                  }
                                  className="mt-1 w-full accent-[var(--accent)] disabled:opacity-45"
                                />
                              </div>
                              <div>
                                <div className="flex justify-between text-[var(--text-secondary)]">
                                  <span>Seed</span>
                                  <span className="font-mono">
                                    {isActiveGreedy
                                      ? 'N/A'
                                      : resolvedActive.seed === null
                                        ? 'Rand'
                                        : resolvedActive.seed}
                                  </span>
                                </div>
                                <input
                                  type="number"
                                  step={1}
                                  disabled={isActiveGreedy}
                                  placeholder="Random"
                                  value={
                                    quickSeedDraft ??
                                    (resolvedActive.seed === null
                                      ? ''
                                      : String(resolvedActive.seed))
                                  }
                                  onChange={(e) => {
                                    const raw = e.target.value;
                                    setQuickSeedDraft(raw);
                                    if (raw.trim() === '') {
                                      void updateSettings({ seed: null });
                                      return;
                                    }
                                    const parsed = Number.parseInt(raw, 10);
                                    if (!Number.isNaN(parsed)) {
                                      void updateSettings({ seed: parsed });
                                    }
                                  }}
                                  onBlur={() => setQuickSeedDraft(null)}
                                  className="mt-1 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--text-primary)] disabled:opacity-45"
                                />
                              </div>
                            </div>

                            {settings.agentMode && (
                              <>
                                <div>
                                  <div className="flex justify-between text-[var(--text-secondary)]">
                                    <span>Swarm agents</span>
                                    <span className="font-mono">{settings.agentInstances}</span>
                                  </div>
                                  <input
                                    type="range"
                                    min={2}
                                    max={20}
                                    step={1}
                                    value={settings.agentInstances}
                                    onChange={(e) =>
                                      void updateSettings({
                                        agentInstances: parseInt(e.target.value, 10),
                                      })
                                    }
                                    className="mt-1 w-full accent-[var(--accent)]"
                                  />
                                </div>
                                <label className="flex items-center justify-between">
                                  <span className="text-[var(--text-primary)]">Save swarm trace</span>
                                  <input
                                    type="checkbox"
                                    checked={settings.agentTrace}
                                    onChange={(e) =>
                                      void updateSettings({ agentTrace: e.target.checked })
                                    }
                                    className="h-3.5 w-3.5 accent-[var(--accent)]"
                                  />
                                </label>
                              </>
                            )}
                            {settings.systemPrompt.trim().length > 0 && (
                              <div className="flex items-center justify-between rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1 text-[11px]">
                                <span className="truncate text-[var(--text-secondary)]">
                                  Custom system prompt active
                                </span>
                                <button
                                  type="button"
                                  onClick={() => {
                                    setQuickToolsOpen(false);
                                    setSettingsOpen(true);
                                  }}
                                  className="shrink-0 font-medium text-[var(--accent)] hover:underline"
                                >
                                  Edit
                                </button>
                              </div>
                            )}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                {/* Live Context Window Meter */}
                <LiveContextMeter />
              </div>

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
                    canSubmitPrompt
                      ? !activeManifest.supportsChatML &&
                        resolvedActive.boris2PromptMode === 'completion'
                        ? `Enter text for ${activeManifest.displayName} to continue…`
                        : `Message ${activeManifest.displayName}${compareManifest ? ` vs ${compareManifest.displayName}` : ''}…`
                      : `Download ${activeManifest.displayName} to start chatting…`
                  }
                  disabled={!canSubmitPrompt}
                  className="max-h-[180px] min-h-[38px] flex-1 resize-none bg-transparent px-2 py-1.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none disabled:opacity-50"
                />

                {isGenerating ? (
                  <button
                    key="stop-generation-btn"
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
                    key="send-message-btn"
                    type="submit"
                    disabled={!canSubmitPrompt || !composerText.trim()}
                    aria-label="Send message"
                    className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-[var(--accent)] text-[var(--accent-fg)] transition-colors hover:bg-[var(--accent-hover)] disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
                  >
                    <ArrowUp className="h-4 w-4" />
                  </button>
                )}
              </form>

              <div className="mt-1.5 flex items-center justify-between gap-2 px-1 text-[11px] text-[var(--text-muted)]">
                <span className="truncate">
                  {settings.agentMode
                    ? `Agent Swarm (${settings.agentInstances})`
                    : settings.multiTurnEnabled
                      ? `Multi-turn (${settings.multiTurnCount} msgs)`
                      : 'Single-turn'}
                  {` · ${resolvedActive.usingRecommended ? 'HF preset' : 'Custom'} (${resolvedActive.temperature.toFixed(1)}/${resolvedActive.maxNewTokens}t)`}
                  {activeToolCount > 0 ? ` · ${activeToolCount} tool(s)` : ''}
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
