'use client';

import { create } from 'zustand';
import {
  clampModelConfig,
  clearAllIdbData,
  createDefaultModelConfigs,
  DEFAULT_SETTINGS,
  deleteConversationFromDb,
  getDefaultModelConfig,
  getGenerationConfigPatch,
  loadAllConversationsAndNodes,
  migrateSettingsRecord,
  resolveGenerationSettings,
  saveConversationAndNodes,
  saveConversationOnly,
  saveNodeOnly,
  saveSettingsToDb,
  syncTopLevelFromModelConfig,
  type AppSettings,
  type ModelGenerationConfig,
  type PreferredBackend,
} from '../chat/db';
import {
  appendNodeToTree,
  createConversationRecord,
  deriveLocalTitle,
  getActiveBranchNodes,
  switchBranchAtNode,
  type AssistantMetadata,
  type ChatNode,
  type CompareBranchResult,
  type Conversation,
} from '../chat/tree';
import { buildContinuePrompt, buildPrompt } from '../chat/prompt';
import {
  finalizePlainAnswer,
  keptPartial,
  parsePlainStreamState,
  ThinkingStreamParser,
} from '../chat/stream-parser';
import {
  exportActiveBranchMarkdown,
  exportConversationsJson,
  importMarkdownAsLinearConversation,
  parseAndValidateJsonImport,
} from '../chat/export-import';
import {
  checkAllCachedModelStatuses,
  getStorageQuotaInfo,
  type CachedModelStatus,
  type StorageQuotaInfo,
} from '../inference/opfs-storage';
import { inferenceClient } from '../inference/client';
import {
  runAgentSwarm,
  shouldOmitToolsForPureReasoning,
  type SwarmLiveProgress,
} from '../inference/agent-swarm';
import type { BackendKind, EngineStatus, LoadProgress } from '../inference/types';
import {
  getModelLoadTotalSteps,
  getModelManifest,
  MODEL_LIST,
  type ModelId,
} from '../model/manifest';
import {
  buildToolsSystemPrompt,
  ensureClosedToolCallMarkup,
  getEnabledToolDefs,
  parseToolCalls,
  type ToolStep,
} from '../tools/tool-parser';
import {
  executeToolCall,
  MAX_OTHER_TOOL_CALLS,
  MAX_TOOL_CALCS,
  MAX_TOOL_SEARCHES,
} from '../tools/execute-tool';

function newId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID().replace(/-/g, '').slice(0, 12)}`;
  }
  return `${prefix}_${Math.random().toString(36).slice(2, 12)}${Date.now().toString(36)}`;
}

export interface BrowserCapabilities {
  hasWebGpu: boolean;
  hasFullBorisWebGpu: boolean;
  hasWebGpuApi: boolean;
  maxStorageBufferBindingSize: number | null;
  opfsSupported: boolean;
  locksSupported: boolean;
  crossOriginIsolated: boolean;
  isChromiumDesktopLikely: boolean;
  userAgent: string;
}

const INITIAL_CACHED_MODELS: Record<ModelId, CachedModelStatus> = {
  'boris-2-think': {
    modelId: 'boris-2-think',
    ready: false,
    corruptOrIncomplete: false,
    partialBytes: 0,
    verifiedRecord: null,
  },
  'boris-2': {
    modelId: 'boris-2',
    ready: false,
    corruptOrIncomplete: false,
    partialBytes: 0,
    verifiedRecord: null,
  },
  'klm-1.6': {
    modelId: 'klm-1.6',
    ready: false,
    corruptOrIncomplete: false,
    partialBytes: 0,
    verifiedRecord: null,
  },
  'klm-1.6-chat': {
    modelId: 'klm-1.6-chat',
    ready: false,
    corruptOrIncomplete: false,
    partialBytes: 0,
    verifiedRecord: null,
  },
};

export interface UndoClearData {
  conv: Conversation;
  nodes: ChatNode[];
}

export interface AppState {
  hydrated: boolean;
  conversations: Conversation[];
  nodesById: Record<string, ChatNode>;
  activeConversationId: string | null;
  settings: AppSettings;

  // Runtime & download state
  cachedModels: Record<ModelId, CachedModelStatus>;
  modelCached: boolean;
  cacheCorruptOrIncomplete: boolean;
  partialCacheBytes: number;
  quotaInfo: StorageQuotaInfo | null;
  capabilities: BrowserCapabilities | null;
  engineStatus: EngineStatus;
  loadProgress: LoadProgress | null;
  isDownloadingOrLoading: boolean;
  runtimeError: string | null;
  multiTabConflict: boolean;
  isGenerating: boolean;
  activeStreamingNodeId: string | null;
  activeCompareStreamingNodeId: string | null;
  primaryStartTimeMs: number | null;
  compareStartTimeMs: number | null;
  primaryThinkStartMs: number | null;
  primaryThinkAccumMs: number;
  compareThinkStartMs: number | null;
  compareThinkAccumMs: number;
  liveTokensPerSec: number;
  liveWarning: string | null;
  liveContextUsed: number;
  liveContextWindow: number;
  swarmProgress: SwarmLiveProgress | null;
  undoClearData: UndoClearData | null;

  // UI modals & panels
  sidebarOpen: boolean;
  settingsOpen: boolean;
  searchOpen: boolean;

  // Actions
  bootstrap: () => Promise<void>;
  refreshStorageStatus: () => Promise<void>;
  selectActiveModel: (modelId: ModelId) => Promise<void>;
  downloadAndStart: (preferredBackend?: 'auto' | BackendKind, modelId?: ModelId) => Promise<void>;
  loadCachedModel: (preferredBackend?: 'auto' | BackendKind, modelId?: ModelId) => Promise<void>;
  abortLoadOrGeneration: () => Promise<void>;
  clearModelCacheOnly: (modelId?: ModelId) => Promise<void>;
  deleteAllUserData: () => Promise<void>;

  createNewChat: () => void;
  selectConversation: (id: string) => void;
  renameConversation: (id: string, title: string) => Promise<void>;
  deleteConversation: (id: string) => Promise<void>;
  togglePinConversation: (id: string) => Promise<void>;
  clearCurrentChatWithUndo: () => Promise<void>;
  undoClearChat: () => Promise<void>;
  dismissUndoClear: () => void;
  estimateContextTokens: (draftText?: string) => Promise<void>;

  sendPrompt: (text: string) => Promise<void>;
  editUserNode: (nodeId: string, newText: string) => Promise<void>;
  regenerateAssistantNode: (assistantNodeId: string) => Promise<void>;
  continueAssistantNode: (assistantNodeId: string) => Promise<void>;
  retryCompareSlot: (assistantNodeId: string) => Promise<void>;
  switchBranch: (nodeId: string, delta: -1 | 1) => Promise<void>;

  updateSettings: (patch: Partial<AppSettings>) => Promise<void>;
  switchBackend: (backend: PreferredBackend) => Promise<void>;
  updateModelConfig: (modelId: ModelId, patch: Partial<ModelGenerationConfig>) => Promise<void>;
  resetModelSettingsToRecommended: (modelId?: ModelId) => Promise<void>;
  applyGenerationConfigPreset: (modelId?: ModelId) => Promise<void>;
  resetSettings: () => Promise<void>;
  setSidebarOpen: (open: boolean) => void;
  setSettingsOpen: (open: boolean) => void;
  setSearchOpen: (open: boolean) => void;
  dismissRuntimeError: () => void;
  dismissLiveWarning: () => void;

  exportAllJson: () => string;
  exportCurrentMarkdown: () => string | null;
  importJsonFile: (rawJson: string) => Promise<{ conversationsAdded: number }>;
  importMarkdownFile: (rawMd: string) => Promise<void>;
}

async function detectCapabilities(): Promise<BrowserCapabilities> {
  if (typeof navigator === 'undefined') {
    return {
      hasWebGpu: false,
      hasFullBorisWebGpu: false,
      hasWebGpuApi: false,
      maxStorageBufferBindingSize: null,
      opfsSupported: false,
      locksSupported: false,
      crossOriginIsolated: false,
      isChromiumDesktopLikely: false,
      userAgent: '',
    };
  }
  const ua = navigator.userAgent || '';
  const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
  const isChromium = /Chrome|Edg/i.test(ua) && !/OPR|Opera/i.test(ua);
  const hasWebGpuApi = 'gpu' in navigator && Boolean(navigator.gpu);
  let hasWebGpu = false;
  let hasFullBorisWebGpu = false;
  let maxStorageBufferBindingSize: number | null = null;
  if (hasWebGpuApi && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter) {
        maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;
        const commonOk =
          adapter.limits.maxComputeInvocationsPerWorkgroup >= 256 &&
          adapter.limits.maxComputeWorkgroupStorageSize >= 16384;
        hasWebGpu =
          commonOk &&
          adapter.limits.maxStorageBufferBindingSize >= 8_519_680 &&
          adapter.limits.maxBufferSize >= 8_519_680;
        hasFullBorisWebGpu =
          commonOk &&
          adapter.limits.maxStorageBufferBindingSize >= 67_108_864 &&
          adapter.limits.maxBufferSize >= 67_108_864;
      }
    } catch {
      hasWebGpu = false;
      hasFullBorisWebGpu = false;
    }
  }
  return {
    hasWebGpu,
    hasFullBorisWebGpu,
    hasWebGpuApi,
    maxStorageBufferBindingSize,
    opfsSupported: Boolean(navigator.storage && typeof navigator.storage.getDirectory === 'function'),
    locksSupported: 'locks' in navigator && Boolean(navigator.locks),
    crossOriginIsolated: typeof crossOriginIsolated !== 'undefined' ? crossOriginIsolated : false,
    isChromiumDesktopLikely: isChromium && !isMobile,
    userAgent: ua,
  };
}

function isModelAvailableForRun(state: AppState, modelId: ModelId): boolean {
  return Boolean(
    state.cachedModels[modelId]?.ready ||
      (state.engineStatus.state === 'ready' && state.engineStatus.modelId === modelId)
  );
}

function sortConversations(list: Conversation[]): Conversation[] {
  return [...list].sort((a, b) => {
    if (a.pinned !== b.pinned) return a.pinned ? -1 : 1;
    return b.updatedAt - a.updatedAt;
  });
}

function enabledToolsFromSettings(settings: AppSettings) {
  return getEnabledToolDefs({
    search: settings.toolSearch,
    calculator: settings.toolCalculator,
    webPage: settings.toolWebPage,
    clock: settings.toolClock,
    weather: settings.toolWeather,
  });
}

let bootstrapPromise: Promise<void> | null = null;
let deviceLostUnsub: (() => void) | null = null;
let generationLock = false;
let userCancelledLoad = false;
let userAbortedGeneration = false;
let activeGenerationAbortController: AbortController | null = null;
let undoTimer: ReturnType<typeof setTimeout> | null = null;

export const useAppStore = create<AppState>((set, get) => ({
  hydrated: false,
  conversations: [],
  nodesById: {},
  activeConversationId: null,
  settings: DEFAULT_SETTINGS,

  cachedModels: INITIAL_CACHED_MODELS,
  modelCached: false,
  cacheCorruptOrIncomplete: false,
  partialCacheBytes: 0,
  quotaInfo: null,
  capabilities: null,
  engineStatus: {
    state: 'uninitialized',
    modelId: null,
    backend: null,
    precision: 'float32',
    kvCacheEnabled: true,
    adapterInfo: null,
  },
  loadProgress: null,
  isDownloadingOrLoading: false,
  runtimeError: null,
  multiTabConflict: false,
  isGenerating: false,
  activeStreamingNodeId: null,
  activeCompareStreamingNodeId: null,
  primaryStartTimeMs: null,
  compareStartTimeMs: null,
  primaryThinkStartMs: null,
  primaryThinkAccumMs: 0,
  compareThinkStartMs: null,
  compareThinkAccumMs: 0,
  liveTokensPerSec: 0,
  liveWarning: null,
  liveContextUsed: 0,
  liveContextWindow: 2048,
  swarmProgress: null,
  undoClearData: null,

  sidebarOpen: true,
  settingsOpen: false,
  searchOpen: false,

  async bootstrap() {
    if (get().hydrated) return;
    if (bootstrapPromise) return bootstrapPromise;

    bootstrapPromise = (async () => {
      const [caps, { conversations, nodes, settings }, allCached, quota] = await Promise.all([
        detectCapabilities(),
        loadAllConversationsAndNodes(),
        checkAllCachedModelStatuses(),
        getStorageQuotaInfo(),
      ]);

      const activeModelId = settings.activeModelId ?? 'boris-2-think';
      const activeCacheStat = allCached[activeModelId] ?? allCached['boris-2-think'];

      deviceLostUnsub?.();
      deviceLostUnsub = inferenceClient.onDeviceLost(async (reason) => {
        const cur = get();
        if (cur.isDownloadingOrLoading || cur.isGenerating) {
          set({
            runtimeError: `WebGPU device lost (${reason}).`,
            engineStatus: { ...cur.engineStatus, state: 'error', backend: null, error: reason },
          });
          return;
        }
        const targetId = cur.settings.activeModelId;
        const recoveryBackend: 'auto' | BackendKind =
          cur.settings.preferredBackend === 'auto' ? 'wasm-cpu' : cur.settings.preferredBackend;
        set({
          runtimeError: `WebGPU device lost (${reason}). Re-initializing from local cache…`,
          isDownloadingOrLoading: true,
          engineStatus: { ...cur.engineStatus, state: 'loading', backend: null, error: reason },
        });
        try {
          const status = await inferenceClient.loadCached(
            recoveryBackend,
            (p) => set({ loadProgress: p }),
            targetId
          );
          set({
            engineStatus: status,
            isDownloadingOrLoading: false,
            runtimeError: null,
            loadProgress: null,
          });
        } catch (e) {
          set({
            isDownloadingOrLoading: false,
            loadProgress: null,
            runtimeError: e instanceof Error ? e.message : String(e),
            engineStatus: { ...get().engineStatus, state: 'error', backend: null },
          });
        }
      });

      const sortedConvs = sortConversations(conversations);
      const manifest = getModelManifest(activeModelId);
      set({
        hydrated: true,
        conversations: sortedConvs,
        nodesById: nodes,
        activeConversationId: sortedConvs[0]?.id ?? null,
        settings,
        cachedModels: allCached,
        modelCached: activeCacheStat.ready,
        cacheCorruptOrIncomplete: activeCacheStat.corruptOrIncomplete,
        partialCacheBytes: activeCacheStat.partialBytes,
        liveContextWindow: manifest.contextLength,
        quotaInfo: quota,
        capabilities: caps,
        sidebarOpen: typeof window !== 'undefined' ? window.innerWidth >= 768 : true,
      });

      // If cached weights exist for active model, auto-load on startup
      if (activeCacheStat.ready) {
        void get().loadCachedModel(settings.preferredBackend, activeModelId);
      }
    })();

    try {
      await bootstrapPromise;
    } catch (err) {
      bootstrapPromise = null;
      throw err;
    }
  },

  async refreshStorageStatus() {
    const [allCached, quota] = await Promise.all([
      checkAllCachedModelStatuses(),
      getStorageQuotaInfo(),
    ]);
    const activeId = get().settings.activeModelId;
    const activeCache = allCached[activeId];
    set({
      cachedModels: allCached,
      modelCached: activeCache.ready,
      cacheCorruptOrIncomplete: activeCache.corruptOrIncomplete,
      partialCacheBytes: activeCache.partialBytes,
      quotaInfo: quota,
    });
  },

  async selectActiveModel(modelId: ModelId) {
    const curSettings = get().settings;
    const manifest = getModelManifest(modelId);
    const curConfigs = curSettings.modelConfigs ?? createDefaultModelConfigs();
    const targetConfig = clampModelConfig(
      modelId,
      curConfigs[modelId] ?? getDefaultModelConfig(modelId)
    );
    const nextCompare = curSettings.compareModelId === modelId ? null : curSettings.compareModelId;
    const nextSettings = syncTopLevelFromModelConfig(
      {
        ...curSettings,
        compareModelId: nextCompare,
        modelConfigs: {
          ...curConfigs,
          [modelId]: targetConfig,
        },
      },
      modelId
    );
    const cacheStat = get().cachedModels[modelId];
    set({
      settings: nextSettings,
      modelCached: cacheStat?.ready ?? false,
      cacheCorruptOrIncomplete: cacheStat?.corruptOrIncomplete ?? false,
      partialCacheBytes: cacheStat?.partialBytes ?? 0,
      liveContextWindow: manifest.contextLength,
      runtimeError: null,
    });
    await saveSettingsToDb(nextSettings);

    if (
      get().isGenerating ||
      get().isDownloadingOrLoading ||
      get().settings.activeModelId !== modelId
    ) {
      return;
    }
    const status = get().engineStatus;
    if (cacheStat?.ready) {
      if (status.state !== 'ready' || status.modelId !== modelId) {
        await get().loadCachedModel(nextSettings.preferredBackend, modelId);
      }
    } else if (status.modelId && status.modelId !== modelId) {
      await inferenceClient.unload();
      if (
        get().settings.activeModelId === modelId &&
        !get().isDownloadingOrLoading &&
        !get().isGenerating
      ) {
        set({
          engineStatus: {
            state: 'uninitialized',
            modelId: null,
            backend: null,
            precision: 'float32',
            kvCacheEnabled: true,
            adapterInfo: null,
          },
        });
      }
    }
  },

  async downloadAndStart(preferredBackend = 'auto', modelId?: ModelId) {
    if (get().isDownloadingOrLoading) return;
    const targetId = modelId ?? get().settings.activeModelId;
    const manifest = getModelManifest(targetId);
    userCancelledLoad = false;
    set({
      isDownloadingOrLoading: true,
      runtimeError: null,
      multiTabConflict: false,
      loadProgress: {
        stage: 'checking',
        loadedBytes: 0,
        totalBytes: manifest.totalDownloadBytes,
        message: `Preparing ${manifest.displayName} OPFS cache…`,
      },
    });
    try {
      const status = await inferenceClient.downloadAndLoad(
        preferredBackend,
        (progress) => set({ loadProgress: progress }),
        targetId
      );
      await get().refreshStorageStatus();
      const activeId = get().settings.activeModelId;
      // If user downloaded the compare model while primary is active, preserve engine readiness info accurately
      set({
        engineStatus: status,
        ...(activeId === targetId
          ? { modelCached: true, cacheCorruptOrIncomplete: false }
          : {}),
        isDownloadingOrLoading: false,
        loadProgress: null,
      });
    } catch (err) {
      const e = err as Error & { code?: string };
      await get().refreshStorageStatus();
      const cancelled = userCancelledLoad;
      userCancelledLoad = false;
      const msg = e.message || `Failed to download or initialize ${manifest.displayName}.`;
      set({
        isDownloadingOrLoading: false,
        loadProgress: null,
        multiTabConflict: !cancelled && e.code === 'MULTI_TAB_LOCK',
        runtimeError: cancelled ? null : msg,
        engineStatus: {
          ...get().engineStatus,
          state: cancelled ? 'uninitialized' : 'error',
          backend: null,
          error: cancelled ? undefined : msg,
        },
      });
    }
  },

  async loadCachedModel(preferredBackend = 'auto', modelId?: ModelId) {
    if (get().isDownloadingOrLoading) return;
    const targetId = modelId ?? get().settings.activeModelId;
    const manifest = getModelManifest(targetId);
    userCancelledLoad = false;
    set({
      isDownloadingOrLoading: true,
      runtimeError: null,
      multiTabConflict: false,
      loadProgress: {
        stage: 'loading',
        loadedBytes: 0,
        totalBytes: getModelLoadTotalSteps(manifest),
        message: `Loading cached ${manifest.displayName} weights…`,
      },
    });
    try {
      const status = await inferenceClient.loadCached(
        preferredBackend,
        (progress) => set({ loadProgress: progress }),
        targetId
      );
      await get().refreshStorageStatus();
      set({
        engineStatus: status,
        isDownloadingOrLoading: false,
        loadProgress: null,
      });
    } catch (err) {
      const e = err as Error & { code?: string };
      await get().refreshStorageStatus();
      const cancelled = userCancelledLoad;
      userCancelledLoad = false;
      const msg = e.message || `Failed to load cached ${manifest.displayName}.`;
      set({
        isDownloadingOrLoading: false,
        loadProgress: null,
        multiTabConflict: !cancelled && e.code === 'MULTI_TAB_LOCK',
        runtimeError: cancelled ? null : msg,
        engineStatus: {
          ...get().engineStatus,
          state: cancelled ? 'uninitialized' : 'error',
          backend: null,
          error: cancelled ? undefined : msg,
        },
      });
    }
  },

  async abortLoadOrGeneration() {
    if (get().isDownloadingOrLoading) {
      userCancelledLoad = true;
    }
    if (get().isGenerating) {
      userAbortedGeneration = true;
      activeGenerationAbortController?.abort();
    }
    await inferenceClient.abort();
  },

  async clearModelCacheOnly(modelId?: ModelId) {
    if (get().isGenerating) await inferenceClient.abort();
    await inferenceClient.clearCache(modelId);
    await get().refreshStorageStatus();
    const curEngineModel = get().engineStatus.modelId;
    const shouldResetEngine = !modelId || curEngineModel === modelId;
    if (shouldResetEngine) {
      set({
        engineStatus: {
          state: 'uninitialized',
          modelId: null,
          backend: null,
          precision: 'float32',
          kvCacheEnabled: true,
          adapterInfo: null,
        },
        loadProgress: null,
        runtimeError: null,
      });
    }
  },

  async deleteAllUserData() {
    if (get().isGenerating) await inferenceClient.abort();
    await inferenceClient.clearCache();
    await clearAllIdbData();
    if (typeof window !== 'undefined' && 'caches' in window) {
      try {
        const keys = await caches.keys();
        await Promise.all(
          keys.filter((k) => k.startsWith('null-ai-shell-')).map((k) => caches.delete(k))
        );
      } catch {
        // ignore
      }
    }
    await get().refreshStorageStatus();
    set({
      conversations: [],
      nodesById: {},
      activeConversationId: null,
      settings: DEFAULT_SETTINGS,
      cachedModels: INITIAL_CACHED_MODELS,
      modelCached: false,
      engineStatus: {
        state: 'uninitialized',
        modelId: null,
        backend: null,
        precision: 'float32',
        kvCacheEnabled: true,
        adapterInfo: null,
      },
      loadProgress: null,
      runtimeError: null,
      liveWarning: null,
      liveContextUsed: 0,
      undoClearData: null,
    });
  },

  createNewChat() {
    set({ activeConversationId: null, liveWarning: null, liveContextUsed: 0 });
  },

  selectConversation(id: string) {
    set({ activeConversationId: id, liveWarning: null });
    void get().estimateContextTokens('');
  },

  async renameConversation(id: string, title: string) {
    const clean = title.trim().slice(0, 300);
    if (!clean) return;
    const conv = get().conversations.find((c) => c.id === id);
    if (!conv || conv.title === clean) return;
    const updated: Conversation = { ...conv, title: clean };
    await saveConversationOnly(updated);
    set({
      conversations: get().conversations.map((c) => (c.id === id ? updated : c)),
    });
  },

  async deleteConversation(id: string) {
    const activeStreamId = get().activeStreamingNodeId;
    const activeStreamNode = activeStreamId ? get().nodesById[activeStreamId] : undefined;
    if (get().isGenerating && activeStreamNode?.conversationId === id) {
      userAbortedGeneration = true;
      activeGenerationAbortController?.abort();
      await inferenceClient.abort();
    }
    await deleteConversationFromDb(id);
    const nextConvs = get().conversations.filter((c) => c.id !== id);
    const nextNodes = { ...get().nodesById };
    for (const [nid, n] of Object.entries(nextNodes)) {
      if (n.conversationId === id) delete nextNodes[nid];
    }
    const activeId =
      get().activeConversationId === id ? (nextConvs[0]?.id ?? null) : get().activeConversationId;
    const deletedActiveStream = activeStreamNode?.conversationId === id;
    set({
      conversations: nextConvs,
      nodesById: nextNodes,
      activeConversationId: activeId,
      ...(deletedActiveStream
        ? {
            isGenerating: false,
            activeStreamingNodeId: null,
            activeCompareStreamingNodeId: null,
            primaryStartTimeMs: null,
            compareStartTimeMs: null,
            primaryThinkStartMs: null,
            primaryThinkAccumMs: 0,
            compareThinkStartMs: null,
            compareThinkAccumMs: 0,
            swarmProgress: null,
          }
        : {}),
    });
  },

  async togglePinConversation(id: string) {
    const conv = get().conversations.find((c) => c.id === id);
    if (!conv) return;
    const updated: Conversation = { ...conv, pinned: !conv.pinned };
    await saveConversationOnly(updated);
    const next = sortConversations(
      get().conversations.map((c) => (c.id === id ? updated : c))
    );
    set({ conversations: next });
  },

  async clearCurrentChatWithUndo() {
    const activeId = get().activeConversationId;
    if (!activeId) return;
    const conv = get().conversations.find((c) => c.id === activeId);
    if (!conv) return;
    if (get().isGenerating) {
      userAbortedGeneration = true;
      activeGenerationAbortController?.abort();
      await inferenceClient.abort();
    }
    const convNodes = Object.values(get().nodesById).filter((n) => n.conversationId === activeId);
    await deleteConversationFromDb(activeId);

    const nextConvs = get().conversations.filter((c) => c.id !== activeId);
    const nextNodes = { ...get().nodesById };
    for (const n of convNodes) delete nextNodes[n.id];

    if (undoTimer) {
      clearTimeout(undoTimer);
      undoTimer = null;
    }
    undoTimer = setTimeout(() => {
      set({ undoClearData: null });
      undoTimer = null;
    }, 8000);

    set({
      conversations: nextConvs,
      nodesById: nextNodes,
      activeConversationId: null,
      liveContextUsed: 0,
      liveWarning: null,
      undoClearData: { conv, nodes: convNodes },
    });
  },

  async undoClearChat() {
    const undo = get().undoClearData;
    if (!undo) return;
    if (undoTimer) {
      clearTimeout(undoTimer);
      undoTimer = null;
    }
    await saveConversationAndNodes(undo.conv, undo.nodes);
    const nextNodes = { ...get().nodesById };
    for (const n of undo.nodes) nextNodes[n.id] = n;
    set({
      conversations: sortConversations([undo.conv, ...get().conversations]),
      nodesById: nextNodes,
      activeConversationId: undo.conv.id,
      undoClearData: null,
    });
    void get().estimateContextTokens('');
  },

  dismissUndoClear() {
    if (undoTimer) {
      clearTimeout(undoTimer);
      undoTimer = null;
    }
    set({ undoClearData: null });
  },

  async estimateContextTokens(draftText = '') {
    const state = get();
    if (state.isGenerating) return;
    const settings = state.settings;
    const manifest = getModelManifest(settings.activeModelId);
    const conv = state.conversations.find((c) => c.id === state.activeConversationId);
    const branch = conv ? getActiveBranchNodes(conv, state.nodesById) : [];
    const historyInputs = branch.map((n) => ({
      role: n.role,
      text: n.role === 'user' ? n.rawContent : n.answer || n.rawContent,
      thinking: n.thinking,
    }));
    const enabledTools = enabledToolsFromSettings(settings);
    const toolsSysPrompt = buildToolsSystemPrompt(enabledTools);

    const resolved = resolveGenerationSettings(settings, settings.activeModelId);
    const built = buildPrompt({
      currentUserMessage: draftText,
      historyOnActiveBranch: historyInputs,
      systemPrompt: settings.systemPrompt,
      toolsSystemPrompt: toolsSysPrompt,
      modelId: settings.activeModelId,
      boris2PromptMode: resolved.boris2PromptMode,
      reasoningEnabled: resolved.reasoningEnabled,
      keepReasoning: settings.keepReasoning,
      multiTurnEnabled: settings.multiTurnEnabled,
      multiTurnCount: settings.multiTurnCount,
      maxNewTokens: resolved.maxNewTokens,
      countTokens: (s) => Math.ceil(s.length / 3.6) + 8,
    });

    if (isModelAvailableForRun(state, settings.activeModelId)) {
      try {
        const ids = await inferenceClient.encodeText(built.serialized, settings.activeModelId);
        if (!get().isGenerating) {
          set({
            liveContextUsed: ids.length,
            liveContextWindow: manifest.contextLength,
          });
        }
        return;
      } catch {
        // fallback below
      }
    }
    set({
      liveContextUsed: built.promptTokens,
      liveContextWindow: manifest.contextLength,
    });
  },

  async sendPrompt(text: string) {
    const trimmed = text.trim();
    if (!trimmed || get().isGenerating || generationLock) return;
    const activeId = get().settings.activeModelId;
    if (!isModelAvailableForRun(get(), activeId)) {
      set({
        runtimeError: `${getModelManifest(activeId).displayName} is not downloaded yet. Download it first.`,
      });
      return;
    }

    generationLock = true;
    try {
      let conv = get().conversations.find((c) => c.id === get().activeConversationId);
      let isNew = false;
      if (!conv) {
        conv = createConversationRecord(newId('conv'), Date.now());
        conv.title = deriveLocalTitle(trimmed);
        isNew = true;
      }

      const parentId = conv.activeLeafId;
      const userNode: ChatNode = {
        id: newId('node'),
        conversationId: conv.id,
        parentId,
        childIds: [],
        role: 'user',
        rawContent: trimmed,
        thinking: '',
        answer: trimmed,
        status: 'complete',
        createdAt: Date.now(),
      };

      const resUser = appendNodeToTree(conv, get().nodesById, userNode);
      const nextNodes = { ...get().nodesById };
      for (const u of resUser.updatedNodes) nextNodes[u.id] = u;

      const nextConvs = sortConversations(
        isNew
          ? [resUser.conversation, ...get().conversations]
          : get().conversations.map((c) => (c.id === conv!.id ? resUser.conversation : c))
      );

      set({
        isGenerating: true,
        conversations: nextConvs,
        nodesById: nextNodes,
        activeConversationId: resUser.conversation.id,
      });
      await saveConversationAndNodes(resUser.conversation, resUser.updatedNodes);

      await runGenerationBeneathUserNode(resUser.conversation.id, userNode.id, set, get);
    } finally {
      generationLock = false;
    }
  },

  async editUserNode(nodeId: string, newText: string) {
    const trimmed = newText.trim();
    if (!trimmed || get().isGenerating || generationLock) return;
    const activeId = get().settings.activeModelId;
    if (!isModelAvailableForRun(get(), activeId)) {
      set({
        runtimeError: `${getModelManifest(activeId).displayName} is not downloaded yet. Download it first.`,
      });
      return;
    }
    const orig = get().nodesById[nodeId];
    if (!orig || orig.role !== 'user') return;
    const conv = get().conversations.find((c) => c.id === orig.conversationId);
    if (!conv) return;

    generationLock = true;
    try {
      const siblingUser: ChatNode = {
        id: newId('node'),
        conversationId: conv.id,
        parentId: orig.parentId,
        childIds: [],
        role: 'user',
        rawContent: trimmed,
        thinking: '',
        answer: trimmed,
        status: 'complete',
        createdAt: Date.now(),
      };

      const res = appendNodeToTree(conv, get().nodesById, siblingUser);
      const nextNodes = { ...get().nodesById };
      for (const u of res.updatedNodes) nextNodes[u.id] = u;

      set({
        isGenerating: true,
        conversations: sortConversations(
          get().conversations.map((c) => (c.id === conv.id ? res.conversation : c))
        ),
        nodesById: nextNodes,
      });
      await saveConversationAndNodes(res.conversation, res.updatedNodes);

      await runGenerationBeneathUserNode(conv.id, siblingUser.id, set, get);
    } finally {
      generationLock = false;
    }
  },

  async regenerateAssistantNode(assistantNodeId: string) {
    if (get().isGenerating || generationLock) return;
    const activeId = get().settings.activeModelId;
    if (!isModelAvailableForRun(get(), activeId)) {
      set({
        runtimeError: `${getModelManifest(activeId).displayName} is not downloaded yet. Download it first.`,
      });
      return;
    }
    const asst = get().nodesById[assistantNodeId];
    if (!asst || asst.role !== 'assistant' || !asst.parentId) return;
    generationLock = true;
    set({ isGenerating: true });
    try {
      await runGenerationBeneathUserNode(asst.conversationId, asst.parentId, set, get);
    } finally {
      generationLock = false;
    }
  },

  async continueAssistantNode(assistantNodeId: string) {
    if (get().isGenerating || generationLock) return;
    const asst = get().nodesById[assistantNodeId];
    if (!asst || asst.role !== 'assistant' || !asst.parentId) return;
    const conv = get().conversations.find((c) => c.id === asst.conversationId);
    const userNode = get().nodesById[asst.parentId];
    if (!conv || !userNode) return;

    const targetModelId: ModelId =
      asst.metadata?.modelId && MODEL_LIST.some((m) => m.id === asst.metadata?.modelId)
        ? (asst.metadata.modelId as ModelId)
        : get().settings.activeModelId;
    if (!isModelAvailableForRun(get(), targetModelId)) {
      set({
        runtimeError: `${getModelManifest(targetModelId).displayName} is not downloaded yet. Download it first.`,
      });
      return;
    }

    generationLock = true;
    set({ isGenerating: true });
    try {
      await continueExistingAssistantNode(conv, userNode, asst, targetModelId, set, get);
    } finally {
      generationLock = false;
    }
  },

  async retryCompareSlot(assistantNodeId: string) {
    if (get().isGenerating || generationLock) return;
    const asst = get().nodesById[assistantNodeId];
    if (!asst || asst.role !== 'assistant' || !asst.parentId || !asst.compareResult) return;
    const compareId = asst.compareResult.modelId;
    if (!isModelAvailableForRun(get(), compareId)) {
      set({
        runtimeError: `${getModelManifest(compareId).displayName} is not downloaded yet. Download it first.`,
      });
      return;
    }
    const conv = get().conversations.find((c) => c.id === asst.conversationId);
    if (!conv) return;
    generationLock = true;
    set({
      isGenerating: true,
      activeStreamingNodeId: asst.id,
      activeCompareStreamingNodeId: asst.id,
      runtimeError: null,
    });
    try {
      await retryCompareSlotOnExistingNode(conv, asst, set, get);
    } finally {
      generationLock = false;
    }
  },

  async switchBranch(nodeId: string, delta: -1 | 1) {
    if (get().isGenerating) return;
    const node = get().nodesById[nodeId];
    if (!node) return;
    const conv = get().conversations.find((c) => c.id === node.conversationId);
    if (!conv) return;
    const nextConv = switchBranchAtNode(conv, get().nodesById, nodeId, delta);
    await saveConversationOnly(nextConv);
    set({
      conversations: get().conversations.map((c) => (c.id === conv.id ? nextConv : c)),
    });
    void get().estimateContextTokens('');
  },

  async updateSettings(patch: Partial<AppSettings>) {
    if (patch.activeModelId && patch.activeModelId !== get().settings.activeModelId) {
      const targetModelId = patch.activeModelId;
      const rest = { ...patch };
      delete rest.activeModelId;
      if (Object.keys(rest).length > 0) {
        await get().updateSettings(rest);
      }
      await get().selectActiveModel(targetModelId);
      return;
    }

    const cur = get().settings;
    const activeId = cur.activeModelId;
    const manifest = getModelManifest(activeId);
    const curConfigs = cur.modelConfigs ?? createDefaultModelConfigs();
    const curCfg = curConfigs[activeId] ?? getDefaultModelConfig(activeId);
    const defCfg = getDefaultModelConfig(activeId);

    const hasGenDelta =
      patch.useRecommendedSettings !== undefined ||
      patch.doSample !== undefined ||
      patch.temperature !== undefined ||
      patch.topP !== undefined ||
      patch.topK !== undefined ||
      patch.repetitionPenalty !== undefined ||
      patch.maxNewTokens !== undefined ||
      patch.seed !== undefined ||
      patch.boris2PromptMode !== undefined ||
      patch.reasoningEnabled !== undefined;

    let nextCfg = curCfg;
    if (patch.useRecommendedSettings === true) {
      nextCfg = clampModelConfig(activeId, {
        ...defCfg,
        useRecommendedSettings: true,
        ...(patch.seed !== undefined ? { seed: patch.seed } : {}),
        ...(manifest.isReasoningModel && patch.reasoningEnabled !== undefined
          ? { reasoningEnabled: patch.reasoningEnabled }
          : {}),
      });
    } else if (hasGenDelta) {
      const baseCfg = curCfg.useRecommendedSettings ? defCfg : curCfg;
      const nonRecOverride =
        patch.useRecommendedSettings === false ||
        (patch.boris2PromptMode !== undefined && patch.boris2PromptMode !== defCfg.promptMode) ||
        (patch.doSample !== undefined && patch.doSample !== defCfg.doSample) ||
        (patch.temperature !== undefined && patch.temperature !== defCfg.temperature) ||
        (patch.topP !== undefined && patch.topP !== defCfg.topP) ||
        (patch.topK !== undefined && patch.topK !== defCfg.topK) ||
        (patch.repetitionPenalty !== undefined &&
          patch.repetitionPenalty !== defCfg.repetitionPenalty) ||
        (patch.maxNewTokens !== undefined && patch.maxNewTokens !== defCfg.maxNewTokens);

      nextCfg = clampModelConfig(activeId, {
        ...baseCfg,
        useRecommendedSettings:
          patch.useRecommendedSettings === false
            ? false
            : nonRecOverride
              ? false
              : curCfg.useRecommendedSettings,
        ...(patch.doSample !== undefined ? { doSample: patch.doSample } : {}),
        ...(patch.temperature !== undefined ? { temperature: patch.temperature } : {}),
        ...(patch.topP !== undefined ? { topP: patch.topP } : {}),
        ...(patch.topK !== undefined ? { topK: patch.topK } : {}),
        ...(patch.repetitionPenalty !== undefined
          ? { repetitionPenalty: patch.repetitionPenalty }
          : {}),
        ...(patch.maxNewTokens !== undefined ? { maxNewTokens: patch.maxNewTokens } : {}),
        ...(patch.seed !== undefined ? { seed: patch.seed } : {}),
        ...(patch.boris2PromptMode !== undefined ? { promptMode: patch.boris2PromptMode } : {}),
        ...(patch.reasoningEnabled !== undefined
          ? { reasoningEnabled: patch.reasoningEnabled }
          : {}),
      });
    }

    const mergedConfigs = {
      ...curConfigs,
      ...(patch.modelConfigs ?? {}),
      [activeId]: nextCfg,
    };

    const next = syncTopLevelFromModelConfig(
      {
        ...cur,
        ...patch,
        compareModelId:
          patch.compareModelId !== undefined
            ? patch.compareModelId === activeId
              ? null
              : patch.compareModelId
            : cur.compareModelId,
        modelConfigs: mergedConfigs,
      },
      activeId
    );
    set({ settings: next });
    await saveSettingsToDb(next);
  },

  async switchBackend(backend: PreferredBackend) {
    const normalized: PreferredBackend =
      backend === 'webgpu' || backend === 'wasm-cpu' ? backend : 'auto';
    await get().updateSettings({ preferredBackend: normalized });

    const state = get();
    if (state.isGenerating || state.isDownloadingOrLoading) {
      return;
    }
    const activeId = state.settings.activeModelId;
    const cacheReady = Boolean(state.cachedModels[activeId]?.ready);
    if (!cacheReady) {
      return;
    }
    const caps = state.capabilities;
    const activeManifest = getModelManifest(activeId);
    const supportsModelWebGpu = Boolean(
      caps?.hasWebGpu &&
        (activeManifest.architecture.modelType === 'klm' || caps?.hasFullBorisWebGpu)
    );
    const targetEffective: BackendKind =
      normalized === 'auto' ? (supportsModelWebGpu ? 'webgpu' : 'wasm-cpu') : normalized;
    const status = state.engineStatus;
    if (status.state !== 'ready' || status.modelId !== activeId || status.backend !== targetEffective) {
      await get().loadCachedModel(normalized, activeId);
    }
  },

  async updateModelConfig(modelId: ModelId, patch: Partial<ModelGenerationConfig>) {
    const cur = get().settings;
    const curConfigs = cur.modelConfigs ?? createDefaultModelConfigs();
    const curCfg = curConfigs[modelId] ?? getDefaultModelConfig(modelId);
    const defCfg = getDefaultModelConfig(modelId);
    const nonRecOverride =
      patch.useRecommendedSettings === false ||
      (patch.promptMode !== undefined && patch.promptMode !== defCfg.promptMode) ||
      (patch.doSample !== undefined && patch.doSample !== defCfg.doSample) ||
      (patch.temperature !== undefined && patch.temperature !== defCfg.temperature) ||
      (patch.topP !== undefined && patch.topP !== defCfg.topP) ||
      (patch.topK !== undefined && patch.topK !== defCfg.topK) ||
      (patch.repetitionPenalty !== undefined &&
        patch.repetitionPenalty !== defCfg.repetitionPenalty) ||
      (patch.maxNewTokens !== undefined && patch.maxNewTokens !== defCfg.maxNewTokens);

    const baseCfg = curCfg.useRecommendedSettings && patch.useRecommendedSettings !== true ? defCfg : curCfg;
    const nextCfg = clampModelConfig(modelId, {
      ...baseCfg,
      ...patch,
      useRecommendedSettings:
        patch.useRecommendedSettings !== undefined
          ? patch.useRecommendedSettings
          : nonRecOverride
            ? false
            : curCfg.useRecommendedSettings,
    });
    const mergedConfigs = {
      ...curConfigs,
      [modelId]: nextCfg,
    };
    const next = syncTopLevelFromModelConfig(
      {
        ...cur,
        modelConfigs: mergedConfigs,
      },
      cur.activeModelId
    );
    set({ settings: next });
    await saveSettingsToDb(next);
  },

  async resetModelSettingsToRecommended(modelId?: ModelId) {
    const cur = get().settings;
    const targetId = modelId ?? cur.activeModelId;
    const curConfigs = cur.modelConfigs ?? createDefaultModelConfigs();
    const nextConfigs = {
      ...curConfigs,
      [targetId]: getDefaultModelConfig(targetId),
    };
    const next = syncTopLevelFromModelConfig(
      {
        ...cur,
        modelConfigs: nextConfigs,
      },
      cur.activeModelId
    );
    set({ settings: next });
    await saveSettingsToDb(next);
  },

  async applyGenerationConfigPreset(modelId?: ModelId) {
    const cur = get().settings;
    const targetId = modelId ?? cur.activeModelId;
    const curConfigs = cur.modelConfigs ?? createDefaultModelConfigs();
    const gcPatch = getGenerationConfigPatch(targetId);
    const nextCfg = clampModelConfig(targetId, {
      ...(curConfigs[targetId] ?? getDefaultModelConfig(targetId)),
      ...gcPatch,
    });
    const next = syncTopLevelFromModelConfig(
      {
        ...cur,
        modelConfigs: {
          ...curConfigs,
          [targetId]: nextCfg,
        },
      },
      cur.activeModelId
    );
    set({ settings: next });
    await saveSettingsToDb(next);
  },

  async resetSettings() {
    const next = migrateSettingsRecord(null);
    set({ settings: next });
    await saveSettingsToDb(next);
    await get().selectActiveModel(next.activeModelId);
  },

  setSidebarOpen(open: boolean) {
    set({ sidebarOpen: open });
  },
  setSettingsOpen(open: boolean) {
    set({ settingsOpen: open });
  },
  setSearchOpen(open: boolean) {
    set({ searchOpen: open });
  },
  dismissRuntimeError() {
    set({ runtimeError: null });
  },
  dismissLiveWarning() {
    set({ liveWarning: null });
  },

  exportAllJson() {
    return exportConversationsJson(get().conversations, get().nodesById);
  },

  exportCurrentMarkdown() {
    const conv = get().conversations.find((c) => c.id === get().activeConversationId);
    if (!conv) return null;
    return exportActiveBranchMarkdown(conv, get().nodesById);
  },

  async importJsonFile(rawJson: string) {
    const existingConvIds = new Set(get().conversations.map((c) => c.id));
    const existingNodeIds = new Set(Object.keys(get().nodesById));
    const { conversations, nodes } = parseAndValidateJsonImport(
      rawJson,
      existingConvIds,
      existingNodeIds
    );
    const nextNodes = { ...get().nodesById };
    for (const n of nodes) nextNodes[n.id] = n;
    for (const c of conversations) {
      const convNodes = nodes.filter((n) => n.conversationId === c.id);
      await saveConversationAndNodes(c, convNodes);
    }
    const merged = sortConversations([...conversations, ...get().conversations]);
    set({
      conversations: merged,
      nodesById: nextNodes,
      activeConversationId: conversations[0]?.id ?? get().activeConversationId,
    });
    return { conversationsAdded: conversations.length };
  },

  async importMarkdownFile(rawMd: string) {
    const existingConvIds = new Set(get().conversations.map((c) => c.id));
    const existingNodeIds = new Set(Object.keys(get().nodesById));
    const { conversation, nodes } = importMarkdownAsLinearConversation(
      rawMd,
      existingConvIds,
      existingNodeIds
    );
    const nextNodes = { ...get().nodesById };
    for (const n of nodes) nextNodes[n.id] = n;
    await saveConversationAndNodes(conversation, nodes);
    set({
      conversations: sortConversations([conversation, ...get().conversations]),
      nodesById: nextNodes,
      activeConversationId: conversation.id,
    });
  },
}));

async function ensureModelReadyInWorker(
  modelId: ModelId,
  set: (partial: Partial<AppState> | ((s: AppState) => Partial<AppState>)) => void,
  get: () => AppState
): Promise<void> {
  const curStatus = get().engineStatus;
  if (curStatus.state === 'ready' && curStatus.modelId === modelId) {
    return;
  }
  const cacheStat = get().cachedModels[modelId];
  if (!cacheStat?.ready) {
    const manifest = getModelManifest(modelId);
    throw new Error(`${manifest.displayName} is not downloaded yet. Download it from Settings or Setup.`);
  }
  const manifest = getModelManifest(modelId);
  set({
    loadProgress: {
      stage: 'loading',
      loadedBytes: 0,
      totalBytes: getModelLoadTotalSteps(manifest),
      message: `Switching to ${manifest.displayName}…`,
    },
  });
  const nextStatus = await inferenceClient.loadCached(
    get().settings.preferredBackend,
    (p) => set({ loadProgress: p }),
    modelId
  );
  set({ engineStatus: nextStatus, loadProgress: null });
}

type SlotPatch = Partial<CompareBranchResult> & {
  status?: ChatNode['status'];
  errorMessage?: string;
};

interface ExecuteSlotTrajectoryParams {
  asstNodeId: string;
  userPromptText: string;
  priorNodes: ChatNode[];
  targetModelId: ModelId;
  slot: 'primary' | 'compare';
  patchSlot: (slot: 'primary' | 'compare', patch: SlotPatch, flushImmediate?: boolean) => void;
  awaitPendingDb: () => Promise<void>;
  set: (partial: Partial<AppState> | ((s: AppState) => Partial<AppState>)) => void;
  get: () => AppState;
}

async function executeSlotTrajectory({
  asstNodeId,
  userPromptText,
  priorNodes,
  targetModelId,
  slot,
  patchSlot,
  awaitPendingDb,
  set,
  get,
}: ExecuteSlotTrajectoryParams): Promise<void> {
  const settings = get().settings;
  const resolved = resolveGenerationSettings(settings, targetModelId);
  const manifest = getModelManifest(targetModelId);
  const enabledTools = enabledToolsFromSettings(settings);
  const historyInputs = priorNodes.map((n) => ({
    role: n.role,
    text: n.role === 'user' ? n.rawContent : n.answer || n.rawContent,
    thinking: n.thinking,
  }));

  const slotStartMs = Date.now();
  if (slot === 'compare') {
    set({
      compareStartTimeMs: slotStartMs,
      compareThinkStartMs: null,
      compareThinkAccumMs: 0,
      liveTokensPerSec: 0,
      activeCompareStreamingNodeId: asstNodeId,
    });
  } else {
    set({
      primaryStartTimeMs: slotStartMs,
      primaryThinkStartMs: null,
      primaryThinkAccumMs: 0,
      liveTokensPerSec: 0,
    });
  }

  try {
    await ensureModelReadyInWorker(targetModelId, set, get);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    patchSlot(
      slot,
      {
        status: 'error',
        errorMessage: msg,
      },
      true
    );
    if (slot === 'primary') {
      set({ runtimeError: msg });
    }
    return;
  }

  // 1. Agent Swarm mode
  if (settings.agentMode) {
    try {
      const outcome = await runAgentSwarm({
        modelId: targetModelId,
        boris2PromptMode: resolved.boris2PromptMode,
        userMessage: userPromptText,
        history: historyInputs,
        systemPrompt: settings.systemPrompt,
        reasoningEnabled: resolved.reasoningEnabled,
        keepReasoning: settings.keepReasoning,
        multiTurnEnabled: settings.multiTurnEnabled,
        multiTurnCount: settings.multiTurnCount,
        doSample: resolved.doSample,
        temperature: resolved.temperature,
        topP: resolved.topP,
        topK: resolved.topK,
        seed: resolved.seed,
        repetitionPenalty: resolved.repetitionPenalty,
        maxNewTokens: resolved.maxNewTokens,
        enabledTools,
        agentCount: settings.agentInstances,
        returnTrace: settings.agentTrace,
        abortSignal: activeGenerationAbortController?.signal,
        onProgress: (p) => set({ swarmProgress: p }),
        isCancelled: () => userAbortedGeneration,
      });

      set({
        swarmProgress: null,
        liveContextUsed: outcome.promptTokens + outcome.totalGeneratedTokens,
        liveContextWindow: manifest.contextLength,
      });

      const finalStatus: ChatNode['status'] =
        userAbortedGeneration || outcome.stopped ? 'interrupted' : 'complete';
      const metadata: AssistantMetadata = {
        modelId: targetModelId,
        modelName: manifest.displayName,
        modelRepo: manifest.repo,
        modelRevision: manifest.commit,
        backend: outcome.backend,
        precision: 'float32',
        doSample: resolved.doSample,
        temperature: resolved.temperature,
        topP: resolved.topP,
        topK: resolved.topK,
        seed: resolved.seed,
        repetitionPenalty: resolved.repetitionPenalty,
        maxNewTokens: resolved.maxNewTokens,
        promptTokens: outcome.promptTokens,
        generatedTokens: outcome.totalGeneratedTokens,
        tokensPerSec: outcome.tokensPerSec,
        ttftMs: outcome.agentMeta.routeMs,
        totalMs: outcome.latencyMs,
        finishReason: userAbortedGeneration || outcome.stopped ? 'abort' : 'stop',
        multiTurnUsed: settings.multiTurnEnabled,
        reasoningEnabled: manifest.isReasoningModel ? resolved.reasoningEnabled : undefined,
        promptMode: manifest.supportsChatML ? undefined : resolved.boris2PromptMode,
      };

      patchSlot(
        slot,
        {
          rawContent: outcome.winnerRawOutput,
          thinking: outcome.winnerThinking,
          answer: outcome.winnerAnswer || outcome.winnerRawOutput,
          steps: outcome.steps.length > 0 ? outcome.steps : undefined,
          agent: outcome.agentMeta,
          status: finalStatus,
          metadata,
        },
        true
      );
      return;
    } catch (err) {
      set({ swarmProgress: null });
      const msg = err instanceof Error ? err.message : String(err);
      patchSlot(slot, { status: 'error', errorMessage: msg }, true);
      if (slot === 'primary') set({ runtimeError: msg });
      return;
    }
  }

  // 2. Single-trajectory generation + optional Tool Call Loop
  let checkpointTimer: ReturnType<typeof setInterval> | null = null;
  let thinkSpanStartMs: number | null = null;
  let thinkAccumMs = 0;

  const syncThinkTimer = () => {
    if (slot === 'compare') {
      set({
        compareThinkStartMs: thinkSpanStartMs,
        compareThinkAccumMs: thinkAccumMs,
      });
    } else {
      set({
        primaryThinkStartMs: thinkSpanStartMs,
        primaryThinkAccumMs: thinkAccumMs,
      });
    }
  };
  const startOrResumeThinking = () => {
    if (thinkSpanStartMs === null) {
      thinkSpanStartMs = Date.now();
      syncThinkTimer();
    }
  };
  const pauseThinking = () => {
    if (thinkSpanStartMs !== null) {
      thinkAccumMs += Math.max(0, Date.now() - thinkSpanStartMs);
      thinkSpanStartMs = null;
      syncThinkTimer();
    }
  };

  try {
    const tokenCache = new Map<string, number>();
    const encodeAsync = (s: string) => inferenceClient.encodeText(s, targetModelId);
    const warmCount = async (serialized: string): Promise<number> => {
      const cached = tokenCache.get(serialized);
      if (cached !== undefined) return cached;
      const ids = await encodeAsync(serialized);
      tokenCache.set(serialized, ids.length);
      return ids.length;
    };

    const priorHadToolActivity = priorNodes.some((n) => Boolean(n.steps && n.steps.length > 0));
    const activeToolsForTurn = shouldOmitToolsForPureReasoning(
      userPromptText,
      enabledTools,
      targetModelId,
      priorHadToolActivity
    )
      ? []
      : enabledTools;
    const toolsSysPrompt =
      activeToolsForTurn.length > 0 ? buildToolsSystemPrompt(activeToolsForTurn) : '';
    const intermediateToolMessages: Array<{ role: 'assistant' | 'tool'; content: string }> = [];
    const steps: ToolStep[] = [];
    const maxRounds = activeToolsForTurn.length > 0 ? 4 : 1;

    let totalGeneratedTokens = 0;
    let totalMs = 0;
    let totalDecodeMs = 0;
    let firstRoundPromptTokens = 0;
    let firstRoundTtftMs = 0;
    let lastTps = 0;
    let lastFinishReason: 'stop' | 'length' | 'abort' | 'error' = 'stop';
    let lastStopReasonDetail: string | undefined;
    let unknownToolErrorCount = 0;
    let lastBackend: BackendKind = get().engineStatus.backend ?? 'wasm-cpu';
    let finalRawContent = '';
    let accumulatedThinking = '';
    let finalThinking = '';
    let finalAnswer = '';
    let effectiveBudgetForMetadata = resolved.maxNewTokens;
    let previousMessagesIncluded = 0;

    for (let round = 0; round < maxRounds; round++) {
      if (userAbortedGeneration) break;
      const remainingBudget = Math.max(1, resolved.maxNewTokens - totalGeneratedTokens);
      if (remainingBudget <= 0) break;

      let exactBuilt = buildPrompt({
        currentUserMessage: userPromptText,
        historyOnActiveBranch: historyInputs,
        systemPrompt: settings.systemPrompt,
        toolsSystemPrompt: toolsSysPrompt,
        modelId: targetModelId,
        boris2PromptMode: resolved.boris2PromptMode,
        reasoningEnabled: resolved.reasoningEnabled,
        keepReasoning: settings.keepReasoning,
        intermediateToolMessages,
        multiTurnEnabled: settings.multiTurnEnabled,
        multiTurnCount: settings.multiTurnCount,
        maxNewTokens: remainingBudget,
        countTokens: (s) => tokenCache.get(s) ?? Math.ceil(s.length / 3) + 16,
      });

      for (let iter = 0; iter < 64; iter++) {
        const missing = new Set<string>();
        exactBuilt = buildPrompt({
          currentUserMessage: userPromptText,
          historyOnActiveBranch: historyInputs,
          systemPrompt: settings.systemPrompt,
          toolsSystemPrompt: toolsSysPrompt,
          modelId: targetModelId,
          boris2PromptMode: resolved.boris2PromptMode,
          reasoningEnabled: resolved.reasoningEnabled,
          keepReasoning: settings.keepReasoning,
          intermediateToolMessages,
          multiTurnEnabled: settings.multiTurnEnabled,
          multiTurnCount: settings.multiTurnCount,
          maxNewTokens: remainingBudget,
          countTokens: (s) => {
            const c = tokenCache.get(s);
            if (c === undefined) missing.add(s);
            return c ?? Math.ceil(s.length / 3) + 16;
          },
        });
        if (missing.size === 0) break;
        await Promise.all(Array.from(missing, (s) => warmCount(s)));
      }

      const promptIds = await encodeAsync(exactBuilt.serialized);
      if (round === 0) {
        firstRoundPromptTokens = promptIds.length;
        previousMessagesIncluded = exactBuilt.messages.filter((m) => m.role !== 'system').length - 1;
        if (slot === 'primary') {
          let warning: string | null = null;
          if (exactBuilt.currentMessageTruncated) {
            warning = `Your message exceeded the ${manifest.contextLength}-token context window and was truncated.`;
          } else if (exactBuilt.droppedHistoryMessages > 0) {
            warning = `Dropped ${exactBuilt.droppedHistoryMessages} older message(s) to fit the ${manifest.contextLength}-token context window.`;
          } else if (exactBuilt.templateMarkersNeutralized) {
            warning = 'ChatML control markers in input were neutralized to protect prompt structure.';
          }
          if (warning) set({ liveWarning: warning });
        }
      }

      const effectiveMaxNew = Math.max(
        1,
        Math.min(remainingBudget, manifest.contextLength - promptIds.length)
      );
      if (round === 0) effectiveBudgetForMetadata = effectiveMaxNew;
      if (promptIds.length >= manifest.contextLength - 2) {
        lastFinishReason = 'length';
        break;
      }

      const useThinkParser = manifest.isReasoningModel && resolved.reasoningEnabled;
      const roundParser = useThinkParser ? new ThinkingStreamParser() : null;
      if (roundParser && exactBuilt.assistantOpeningPrefix) {
        roundParser.push(exactBuilt.assistantOpeningPrefix);
      }
      let roundPlainBuffer = '';
      let roundGenCount = 0;
      let rafPendingLocal = false;

      const flushStreamUi = (tps: number) => {
        if (tps > 0) lastTps = tps;
        if (roundParser) {
          const parsed = roundParser.current();
          const combinedThinking = [accumulatedThinking, parsed.thinking]
            .filter(Boolean)
            .join('\n\n');
          const transientSteps = parsed.pendingToolCall
            ? [
                ...steps,
                {
                  tool: parsed.pendingToolCall.tool,
                  status: 'pending' as const,
                  think: parsed.thinking || combinedThinking,
                },
              ]
            : steps;
          patchSlot(slot, {
            rawContent: parsed.raw,
            thinking: combinedThinking,
            answer: parsed.answer,
            steps: transientSteps.length > 0 ? transientSteps : undefined,
          });
        } else {
          const plainState = parsePlainStreamState(roundPlainBuffer, false);
          const transientSteps = plainState.pendingToolCall
            ? [
                ...steps,
                {
                  tool: plainState.pendingToolCall.tool,
                  status: 'pending' as const,
                },
              ]
            : steps;
          patchSlot(slot, {
            rawContent: (exactBuilt.assistantOpeningPrefix || '') + roundPlainBuffer,
            thinking: accumulatedThinking,
            answer: plainState.visible,
            steps: transientSteps.length > 0 ? transientSteps : undefined,
          });
        }
        set({
          liveTokensPerSec: tps > 0 ? tps : lastTps,
          liveContextUsed: promptIds.length + roundGenCount,
          liveContextWindow: manifest.contextLength,
        });
      };

      checkpointTimer = setInterval(() => {
        flushStreamUi(lastTps);
      }, 1200);

      const genResult = await inferenceClient.generate(
        {
          promptIds,
          maxNewTokens: effectiveMaxNew,
          doSample: resolved.doSample,
          temperature: resolved.temperature,
          topP: resolved.topP,
          topK: resolved.topK,
          seed: resolved.seed,
          repetitionPenalty: resolved.repetitionPenalty,
          stopStrings: exactBuilt.stopStrings,
          stopTokenIds: manifest.stopTokenIds,
          eosTokenId: manifest.architecture.eosTokenId,
          suppressTokenIds: manifest.suppressedTokenIds,
        },
        (ev) => {
          if (ev.tokensPerSec > 0) lastTps = ev.tokensPerSec;
          roundGenCount += 1;
          if (ev.textDelta) {
            if (roundParser) roundParser.push(ev.textDelta);
            else roundPlainBuffer += ev.textDelta;
          }
          if (roundParser) {
            const parsed = roundParser.current();
            if (parsed.phase === 'thinking') {
              startOrResumeThinking();
            } else {
              pauseThinking();
            }
          }
          if (!rafPendingLocal) {
            rafPendingLocal = true;
            const tps = ev.tokensPerSec;
            requestAnimationFrame(() => {
              rafPendingLocal = false;
              flushStreamUi(tps);
            });
          }
        }
      );

      pauseThinking();
      if (checkpointTimer) {
        clearInterval(checkpointTimer);
        checkpointTimer = null;
      }
      await awaitPendingDb();

      totalGeneratedTokens += genResult.generatedTokens;
      totalMs += genResult.totalMs;
      totalDecodeMs += genResult.decodeMs ?? Math.max(1, genResult.totalMs - Math.max(0, genResult.ttftMs));
      if (round === 0) firstRoundTtftMs = genResult.ttftMs;
      lastBackend = genResult.backend;
      lastFinishReason = genResult.finishReason;
      if (genResult.stopReasonDetail) {
        lastStopReasonDetail = genResult.stopReasonDetail;
      }

      const cleanRoundBody = genResult.cleanText ?? roundPlainBuffer;
      const rawCandidate = (exactBuilt.assistantOpeningPrefix || '') + cleanRoundBody;
      const fullRoundRaw =
        genResult.finishReason === 'abort' || userAbortedGeneration
          ? keptPartial(rawCandidate) || rawCandidate
          : rawCandidate;

      let roundThinking = '';
      if (roundParser) {
        roundParser.finalize();
        const roundEndParser = new ThinkingStreamParser();
        roundEndParser.push(fullRoundRaw);
        const finalParsed = roundEndParser.finalize();
        roundThinking = finalParsed.thinking;
        accumulatedThinking = [accumulatedThinking, roundThinking]
          .filter(Boolean)
          .join('\n\n');
        finalRawContent = fullRoundRaw;
        finalThinking = accumulatedThinking;
        finalAnswer =
          finalParsed.answer || (finalParsed.usedFallbackRaw ? finalParsed.raw : '');
      } else {
        finalRawContent = fullRoundRaw;
        finalThinking = accumulatedThinking;
        finalAnswer = finalizePlainAnswer(fullRoundRaw);
      }

      if (
        activeToolsForTurn.length === 0 ||
        genResult.stopReasonDetail ||
        genResult.finishReason === 'abort' ||
        userAbortedGeneration
      ) {
        break;
      }

      const calls = parseToolCalls(fullRoundRaw);
      if (calls.length === 0) {
        break;
      }

      const roundToolOutputs: string[] = [];
      let limitHit = false;
      for (const call of calls) {
        if (userAbortedGeneration) break;
        if (
          call.name === 'calculator' &&
          steps.filter((s) => s.tool === 'calculator').length >= MAX_TOOL_CALCS
        ) {
          limitHit = true;
          break;
        }
        if (
          call.name === 'web_search' &&
          steps.filter((s) => s.tool === 'search').length >= MAX_TOOL_SEARCHES
        ) {
          limitHit = true;
          break;
        }
        if (
          call.name !== 'calculator' &&
          call.name !== 'web_search' &&
          steps.filter((s) => s.tool !== 'calculator' && s.tool !== 'search').length >=
            MAX_OTHER_TOOL_CALLS
        ) {
          limitHit = true;
          break;
        }

        const pendingStep: ToolStep = {
          tool: call.name === 'web_search' ? 'search' : call.name,
          status: 'pending',
          think: roundThinking || finalThinking,
          query: call.name === 'web_search' ? String(call.arguments.query ?? '') : undefined,
          expression:
            call.name === 'calculator' ? String(call.arguments.expression ?? '') : undefined,
          arguments: call.arguments,
        };
        const stepIdx = steps.length;
        steps.push(pendingStep);
        patchSlot(slot, { steps: [...steps], thinking: finalThinking, answer: '' });

        const outcome = await executeToolCall(
          call.name,
          call.arguments,
          activeToolsForTurn,
          roundThinking || finalThinking,
          activeGenerationAbortController?.signal
        );
        steps[stepIdx] = outcome.step;
        patchSlot(slot, { steps: [...steps] });
        if (userAbortedGeneration || activeGenerationAbortController?.signal.aborted) {
          lastFinishReason = 'abort';
          break;
        }
        roundToolOutputs.push(outcome.modelText);
        if (
          outcome.step.status === 'error' &&
          /Error: no tool named|unsupported tool|unknown tool/i.test(outcome.modelText)
        ) {
          unknownToolErrorCount += 1;
          if (unknownToolErrorCount >= 2) {
            limitHit = true;
            break;
          }
        }
      }

      if (limitHit || roundToolOutputs.length === 0 || userAbortedGeneration) {
        break;
      }
      intermediateToolMessages.push({
        role: 'assistant',
        content: ensureClosedToolCallMarkup(fullRoundRaw),
      });
      for (const outText of roundToolOutputs) {
        intermediateToolMessages.push({ role: 'tool', content: outText });
      }
    }

    pauseThinking();
    const finalStatus: ChatNode['status'] =
      lastFinishReason === 'abort' || userAbortedGeneration
        ? 'interrupted'
        : lastFinishReason === 'error'
          ? 'error'
          : 'complete';

    const thinkingDurationMs =
      thinkAccumMs > 0 && finalThinking.trim() ? thinkAccumMs : undefined;

    const avgTps =
      totalDecodeMs > 0 && totalGeneratedTokens > 0
        ? totalGeneratedTokens / Math.max(0.001, totalDecodeMs / 1000)
        : lastTps;
    const metadata: AssistantMetadata = {
      modelId: targetModelId,
      modelName: manifest.displayName,
      modelRepo: manifest.repo,
      modelRevision: manifest.commit,
      backend: lastBackend,
      precision: 'float32',
      doSample: resolved.doSample,
      temperature: resolved.temperature,
      topP: resolved.topP,
      topK: resolved.topK,
      seed: resolved.seed,
      repetitionPenalty: resolved.repetitionPenalty,
      maxNewTokens: effectiveBudgetForMetadata,
      promptTokens: firstRoundPromptTokens,
      generatedTokens: totalGeneratedTokens,
      tokensPerSec: Number.isFinite(avgTps) ? avgTps : lastTps,
      ttftMs: firstRoundTtftMs,
      totalMs,
      ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
      finishReason: lastFinishReason,
      ...(lastStopReasonDetail ? { stopReasonDetail: lastStopReasonDetail } : {}),
      multiTurnUsed: settings.multiTurnEnabled,
      previousMessagesIncluded,
      reasoningEnabled: manifest.isReasoningModel ? resolved.reasoningEnabled : undefined,
      promptMode: manifest.supportsChatML ? undefined : resolved.boris2PromptMode,
    };

    patchSlot(
      slot,
      {
        rawContent: finalRawContent,
        thinking: finalThinking,
        answer: finalAnswer,
        steps: steps.length > 0 ? steps : undefined,
        status: finalStatus,
        metadata,
      },
      true
    );
    set({
      liveTokensPerSec: metadata.tokensPerSec,
      liveContextUsed: firstRoundPromptTokens + totalGeneratedTokens,
      liveContextWindow: manifest.contextLength,
    });
  } catch (err) {
    pauseThinking();
    if (checkpointTimer) {
      clearInterval(checkpointTimer);
      checkpointTimer = null;
    }
    const msg = err instanceof Error ? err.message : String(err);
    patchSlot(slot, { status: 'error', errorMessage: msg }, true);
    if (slot === 'primary') {
      set({ runtimeError: msg });
    }
  } finally {
    if (checkpointTimer) {
      clearInterval(checkpointTimer);
    }
    await awaitPendingDb();
  }
}

async function runGenerationBeneathUserNode(
  conversationId: string,
  userNodeId: string,
  set: (partial: Partial<AppState> | ((s: AppState) => Partial<AppState>)) => void,
  get: () => AppState
): Promise<void> {
  const conv = get().conversations.find((c) => c.id === conversationId);
  const userNode = get().nodesById[userNodeId];
  if (!conv || !userNode) {
    set({ isGenerating: false });
    return;
  }

  userAbortedGeneration = false;
  activeGenerationAbortController?.abort();
  activeGenerationAbortController = new AbortController();
  const settings = get().settings;
  const primaryModelId = settings.activeModelId;
  const compareModelId =
    settings.compareModelId && settings.compareModelId !== primaryModelId
      ? settings.compareModelId
      : null;

  const branch = getActiveBranchNodes({ ...conv, activeLeafId: userNodeId }, get().nodesById);
  const priorNodes = branch.slice(0, -1);

  const asstNode: ChatNode = {
    id: newId('node'),
    conversationId: conv.id,
    parentId: userNodeId,
    childIds: [],
    role: 'assistant',
    rawContent: '',
    thinking: '',
    answer: '',
    status: 'streaming',
    createdAt: Date.now(),
    ...(compareModelId
      ? {
          compareResult: {
            modelId: compareModelId,
            modelName: getModelManifest(compareModelId).displayName,
            rawContent: '',
            thinking: '',
            answer: '',
            status: 'streaming',
          },
        }
      : {}),
  };

  const resAsst = appendNodeToTree(conv, get().nodesById, asstNode);
  const startNodes = { ...get().nodesById };
  for (const u of resAsst.updatedNodes) startNodes[u.id] = u;

  set({
    conversations: sortConversations(
      get().conversations.map((c) => (c.id === conv.id ? resAsst.conversation : c))
    ),
    nodesById: startNodes,
    isGenerating: true,
    activeStreamingNodeId: asstNode.id,
    activeCompareStreamingNodeId: null,
    primaryStartTimeMs: Date.now(),
    compareStartTimeMs: null,
    primaryThinkStartMs: null,
    primaryThinkAccumMs: 0,
    compareThinkStartMs: null,
    compareThinkAccumMs: 0,
    liveTokensPerSec: 0,
    liveWarning: null,
    runtimeError: null,
    swarmProgress: null,
  });

  await saveConversationAndNodes(resAsst.conversation, resAsst.updatedNodes);

  let lastDbPersistMs = Date.now();
  let pendingDbPersist: Promise<void> = Promise.resolve();

  const patchSlot = (
    slot: 'primary' | 'compare',
    patch: SlotPatch,
    flushImmediate = false
  ) => {
    const curNode = get().nodesById[asstNode.id];
    if (!curNode) return;
    let updated: ChatNode;
    if (slot === 'primary') {
      updated = {
        ...curNode,
        ...patch,
      };
    } else {
      const existingCompare: CompareBranchResult = curNode.compareResult ?? {
        modelId: compareModelId!,
        modelName: getModelManifest(compareModelId!).displayName,
        rawContent: '',
        thinking: '',
        answer: '',
        status: 'streaming',
      };
      updated = {
        ...curNode,
        compareResult: {
          ...existingCompare,
          ...patch,
        },
      };
    }
    set((s) => ({
      nodesById: s.nodesById[updated.id]
        ? { ...s.nodesById, [updated.id]: updated }
        : s.nodesById,
    }));
    const now = Date.now();
    if (flushImmediate || now - lastDbPersistMs > 600) {
      lastDbPersistMs = now;
      pendingDbPersist = pendingDbPersist
        .then(() => (get().nodesById[updated.id] ? saveNodeOnly(updated) : undefined))
        .catch(() => {});
    }
  };

  const awaitPendingDb = () => pendingDbPersist;

  try {
    await executeSlotTrajectory({
      asstNodeId: asstNode.id,
      userPromptText: userNode.rawContent,
      priorNodes,
      targetModelId: primaryModelId,
      slot: 'primary',
      patchSlot,
      awaitPendingDb,
      set,
      get,
    });

    if (compareModelId && !userAbortedGeneration) {
      await executeSlotTrajectory({
        asstNodeId: asstNode.id,
        userPromptText: userNode.rawContent,
        priorNodes,
        targetModelId: compareModelId,
        slot: 'compare',
        patchSlot,
        awaitPendingDb,
        set,
        get,
      });
      if (!userAbortedGeneration && get().cachedModels[primaryModelId]?.ready) {
        try {
          await ensureModelReadyInWorker(primaryModelId, set, get);
        } catch {
          // non-fatal
        }
      }
    }

    await pendingDbPersist;
    const latest = get().nodesById[asstNode.id];
    if (latest) {
      await saveNodeOnly(latest);
    }
  } finally {
    activeGenerationAbortController = null;
    set({
      isGenerating: false,
      activeStreamingNodeId: null,
      activeCompareStreamingNodeId: null,
      primaryStartTimeMs: null,
      compareStartTimeMs: null,
      primaryThinkStartMs: null,
      primaryThinkAccumMs: 0,
      compareThinkStartMs: null,
      compareThinkAccumMs: 0,
      swarmProgress: null,
      loadProgress: null,
    });
  }
}

async function retryCompareSlotOnExistingNode(
  conv: Conversation,
  asstNode: ChatNode,
  set: (partial: Partial<AppState> | ((s: AppState) => Partial<AppState>)) => void,
  get: () => AppState
): Promise<void> {
  if (!asstNode.parentId || !asstNode.compareResult) {
    set({ isGenerating: false, activeStreamingNodeId: null, activeCompareStreamingNodeId: null });
    return;
  }
  const userNode = get().nodesById[asstNode.parentId];
  if (!userNode) {
    set({ isGenerating: false, activeStreamingNodeId: null, activeCompareStreamingNodeId: null });
    return;
  }

  userAbortedGeneration = false;
  activeGenerationAbortController?.abort();
  activeGenerationAbortController = new AbortController();
  const settings = get().settings;
  const compareModelId = asstNode.compareResult.modelId;
  const primaryModelId = settings.activeModelId;
  const branch = getActiveBranchNodes({ ...conv, activeLeafId: userNode.id }, get().nodesById);
  const priorNodes = branch.slice(0, -1);

  let lastDbPersistMs = Date.now();
  let pendingDbPersist: Promise<void> = Promise.resolve();

  const patchSlot = (
    _slot: 'primary' | 'compare',
    patch: SlotPatch,
    flushImmediate = false
  ) => {
    const curNode = get().nodesById[asstNode.id];
    if (!curNode || !curNode.compareResult) return;
    const updated: ChatNode = {
      ...curNode,
      compareResult: {
        ...curNode.compareResult,
        ...patch,
      },
    };
    set((s) => ({
      nodesById: s.nodesById[updated.id]
        ? { ...s.nodesById, [updated.id]: updated }
        : s.nodesById,
    }));
    const now = Date.now();
    if (flushImmediate || now - lastDbPersistMs > 600) {
      lastDbPersistMs = now;
      pendingDbPersist = pendingDbPersist
        .then(() => (get().nodesById[updated.id] ? saveNodeOnly(updated) : undefined))
        .catch(() => {});
    }
  };

  patchSlot(
    'compare',
    {
      rawContent: '',
      thinking: '',
      answer: '',
      status: 'streaming',
      errorMessage: undefined,
      steps: undefined,
      agent: undefined,
    },
    true
  );

  try {
    await executeSlotTrajectory({
      asstNodeId: asstNode.id,
      userPromptText: userNode.rawContent,
      priorNodes,
      targetModelId: compareModelId,
      slot: 'compare',
      patchSlot,
      awaitPendingDb: () => pendingDbPersist,
      set,
      get,
    });
    if (
      !userAbortedGeneration &&
      primaryModelId !== compareModelId &&
      get().cachedModels[primaryModelId]?.ready
    ) {
      await ensureModelReadyInWorker(primaryModelId, set, get).catch(() => {});
    }
    await pendingDbPersist;
  } finally {
    activeGenerationAbortController = null;
    set({
      isGenerating: false,
      activeStreamingNodeId: null,
      activeCompareStreamingNodeId: null,
      primaryStartTimeMs: null,
      compareStartTimeMs: null,
      primaryThinkStartMs: null,
      primaryThinkAccumMs: 0,
      compareThinkStartMs: null,
      compareThinkAccumMs: 0,
      swarmProgress: null,
      loadProgress: null,
    });
  }
}

async function continueExistingAssistantNode(
  conv: Conversation,
  userNode: ChatNode,
  asstNode: ChatNode,
  targetModelId: ModelId,
  set: (partial: Partial<AppState> | ((s: AppState) => Partial<AppState>)) => void,
  get: () => AppState
): Promise<void> {
  userAbortedGeneration = false;
  activeGenerationAbortController?.abort();
  activeGenerationAbortController = new AbortController();

  const settings = get().settings;
  const manifest = getModelManifest(targetModelId);
  const resolved = resolveGenerationSettings(settings, targetModelId);
  const effectivePromptMode = asstNode.metadata?.promptMode ?? resolved.boris2PromptMode;
  const effectiveReasoning =
    manifest.isReasoningModel && (asstNode.metadata?.reasoningEnabled ?? resolved.reasoningEnabled);

  const branch = getActiveBranchNodes({ ...conv, activeLeafId: userNode.id }, get().nodesById);
  const priorNodes = branch.slice(0, -1);
  const historyInputs = priorNodes.map((n) => ({
    role: n.role,
    text: n.role === 'user' ? n.rawContent : n.answer || n.rawContent,
    thinking: n.thinking,
  }));
  const enabledTools = enabledToolsFromSettings(settings);
  const toolsSysPrompt = enabledTools.length > 0 ? buildToolsSystemPrompt(enabledTools) : '';

  const startMs = Date.now();
  const baseRaw = asstNode.rawContent || asstNode.answer || '';

  const updateAsst = (patch: Partial<ChatNode>) => {
    const cur = get().nodesById[asstNode.id];
    if (!cur) return;
    const updated: ChatNode = { ...cur, ...patch };
    set((s) => ({
      nodesById: s.nodesById[updated.id] ? { ...s.nodesById, [updated.id]: updated } : s.nodesById,
    }));
  };

  set({
    isGenerating: true,
    activeStreamingNodeId: asstNode.id,
    activeCompareStreamingNodeId: null,
    primaryStartTimeMs: startMs,
    compareStartTimeMs: null,
    primaryThinkStartMs: null,
    primaryThinkAccumMs: asstNode.metadata?.thinkingDurationMs ?? 0,
    compareThinkStartMs: null,
    compareThinkAccumMs: 0,
    liveTokensPerSec: 0,
    liveWarning: null,
    runtimeError: null,
    swarmProgress: null,
  });
  updateAsst({ status: 'streaming', errorMessage: undefined });

  let checkpointTimer: ReturnType<typeof setInterval> | null = null;
  let lastDbPersistMs = Date.now();
  let pendingDbPersist: Promise<void> = Promise.resolve();

  const persistThrottled = (flushImmediate = false) => {
    const now = Date.now();
    const cur = get().nodesById[asstNode.id];
    if (!cur) return;
    if (flushImmediate || now - lastDbPersistMs > 600) {
      lastDbPersistMs = now;
      pendingDbPersist = pendingDbPersist
        .then(() => (get().nodesById[cur.id] ? saveNodeOnly(cur) : undefined))
        .catch(() => {});
    }
  };

  try {
    await ensureModelReadyInWorker(targetModelId, set, get);

    const tokenCache = new Map<string, number>();
    const encodeAsync = (s: string) => inferenceClient.encodeText(s, targetModelId);
    const warmCount = async (serialized: string): Promise<number> => {
      const cached = tokenCache.get(serialized);
      if (cached !== undefined) return cached;
      const ids = await encodeAsync(serialized);
      tokenCache.set(serialized, ids.length);
      return ids.length;
    };

    let built = buildContinuePrompt({
      currentUserMessage: userNode.rawContent,
      historyOnActiveBranch: historyInputs,
      systemPrompt: settings.systemPrompt,
      toolsSystemPrompt: toolsSysPrompt,
      modelId: targetModelId,
      boris2PromptMode: effectivePromptMode,
      reasoningEnabled: effectiveReasoning,
      keepReasoning: settings.keepReasoning,
      multiTurnEnabled: settings.multiTurnEnabled,
      multiTurnCount: settings.multiTurnCount,
      maxNewTokens: resolved.maxNewTokens,
      existingRawContent: baseRaw,
      existingAnswer: asstNode.answer,
      countTokens: (s) => tokenCache.get(s) ?? Math.ceil(s.length / 3) + 16,
    });

    for (let iter = 0; iter < 64; iter++) {
      const missing = new Set<string>();
      built = buildContinuePrompt({
        currentUserMessage: userNode.rawContent,
        historyOnActiveBranch: historyInputs,
        systemPrompt: settings.systemPrompt,
        toolsSystemPrompt: toolsSysPrompt,
        modelId: targetModelId,
        boris2PromptMode: effectivePromptMode,
        reasoningEnabled: effectiveReasoning,
        keepReasoning: settings.keepReasoning,
        multiTurnEnabled: settings.multiTurnEnabled,
        multiTurnCount: settings.multiTurnCount,
        maxNewTokens: resolved.maxNewTokens,
        existingRawContent: baseRaw,
        existingAnswer: asstNode.answer,
        countTokens: (s) => {
          const c = tokenCache.get(s);
          if (c === undefined) missing.add(s);
          return c ?? Math.ceil(s.length / 3) + 16;
        },
      });
      if (missing.size === 0) break;
      await Promise.all(Array.from(missing, (s) => warmCount(s)));
    }

    const promptIds = await encodeAsync(built.serialized);
    if (promptIds.length >= manifest.contextLength - 2) {
      updateAsst({
        status: 'complete',
        metadata: {
          ...(asstNode.metadata ?? {
            modelId: targetModelId,
            modelName: manifest.displayName,
            modelRepo: manifest.repo,
            modelRevision: manifest.commit,
            backend: get().engineStatus.backend ?? 'wasm-cpu',
            precision: 'float32',
            doSample: resolved.doSample,
            temperature: resolved.temperature,
            topP: resolved.topP,
            topK: resolved.topK,
            seed: resolved.seed,
            repetitionPenalty: resolved.repetitionPenalty,
            maxNewTokens: resolved.maxNewTokens,
            promptTokens: promptIds.length,
            generatedTokens: 0,
            tokensPerSec: 0,
            ttftMs: 0,
            totalMs: 0,
            finishReason: 'length',
          }),
          finishReason: 'length',
        },
      });
      set({
        liveWarning: `Reached the ${manifest.contextLength}-token context limit — cannot continue further.`,
      });
      persistThrottled(true);
      await pendingDbPersist;
      return;
    }

    const effectiveMaxNew = Math.max(
      1,
      Math.min(resolved.maxNewTokens, manifest.contextLength - promptIds.length)
    );
    const parser = effectiveReasoning ? new ThinkingStreamParser() : null;
    if (parser && baseRaw) {
      parser.push(baseRaw);
    }
    let appendedDelta = '';
    let genCount = 0;
    let lastTps = 0;
    let rafPendingLocal = false;
    let thinkAccumMs = asstNode.metadata?.thinkingDurationMs ?? 0;
    let thinkSpanStartMs: number | null = null;

    const pauseContinueThinking = () => {
      if (thinkSpanStartMs !== null) {
        thinkAccumMs += Math.max(0, Date.now() - thinkSpanStartMs);
        thinkSpanStartMs = null;
        set({ primaryThinkStartMs: null, primaryThinkAccumMs: thinkAccumMs });
      }
    };

    const flushContinueUi = (tps: number) => {
      if (tps > 0) lastTps = tps;
      const combinedRaw = baseRaw + appendedDelta;
      if (parser) {
        const parsed = parser.current();
        updateAsst({
          rawContent: combinedRaw,
          thinking: parsed.thinking,
          answer: parsed.answer,
        });
      } else {
        const plainState = parsePlainStreamState(combinedRaw, false);
        updateAsst({
          rawContent: combinedRaw,
          answer: plainState.visible,
        });
      }
      set({
        liveTokensPerSec: tps > 0 ? tps : lastTps,
        liveContextUsed: promptIds.length + genCount,
        liveContextWindow: manifest.contextLength,
      });
      persistThrottled(false);
    };

    checkpointTimer = setInterval(() => flushContinueUi(lastTps), 1200);

    const genResult = await inferenceClient.generate(
      {
        promptIds,
        maxNewTokens: effectiveMaxNew,
        doSample: resolved.doSample,
        temperature: resolved.temperature,
        topP: resolved.topP,
        topK: resolved.topK,
        seed: resolved.seed,
        repetitionPenalty: resolved.repetitionPenalty,
        stopStrings: built.stopStrings,
        stopTokenIds: manifest.stopTokenIds,
        eosTokenId: manifest.architecture.eosTokenId,
        suppressTokenIds: manifest.suppressedTokenIds,
      },
      (ev) => {
        if (ev.tokensPerSec > 0) lastTps = ev.tokensPerSec;
        genCount += 1;
        if (ev.textDelta) {
          appendedDelta += ev.textDelta;
          if (parser) parser.push(ev.textDelta);
        }
        if (parser) {
          const parsed = parser.current();
          if (parsed.phase === 'thinking') {
            if (thinkSpanStartMs === null) {
              thinkSpanStartMs = Date.now();
              set({ primaryThinkStartMs: thinkSpanStartMs, primaryThinkAccumMs: thinkAccumMs });
            }
          } else {
            pauseContinueThinking();
          }
        }
        if (!rafPendingLocal) {
          rafPendingLocal = true;
          const tps = ev.tokensPerSec;
          requestAnimationFrame(() => {
            rafPendingLocal = false;
            flushContinueUi(tps);
          });
        }
      }
    );

    pauseContinueThinking();
    if (checkpointTimer) {
      clearInterval(checkpointTimer);
      checkpointTimer = null;
    }
    await pendingDbPersist;

    const cleanTail = genResult.cleanText ?? appendedDelta;
    const finalRaw =
      genResult.finishReason === 'abort' || userAbortedGeneration
        ? keptPartial(baseRaw + cleanTail) || baseRaw + cleanTail
        : baseRaw + cleanTail;

    let finalThinking = asstNode.thinking;
    let finalAnswer = finalizePlainAnswer(finalRaw);
    if (parser) {
      const finalParser = new ThinkingStreamParser();
      finalParser.push(finalRaw);
      const finalized = finalParser.finalize();
      finalThinking = finalized.thinking;
      finalAnswer = finalized.answer || (finalized.usedFallbackRaw ? finalized.raw : '');
    }

    const prevGenTokens = asstNode.metadata?.generatedTokens ?? 0;
    const prevTotalMs = asstNode.metadata?.totalMs ?? 0;
    const combinedGenTokens = prevGenTokens + genResult.generatedTokens;
    const combinedTotalMs = prevTotalMs + genResult.totalMs;
    const avgTps =
      genResult.generatedTokens > 0
        ? genResult.tokensPerSec
        : combinedGenTokens / Math.max(0.001, combinedTotalMs / 1000);

    const finalStatus: ChatNode['status'] =
      genResult.finishReason === 'abort' || userAbortedGeneration
        ? 'interrupted'
        : genResult.finishReason === 'error'
          ? 'error'
          : 'complete';

    updateAsst({
      rawContent: finalRaw,
      thinking: finalThinking,
      answer: finalAnswer,
      status: finalStatus,
      metadata: {
        modelId: targetModelId,
        modelName: manifest.displayName,
        modelRepo: manifest.repo,
        modelRevision: manifest.commit,
        backend: genResult.backend,
        precision: 'float32',
        doSample: resolved.doSample,
        temperature: resolved.temperature,
        topP: resolved.topP,
        topK: resolved.topK,
        seed: resolved.seed,
        repetitionPenalty: resolved.repetitionPenalty,
        maxNewTokens: effectiveMaxNew,
        promptTokens: promptIds.length,
        generatedTokens: combinedGenTokens,
        tokensPerSec: Number.isFinite(avgTps) ? avgTps : genResult.tokensPerSec,
        ttftMs: asstNode.metadata?.ttftMs ?? genResult.ttftMs,
        totalMs: combinedTotalMs,
        ...(thinkAccumMs > 0 && finalThinking.trim() ? { thinkingDurationMs: thinkAccumMs } : {}),
        finishReason: genResult.finishReason,
        multiTurnUsed: settings.multiTurnEnabled,
        previousMessagesIncluded: asstNode.metadata?.previousMessagesIncluded,
        reasoningEnabled: manifest.isReasoningModel ? effectiveReasoning : undefined,
        promptMode: manifest.supportsChatML ? undefined : effectivePromptMode,
      },
    });
    set({
      liveTokensPerSec: genResult.tokensPerSec,
      liveContextUsed: promptIds.length + genResult.generatedTokens,
      liveContextWindow: manifest.contextLength,
    });
    persistThrottled(true);
    await pendingDbPersist;
  } catch (err) {
    if (checkpointTimer) {
      clearInterval(checkpointTimer);
      checkpointTimer = null;
    }
    const msg = err instanceof Error ? err.message : String(err);
    updateAsst({ status: 'error', errorMessage: msg });
    set({ runtimeError: msg });
    persistThrottled(true);
    await pendingDbPersist;
  } finally {
    if (checkpointTimer) {
      clearInterval(checkpointTimer);
    }
    activeGenerationAbortController = null;
    set({
      isGenerating: false,
      activeStreamingNodeId: null,
      activeCompareStreamingNodeId: null,
      primaryStartTimeMs: null,
      compareStartTimeMs: null,
      primaryThinkStartMs: null,
      primaryThinkAccumMs: 0,
      compareThinkStartMs: null,
      compareThinkAccumMs: 0,
      swarmProgress: null,
      loadProgress: null,
    });
  }
}
