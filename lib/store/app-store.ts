'use client';

import { create } from 'zustand';
import {
  clearAllIdbData,
  DEFAULT_SETTINGS,
  deleteConversationFromDb,
  loadAllConversationsAndNodes,
  saveConversationAndNodes,
  saveConversationOnly,
  saveNodeOnly,
  saveSettingsToDb,
  type AppSettings,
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
import { buildPrompt } from '../chat/prompt';
import { keptPartial, ThinkingStreamParser } from '../chat/stream-parser';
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
import { runAgentSwarm, type SwarmLiveProgress } from '../inference/agent-swarm';
import type { BackendKind, EngineStatus, LoadProgress } from '../inference/types';
import {
  getModelLoadTotalSteps,
  getModelManifest,
  type ModelId,
} from '../model/manifest';
import {
  buildToolsSystemPrompt,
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
  hasWebGpuApi: boolean;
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
  thinkingStartTimeMs: number | null;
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
  retryCompareSlot: (assistantNodeId: string) => Promise<void>;
  switchBranch: (nodeId: string, delta: -1 | 1) => Promise<void>;

  updateSettings: (patch: Partial<AppSettings>) => Promise<void>;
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
      hasWebGpuApi: false,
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
  if (hasWebGpuApi && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      const minStorage = 8_519_680;
      hasWebGpu = Boolean(
        adapter &&
          adapter.limits.maxStorageBufferBindingSize >= minStorage &&
          adapter.limits.maxBufferSize >= minStorage &&
          adapter.limits.maxComputeInvocationsPerWorkgroup >= 256
      );
    } catch {
      hasWebGpu = false;
    }
  }
  return {
    hasWebGpu,
    hasWebGpuApi,
    opfsSupported: Boolean(navigator.storage && typeof navigator.storage.getDirectory === 'function'),
    locksSupported: 'locks' in navigator && Boolean(navigator.locks),
    crossOriginIsolated: typeof crossOriginIsolated !== 'undefined' ? crossOriginIsolated : false,
    isChromiumDesktopLikely: isChromium && !isMobile,
    userAgent: ua,
  };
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
  thinkingStartTimeMs: null,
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
        set({
          runtimeError: `WebGPU device lost (${reason}). Re-initializing from local cache…`,
          isDownloadingOrLoading: true,
          engineStatus: { ...cur.engineStatus, state: 'loading', backend: null, error: reason },
        });
        try {
          const status = await inferenceClient.loadCached(
            'auto',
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
        void get().loadCachedModel('auto', activeModelId);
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
    const nextCompare = curSettings.compareModelId === modelId ? null : curSettings.compareModelId;
    const nextSettings: AppSettings = {
      ...curSettings,
      activeModelId: modelId,
      compareModelId: nextCompare,
    };
    const manifest = getModelManifest(modelId);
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

    if (get().isGenerating || get().isDownloadingOrLoading) {
      return;
    }
    const status = get().engineStatus;
    if (cacheStat?.ready) {
      if (status.state !== 'ready' || status.modelId !== modelId) {
        await get().loadCachedModel('auto', modelId);
      }
    } else if (status.modelId && status.modelId !== modelId) {
      await inferenceClient.unload();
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
            thinkingStartTimeMs: null,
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

    const built = buildPrompt({
      currentUserMessage: draftText,
      historyOnActiveBranch: historyInputs,
      systemPrompt: settings.systemPrompt,
      toolsSystemPrompt: toolsSysPrompt,
      modelId: settings.activeModelId,
      boris2PromptMode: settings.boris2PromptMode,
      reasoningEnabled: settings.reasoningEnabled,
      keepReasoning: settings.keepReasoning,
      multiTurnEnabled: settings.multiTurnEnabled,
      multiTurnCount: settings.multiTurnCount,
      maxNewTokens: settings.maxNewTokens,
      countTokens: (s) => Math.ceil(s.length / 3.6) + 8,
    });

    if (state.engineStatus.state === 'ready') {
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
    const activeCached = get().cachedModels[activeId]?.ready || get().engineStatus.state === 'ready';
    if (!activeCached) {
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

  async retryCompareSlot(assistantNodeId: string) {
    if (get().isGenerating || generationLock) return;
    const asst = get().nodesById[assistantNodeId];
    if (!asst || asst.role !== 'assistant' || !asst.parentId || !asst.compareResult) return;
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
      const rest = { ...patch };
      delete rest.activeModelId;
      if (Object.keys(rest).length > 0) {
        const merged = { ...get().settings, ...rest };
        set({ settings: merged });
        await saveSettingsToDb(merged);
      }
      await get().selectActiveModel(patch.activeModelId);
      return;
    }
    const next = { ...get().settings, ...patch };
    set({ settings: next });
    await saveSettingsToDb(next);
  },

  async resetSettings() {
    const next = { ...DEFAULT_SETTINGS };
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
    'auto',
    (p) => set({ loadProgress: p }),
    modelId
  );
  set({ engineStatus: nextStatus, loadProgress: null });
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
    thinkingStartTimeMs: Date.now(),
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
    patch: Partial<CompareBranchResult> & { status?: ChatNode['status']; errorMessage?: string },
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

  const executeModelSlot = async (
    targetModelId: ModelId,
    slot: 'primary' | 'compare'
  ): Promise<void> => {
    const manifest = getModelManifest(targetModelId);
    const enabledTools = enabledToolsFromSettings(settings);
    const historyInputs = priorNodes.map((n) => ({
      role: n.role,
      text: n.role === 'user' ? n.rawContent : n.answer || n.rawContent,
      thinking: n.thinking,
    }));

    const slotStartMs = Date.now();
    set({ thinkingStartTimeMs: slotStartMs, liveTokensPerSec: 0 });
    if (slot === 'compare') {
      set({ activeCompareStreamingNodeId: asstNode.id });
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
          boris2PromptMode: settings.boris2PromptMode,
          userMessage: userNode.rawContent,
          history: historyInputs,
          systemPrompt: settings.systemPrompt,
          reasoningEnabled: settings.reasoningEnabled,
          keepReasoning: settings.keepReasoning,
          multiTurnEnabled: settings.multiTurnEnabled,
          multiTurnCount: settings.multiTurnCount,
          temperature: settings.temperature,
          topP: settings.topP,
          repetitionPenalty: settings.repetitionPenalty,
          maxNewTokens: settings.maxNewTokens,
          enabledTools,
          agentCount: settings.agentInstances,
          returnTrace: settings.agentTrace,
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
          temperature: settings.temperature <= 0 ? 0.7 : settings.temperature,
          topP: settings.topP,
          repetitionPenalty: settings.repetitionPenalty,
          maxNewTokens: settings.maxNewTokens,
          promptTokens: outcome.promptTokens,
          generatedTokens: outcome.totalGeneratedTokens,
          tokensPerSec: outcome.tokensPerSec,
          ttftMs: outcome.agentMeta.routeMs,
          totalMs: outcome.latencyMs,
          finishReason: userAbortedGeneration || outcome.stopped ? 'abort' : 'stop',
          multiTurnUsed: settings.multiTurnEnabled,
          reasoningEnabled: manifest.isReasoningModel ? settings.reasoningEnabled : undefined,
          promptMode: manifest.supportsChatML ? undefined : settings.boris2PromptMode,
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

    // 2. Single-trajectory generation + optional KLM Tool Call Loop
    let checkpointTimer: ReturnType<typeof setInterval> | null = null;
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

      const toolsSysPrompt =
        enabledTools.length > 0 ? buildToolsSystemPrompt(enabledTools) : '';
      const intermediateToolMessages: Array<{ role: 'assistant' | 'tool'; content: string }> = [];
      const steps: ToolStep[] = [];
      const maxRounds = enabledTools.length > 0 ? 4 : 1;

      let totalGeneratedTokens = 0;
      let totalMs = 0;
      let firstRoundPromptTokens = 0;
      let firstRoundTtftMs = 0;
      let lastTps = 0;
      let lastFinishReason: 'stop' | 'length' | 'abort' | 'error' = 'stop';
      let lastBackend: BackendKind = get().engineStatus.backend ?? 'wasm-cpu';
      let finalRawContent = '';
      let finalThinking = '';
      let finalAnswer = '';
      let thinkingEndedMs: number | null = null;
      let effectiveBudgetForMetadata = settings.maxNewTokens;
      let previousMessagesIncluded = 0;

      for (let round = 0; round < maxRounds; round++) {
        if (userAbortedGeneration) break;
        const remainingBudget = Math.max(1, settings.maxNewTokens - totalGeneratedTokens);
        if (remainingBudget <= 0) break;

        let exactBuilt = buildPrompt({
          currentUserMessage: userNode.rawContent,
          historyOnActiveBranch: historyInputs,
          systemPrompt: settings.systemPrompt,
          toolsSystemPrompt: toolsSysPrompt,
          modelId: targetModelId,
          boris2PromptMode: settings.boris2PromptMode,
          reasoningEnabled: settings.reasoningEnabled,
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
            currentUserMessage: userNode.rawContent,
            historyOnActiveBranch: historyInputs,
            systemPrompt: settings.systemPrompt,
            toolsSystemPrompt: toolsSysPrompt,
            modelId: targetModelId,
            boris2PromptMode: settings.boris2PromptMode,
            reasoningEnabled: settings.reasoningEnabled,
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

        const useThinkParser =
          (manifest.supportsChatML || Boolean(manifest.supportsThinkingTokens)) &&
          settings.reasoningEnabled;
        const roundParser = useThinkParser ? new ThinkingStreamParser() : null;
        let roundPlainBuffer = '';
        let roundGenCount = 0;
        let rafPendingLocal = false;

        const stripPlainToolTag = (text: string): { visible: string; pendingTool: string | null } => {
          const callIdx = text.indexOf('<tool_call>');
          if (callIdx !== -1) {
            const tail = text.slice(callIdx);
            const kind = tail.includes('"calculator"')
              ? 'calculator'
              : tail.includes('"web_search"')
                ? 'search'
                : 'tool';
            return { visible: text.slice(0, callIdx).trimEnd(), pendingTool: kind };
          }
          const lt = text.lastIndexOf('<');
          if (lt !== -1 && '<tool_call>'.startsWith(text.slice(lt))) {
            return { visible: text.slice(0, lt).trimEnd(), pendingTool: null };
          }
          return { visible: text, pendingTool: null };
        };

        const flushStreamUi = (tps: number) => {
          lastTps = tps;
          if (roundParser) {
            const parsed = roundParser.current();
            if (thinkingEndedMs === null && parsed.answer.length > 0 && parsed.thinking.length > 0) {
              thinkingEndedMs = Date.now();
            }
            const transientSteps = parsed.pendingToolCall
              ? [
                  ...steps,
                  {
                    tool: parsed.pendingToolCall.tool,
                    status: 'pending' as const,
                    think: parsed.thinking,
                  },
                ]
              : steps;
            patchSlot(slot, {
              rawContent: (exactBuilt.assistantOpeningPrefix || '') + parsed.raw,
              thinking: parsed.thinking,
              answer: parsed.answer,
              steps: transientSteps.length > 0 ? transientSteps : undefined,
            });
          } else {
            const stripped = stripPlainToolTag(roundPlainBuffer);
            const transientSteps = stripped.pendingTool
              ? [
                  ...steps,
                  {
                    tool: stripped.pendingTool,
                    status: 'pending' as const,
                  },
                ]
              : steps;
            patchSlot(slot, {
              rawContent: (exactBuilt.assistantOpeningPrefix || '') + roundPlainBuffer,
              thinking: '',
              answer: stripped.visible,
              steps: transientSteps.length > 0 ? transientSteps : undefined,
            });
          }
          set({
            liveTokensPerSec: tps,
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
            temperature: settings.temperature,
            topP: settings.topP,
            repetitionPenalty: settings.repetitionPenalty,
            stopStrings: exactBuilt.stopStrings,
            eosTokenId: manifest.architecture.eosTokenId,
            suppressTokenIds: manifest.suppressedTokenIds,
          },
          (ev) => {
            lastTps = ev.tokensPerSec;
            roundGenCount += 1;
            if (ev.textDelta) {
              if (roundParser) roundParser.push(ev.textDelta);
              else roundPlainBuffer += ev.textDelta;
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

        if (checkpointTimer) {
          clearInterval(checkpointTimer);
          checkpointTimer = null;
        }
        await pendingDbPersist;

        totalGeneratedTokens += genResult.generatedTokens;
        totalMs += genResult.totalMs;
        if (round === 0) firstRoundTtftMs = genResult.ttftMs;
        lastBackend = genResult.backend;
        lastFinishReason = genResult.finishReason;

        const cleanRoundBody = genResult.cleanText || roundPlainBuffer;
        const rawCandidate = (exactBuilt.assistantOpeningPrefix || '') + cleanRoundBody;
        const fullRoundRaw =
          genResult.finishReason === 'abort' || userAbortedGeneration
            ? keptPartial(rawCandidate) || rawCandidate
            : rawCandidate;

        if (roundParser) {
          const finalParsed = roundParser.finalize();
          finalRawContent = fullRoundRaw;
          finalThinking = finalParsed.thinking;
          finalAnswer =
            finalParsed.answer || (finalParsed.usedFallbackRaw ? finalParsed.raw : '');
        } else {
          finalRawContent = fullRoundRaw;
          finalThinking = '';
          const callAt = fullRoundRaw.indexOf('<tool_call>');
          finalAnswer = (callAt === -1 ? fullRoundRaw : fullRoundRaw.slice(0, callAt)).trim();
        }

        // Check for tool calls if tools are enabled and not aborted
        if (
          enabledTools.length === 0 ||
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
            think: finalThinking,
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
            enabledTools,
            finalThinking
          );
          steps[stepIdx] = outcome.step;
          roundToolOutputs.push(outcome.modelText);
          patchSlot(slot, { steps: [...steps] });
        }

        if (limitHit || roundToolOutputs.length === 0 || userAbortedGeneration) {
          break;
        }
        intermediateToolMessages.push({ role: 'assistant', content: fullRoundRaw });
        for (const outText of roundToolOutputs) {
          intermediateToolMessages.push({ role: 'tool', content: outText });
        }
      }

      const finalStatus: ChatNode['status'] =
        lastFinishReason === 'abort' || userAbortedGeneration
          ? 'interrupted'
          : lastFinishReason === 'error'
            ? 'error'
            : 'complete';

      const thinkingDurationMs =
        thinkingEndedMs !== null
          ? Math.max(0, thinkingEndedMs - slotStartMs)
          : finalThinking.trim()
            ? totalMs
            : undefined;

      const avgTps = totalGeneratedTokens / Math.max(0.001, totalMs / 1000);
      const metadata: AssistantMetadata = {
        modelId: targetModelId,
        modelName: manifest.displayName,
        modelRepo: manifest.repo,
        modelRevision: manifest.commit,
        backend: lastBackend,
        precision: 'float32',
        temperature: settings.temperature,
        topP: settings.topP,
        repetitionPenalty: settings.repetitionPenalty,
        maxNewTokens: effectiveBudgetForMetadata,
        promptTokens: firstRoundPromptTokens,
        generatedTokens: totalGeneratedTokens,
        tokensPerSec: Number.isFinite(avgTps) ? avgTps : lastTps,
        ttftMs: firstRoundTtftMs,
        totalMs,
        ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
        finishReason: lastFinishReason,
        multiTurnUsed: settings.multiTurnEnabled,
        previousMessagesIncluded,
        reasoningEnabled: manifest.isReasoningModel ? settings.reasoningEnabled : undefined,
        promptMode: manifest.supportsChatML ? undefined : settings.boris2PromptMode,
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
      await pendingDbPersist;
    }
  };

  try {
    // Primary model trajectory
    await executeModelSlot(primaryModelId, 'primary');

    // Sequential Side-by-Side Compare model trajectory (if selected & not aborted)
    if (compareModelId && !userAbortedGeneration) {
      await executeModelSlot(compareModelId, 'compare');
      // Restore primary model in worker afterward if both are cached so next turn is fast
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
    set({
      isGenerating: false,
      activeStreamingNodeId: null,
      activeCompareStreamingNodeId: null,
      thinkingStartTimeMs: null,
      swarmProgress: null,
      loadProgress: null,
    });
    // Generation finalized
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
  const settings = get().settings;
  const compareModelId = asstNode.compareResult.modelId;
  const primaryModelId = settings.activeModelId;
  const manifest = getModelManifest(compareModelId);

  const branch = getActiveBranchNodes({ ...conv, activeLeafId: userNode.id }, get().nodesById);
  const priorNodes = branch.slice(0, -1);

  const updateCompare = (
    patch: Partial<CompareBranchResult>,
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
    if (flushImmediate) {
      void saveNodeOnly(updated);
    }
  };

  updateCompare(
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
    await ensureModelReadyInWorker(compareModelId, set, get);
    const enabledTools = enabledToolsFromSettings(settings);
    const historyInputs = priorNodes.map((n) => ({
      role: n.role,
      text: n.role === 'user' ? n.rawContent : n.answer || n.rawContent,
      thinking: n.thinking,
    }));
    const slotStartMs = Date.now();
    set({ thinkingStartTimeMs: slotStartMs, liveTokensPerSec: 0 });

    if (settings.agentMode) {
      const outcome = await runAgentSwarm({
        modelId: compareModelId,
        boris2PromptMode: settings.boris2PromptMode,
        userMessage: userNode.rawContent,
        history: historyInputs,
        systemPrompt: settings.systemPrompt,
        reasoningEnabled: settings.reasoningEnabled,
        keepReasoning: settings.keepReasoning,
        multiTurnEnabled: settings.multiTurnEnabled,
        multiTurnCount: settings.multiTurnCount,
        temperature: settings.temperature,
        topP: settings.topP,
        repetitionPenalty: settings.repetitionPenalty,
        maxNewTokens: settings.maxNewTokens,
        enabledTools,
        agentCount: settings.agentInstances,
        returnTrace: settings.agentTrace,
        onProgress: (p) => set({ swarmProgress: p }),
        isCancelled: () => userAbortedGeneration,
      });
      const finalStatus: ChatNode['status'] =
        userAbortedGeneration || outcome.stopped ? 'interrupted' : 'complete';
      updateCompare(
        {
          rawContent: outcome.winnerRawOutput,
          thinking: outcome.winnerThinking,
          answer: outcome.winnerAnswer || outcome.winnerRawOutput,
          steps: outcome.steps.length > 0 ? outcome.steps : undefined,
          agent: outcome.agentMeta,
          status: finalStatus,
          metadata: {
            modelId: compareModelId,
            modelName: manifest.displayName,
            modelRepo: manifest.repo,
            modelRevision: manifest.commit,
            backend: outcome.backend,
            precision: 'float32',
            temperature: settings.temperature <= 0 ? 0.7 : settings.temperature,
            topP: settings.topP,
            repetitionPenalty: settings.repetitionPenalty,
            maxNewTokens: settings.maxNewTokens,
            promptTokens: outcome.promptTokens,
            generatedTokens: outcome.totalGeneratedTokens,
            tokensPerSec: outcome.tokensPerSec,
            ttftMs: outcome.agentMeta.routeMs,
            totalMs: outcome.latencyMs,
            finishReason: userAbortedGeneration || outcome.stopped ? 'abort' : 'stop',
            multiTurnUsed: settings.multiTurnEnabled,
            reasoningEnabled: manifest.isReasoningModel ? settings.reasoningEnabled : undefined,
            promptMode: manifest.supportsChatML ? undefined : settings.boris2PromptMode,
          },
        },
        true
      );
    } else {
      const tokenCache = new Map<string, number>();
      const encodeAsync = (s: string) => inferenceClient.encodeText(s, compareModelId);
      const warmCount = async (serialized: string): Promise<number> => {
        const cached = tokenCache.get(serialized);
        if (cached !== undefined) return cached;
        const ids = await encodeAsync(serialized);
        tokenCache.set(serialized, ids.length);
        return ids.length;
      };
      const toolsSysPrompt =
        enabledTools.length > 0 ? buildToolsSystemPrompt(enabledTools) : '';
      let exactBuilt = buildPrompt({
        currentUserMessage: userNode.rawContent,
        historyOnActiveBranch: historyInputs,
        systemPrompt: settings.systemPrompt,
        toolsSystemPrompt: toolsSysPrompt,
        modelId: compareModelId,
        boris2PromptMode: settings.boris2PromptMode,
        reasoningEnabled: settings.reasoningEnabled,
        keepReasoning: settings.keepReasoning,
        multiTurnEnabled: settings.multiTurnEnabled,
        multiTurnCount: settings.multiTurnCount,
        maxNewTokens: settings.maxNewTokens,
        countTokens: (s) => tokenCache.get(s) ?? Math.ceil(s.length / 3) + 16,
      });
      for (let iter = 0; iter < 32; iter++) {
        const missing = new Set<string>();
        exactBuilt = buildPrompt({
          currentUserMessage: userNode.rawContent,
          historyOnActiveBranch: historyInputs,
          systemPrompt: settings.systemPrompt,
          toolsSystemPrompt: toolsSysPrompt,
          modelId: compareModelId,
          boris2PromptMode: settings.boris2PromptMode,
          reasoningEnabled: settings.reasoningEnabled,
          keepReasoning: settings.keepReasoning,
          multiTurnEnabled: settings.multiTurnEnabled,
          multiTurnCount: settings.multiTurnCount,
          maxNewTokens: settings.maxNewTokens,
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
      const effectiveMaxNew = Math.max(
        1,
        Math.min(settings.maxNewTokens, manifest.contextLength - promptIds.length)
      );
      const useThinkParser =
        (manifest.supportsChatML || Boolean(manifest.supportsThinkingTokens)) &&
        settings.reasoningEnabled;
      const parser = useThinkParser ? new ThinkingStreamParser() : null;
      let plainBuf = '';
      let rafLocal = false;
      const genResult = await inferenceClient.generate(
        {
          promptIds,
          maxNewTokens: effectiveMaxNew,
          temperature: settings.temperature,
          topP: settings.topP,
          repetitionPenalty: settings.repetitionPenalty,
          stopStrings: exactBuilt.stopStrings,
          eosTokenId: manifest.architecture.eosTokenId,
          suppressTokenIds: manifest.suppressedTokenIds,
        },
        (ev) => {
          if (ev.textDelta) {
            if (parser) parser.push(ev.textDelta);
            else plainBuf += ev.textDelta;
          }
          if (!rafLocal) {
            rafLocal = true;
            requestAnimationFrame(() => {
              rafLocal = false;
              if (parser) {
                const p = parser.current();
                updateCompare({
                  rawContent: (exactBuilt.assistantOpeningPrefix || '') + p.raw,
                  thinking: p.thinking,
                  answer: p.answer,
                });
              } else {
                updateCompare({
                  rawContent: (exactBuilt.assistantOpeningPrefix || '') + plainBuf,
                  thinking: '',
                  answer: plainBuf,
                });
              }
            });
          }
        }
      );
      const fullRaw = (exactBuilt.assistantOpeningPrefix || '') + (genResult.cleanText || plainBuf);
      const fin = parser ? parser.finalize() : null;
      updateCompare(
        {
          rawContent: fullRaw,
          thinking: fin ? fin.thinking : '',
          answer: fin ? fin.answer || (fin.usedFallbackRaw ? fin.raw : '') : fullRaw.trim(),
          status:
            genResult.finishReason === 'abort' || userAbortedGeneration
              ? 'interrupted'
              : 'complete',
          metadata: {
            modelId: compareModelId,
            modelName: manifest.displayName,
            modelRepo: manifest.repo,
            modelRevision: manifest.commit,
            backend: genResult.backend,
            precision: 'float32',
            temperature: settings.temperature,
            topP: settings.topP,
            repetitionPenalty: settings.repetitionPenalty,
            maxNewTokens: effectiveMaxNew,
            promptTokens: promptIds.length,
            generatedTokens: genResult.generatedTokens,
            tokensPerSec: genResult.tokensPerSec,
            ttftMs: genResult.ttftMs,
            totalMs: genResult.totalMs,
            finishReason: genResult.finishReason,
            multiTurnUsed: settings.multiTurnEnabled,
            reasoningEnabled: manifest.isReasoningModel ? settings.reasoningEnabled : undefined,
            promptMode: manifest.supportsChatML ? undefined : settings.boris2PromptMode,
          },
        },
        true
      );
    }
    if (!userAbortedGeneration && primaryModelId !== compareModelId && get().cachedModels[primaryModelId]?.ready) {
      await ensureModelReadyInWorker(primaryModelId, set, get).catch(() => {});
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    updateCompare({ status: 'error', errorMessage: msg }, true);
  } finally {
    set({
      isGenerating: false,
      activeStreamingNodeId: null,
      activeCompareStreamingNodeId: null,
      thinkingStartTimeMs: null,
      swarmProgress: null,
      loadProgress: null,
    });
  }
}
