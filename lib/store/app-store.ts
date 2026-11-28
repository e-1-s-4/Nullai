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
  type ChatNode,
  type Conversation,
} from '../chat/tree';
import { buildPrompt } from '../chat/prompt';
import { ThinkingStreamParser } from '../chat/stream-parser';
import {
  exportActiveBranchMarkdown,
  exportConversationsJson,
  importMarkdownAsLinearConversation,
  parseAndValidateJsonImport,
} from '../chat/export-import';
import {
  checkCachedModelStatus,
  getStorageQuotaInfo,
  type StorageQuotaInfo,
} from '../inference/opfs-storage';
import { inferenceClient } from '../inference/client';
import type { BackendKind, EngineStatus, LoadProgress } from '../inference/types';
import { BORIS2_THINK_MANIFEST } from '../model/manifest';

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

export interface AppState {
  hydrated: boolean;
  conversations: Conversation[];
  nodesById: Record<string, ChatNode>;
  activeConversationId: string | null;
  settings: AppSettings;

  // Runtime & download state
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
  thinkingStartTimeMs: number | null;
  liveTokensPerSec: number;
  liveWarning: string | null;

  // UI modals & panels
  sidebarOpen: boolean;
  settingsOpen: boolean;
  searchOpen: boolean;

  // Actions
  bootstrap: () => Promise<void>;
  refreshStorageStatus: () => Promise<void>;
  downloadAndStart: (preferredBackend?: 'auto' | BackendKind) => Promise<void>;
  loadCachedModel: (preferredBackend?: 'auto' | BackendKind) => Promise<void>;
  abortLoadOrGeneration: () => Promise<void>;
  clearModelCacheOnly: () => Promise<void>;
  deleteAllUserData: () => Promise<void>;

  createNewChat: () => void;
  selectConversation: (id: string) => void;
  renameConversation: (id: string, title: string) => Promise<void>;
  deleteConversation: (id: string) => Promise<void>;
  togglePinConversation: (id: string) => Promise<void>;

  sendPrompt: (text: string) => Promise<void>;
  editUserNode: (nodeId: string, newText: string) => Promise<void>;
  regenerateAssistantNode: (assistantNodeId: string) => Promise<void>;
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
      const minStorage = 67_108_864;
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

let activeParser: ThinkingStreamParser | null = null;
let activeAssistantNodeId: string | null = null;
let rafPending = false;
let lastDbPersistMs = 0;
let bootstrapPromise: Promise<void> | null = null;
let deviceLostUnsub: (() => void) | null = null;
let generationLock = false;
let userCancelledLoad = false;

export const useAppStore = create<AppState>((set, get) => ({
  hydrated: false,
  conversations: [],
  nodesById: {},
  activeConversationId: null,
  settings: DEFAULT_SETTINGS,

  modelCached: false,
  cacheCorruptOrIncomplete: false,
  partialCacheBytes: 0,
  quotaInfo: null,
  capabilities: null,
  engineStatus: {
    state: 'uninitialized',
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
  thinkingStartTimeMs: null,
  liveTokensPerSec: 0,
  liveWarning: null,

  sidebarOpen: true,
  settingsOpen: false,
  searchOpen: false,

  async bootstrap() {
    if (get().hydrated) return;
    if (bootstrapPromise) return bootstrapPromise;

    bootstrapPromise = (async () => {
      const [caps, { conversations, nodes, settings }, cacheStat, quota] = await Promise.all([
        detectCapabilities(),
        loadAllConversationsAndNodes(),
        checkCachedModelStatus(),
        getStorageQuotaInfo(),
      ]);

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
        set({
          runtimeError: `WebGPU device lost (${reason}). Re-initializing from local cache…`,
          isDownloadingOrLoading: true,
          engineStatus: { ...cur.engineStatus, state: 'loading', backend: null, error: reason },
        });
        try {
          const status = await inferenceClient.loadCached('auto', (p) => set({ loadProgress: p }));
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
      set({
        hydrated: true,
        conversations: sortedConvs,
        nodesById: nodes,
        activeConversationId: sortedConvs[0]?.id ?? null,
        settings,
        capabilities: caps,
        modelCached: cacheStat.ready,
        cacheCorruptOrIncomplete: cacheStat.corruptOrIncomplete,
        partialCacheBytes: cacheStat.partialBytes,
        quotaInfo: quota,
        sidebarOpen: typeof window !== 'undefined' ? window.innerWidth >= 768 : true,
      });

      // If cached weights exist and are intact, load them into the worker automatically on startup
      if (cacheStat.ready) {
        void get().loadCachedModel('auto');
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
    const [cacheStat, quota] = await Promise.all([
      checkCachedModelStatus(),
      getStorageQuotaInfo(),
    ]);
    set({
      modelCached: cacheStat.ready,
      cacheCorruptOrIncomplete: cacheStat.corruptOrIncomplete,
      partialCacheBytes: cacheStat.partialBytes,
      quotaInfo: quota,
    });
  },

  async downloadAndStart(preferredBackend = 'auto') {
    if (get().isDownloadingOrLoading) return;
    userCancelledLoad = false;
    set({
      isDownloadingOrLoading: true,
      runtimeError: null,
      multiTabConflict: false,
      loadProgress: {
        stage: 'checking',
        loadedBytes: 0,
        totalBytes: BORIS2_THINK_MANIFEST.totalDownloadBytes,
        message: 'Preparing local OPFS cache…',
      },
    });
    try {
      const status = await inferenceClient.downloadAndLoad(preferredBackend, (progress) => {
        set({ loadProgress: progress });
      });
      await get().refreshStorageStatus();
      set({
        engineStatus: status,
        modelCached: true,
        cacheCorruptOrIncomplete: false,
        isDownloadingOrLoading: false,
        loadProgress: null,
      });
    } catch (err) {
      const e = err as Error & { code?: string };
      await get().refreshStorageStatus();
      const cancelled = userCancelledLoad;
      userCancelledLoad = false;
      const msg = e.message || 'Failed to download or initialize model.';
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

  async loadCachedModel(preferredBackend = 'auto') {
    if (get().isDownloadingOrLoading) return;
    userCancelledLoad = false;
    set({
      isDownloadingOrLoading: true,
      runtimeError: null,
      multiTabConflict: false,
      loadProgress: {
        stage: 'loading',
        loadedBytes: 0,
        totalBytes: 34,
        message: 'Loading cached Boris-2-Think weights…',
      },
    });
    try {
      const status = await inferenceClient.loadCached(preferredBackend, (progress) => {
        set({ loadProgress: progress });
      });
      set({
        engineStatus: status,
        modelCached: true,
        isDownloadingOrLoading: false,
        loadProgress: null,
      });
    } catch (err) {
      const e = err as Error & { code?: string };
      await get().refreshStorageStatus();
      const cancelled = userCancelledLoad;
      userCancelledLoad = false;
      const msg = e.message || 'Failed to load cached model.';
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
    await inferenceClient.abort();
  },

  async clearModelCacheOnly() {
    if (get().isGenerating) await inferenceClient.abort();
    await inferenceClient.clearCache();
    await get().refreshStorageStatus();
    set({
      modelCached: false,
      engineStatus: {
        state: 'uninitialized',
        backend: null,
        precision: 'float32',
        kvCacheEnabled: true,
        adapterInfo: null,
      },
      loadProgress: null,
      runtimeError: null,
    });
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
        // ignore cache storage cleanup failure
      }
    }
    await get().refreshStorageStatus();
    set({
      conversations: [],
      nodesById: {},
      activeConversationId: null,
      settings: DEFAULT_SETTINGS,
      modelCached: false,
      engineStatus: {
        state: 'uninitialized',
        backend: null,
        precision: 'float32',
        kvCacheEnabled: true,
        adapterInfo: null,
      },
      loadProgress: null,
      runtimeError: null,
      liveWarning: null,
    });
  },

  createNewChat() {
    set({ activeConversationId: null, liveWarning: null });
  },

  selectConversation(id: string) {
    set({ activeConversationId: id, liveWarning: null });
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
        ? { isGenerating: false, activeStreamingNodeId: null, thinkingStartTimeMs: null }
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

  async sendPrompt(text: string) {
    const trimmed = text.trim();
    if (!trimmed || get().isGenerating || generationLock) return;
    if (get().engineStatus.state !== 'ready') {
      set({ runtimeError: 'Model is not loaded yet. Click "Download and start" first.' });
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
  },

  async updateSettings(patch: Partial<AppSettings>) {
    const next = { ...get().settings, ...patch };
    set({ settings: next });
    await saveSettingsToDb(next);
  },

  async resetSettings() {
    const next = { ...DEFAULT_SETTINGS };
    set({ settings: next });
    await saveSettingsToDb(next);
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

  const settings = get().settings;
  const branch = getActiveBranchNodes({ ...conv, activeLeafId: userNodeId }, get().nodesById);
  const priorNodes = branch.slice(0, -1); // exclude current userNode

  // Create streaming assistant node early so any prompt/tokenizer error is also recorded on it cleanly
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
  };

  const resAsst = appendNodeToTree(conv, get().nodesById, asstNode);
  const startNodes = { ...get().nodesById };
  for (const u of resAsst.updatedNodes) startNodes[u.id] = u;

  activeParser = new ThinkingStreamParser();
  activeAssistantNodeId = asstNode.id;
  lastDbPersistMs = Date.now();
  const thinkingStartMs = Date.now();
  let thinkingEndedMs: number | null = null;
  let pendingDbPersist: Promise<void> = Promise.resolve();

  set({
    conversations: sortConversations(
      get().conversations.map((c) => (c.id === conv.id ? resAsst.conversation : c))
    ),
    nodesById: startNodes,
    isGenerating: true,
    activeStreamingNodeId: asstNode.id,
    thinkingStartTimeMs: thinkingStartMs,
    liveTokensPerSec: 0,
    liveWarning: null,
    runtimeError: null,
  });

  let checkpointTimer: ReturnType<typeof setInterval> | null = null;
  let lastTps = 0;

  try {
    await saveConversationAndNodes(resAsst.conversation, resAsst.updatedNodes);

    const tokenCache = new Map<string, number>();
    const encodeAsync = async (s: string) => inferenceClient.encodeText(s);

    const historyInputs = priorNodes.map((n) => ({
      role: n.role,
      text: n.role === 'user' ? n.rawContent : n.answer || n.rawContent,
    }));

    const warmCount = async (serialized: string): Promise<number> => {
      const cached = tokenCache.get(serialized);
      if (cached !== undefined) return cached;
      const ids = await encodeAsync(serialized);
      tokenCache.set(serialized, ids.length);
      return ids.length;
    };

    // Re-run buildPrompt iteratively until every candidate evaluated by buildPrompt has exact worker token counts
    let exactBuilt = buildPrompt({
      currentUserMessage: userNode.rawContent,
      historyOnActiveBranch: historyInputs,
      systemPrompt: settings.systemPrompt,
      multiTurnEnabled: settings.multiTurnEnabled,
      multiTurnCount: settings.multiTurnCount,
      maxNewTokens: settings.maxNewTokens,
      countTokens: (s) => tokenCache.get(s) ?? Math.ceil(s.length / 3) + 16,
    });

    for (let iter = 0; iter < 64; iter++) {
      const missing = new Set<string>();
      exactBuilt = buildPrompt({
        currentUserMessage: userNode.rawContent,
        historyOnActiveBranch: historyInputs,
        systemPrompt: settings.systemPrompt,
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
      Math.min(settings.maxNewTokens, BORIS2_THINK_MANIFEST.contextLength - promptIds.length)
    );

    let warning: string | null = null;
    if (exactBuilt.currentMessageTruncated) {
      warning = 'Your message exceeded the 2048-token context window and was truncated.';
    } else if (exactBuilt.droppedHistoryMessages > 0) {
      warning = `Dropped ${exactBuilt.droppedHistoryMessages} older message(s) to fit the 2048-token context window.`;
    } else if (exactBuilt.templateMarkersNeutralized) {
      warning = 'ChatML control markers in input were neutralized to protect prompt structure.';
    }
    if (warning) {
      set({ liveWarning: warning });
    }

    const flushUi = (tps: number) => {
      if (!activeParser || !activeAssistantNodeId) return;
      const parsed = activeParser.current();
      if (thinkingEndedMs === null && parsed.answer.length > 0 && parsed.thinking.length > 0) {
        thinkingEndedMs = Date.now();
      }
      const curNode = get().nodesById[activeAssistantNodeId];
      if (!curNode) return;
      const updated: ChatNode = {
        ...curNode,
        rawContent: parsed.raw,
        thinking: parsed.thinking,
        answer: parsed.answer,
      };
      set((s) => ({
        nodesById: { ...s.nodesById, [updated.id]: updated },
        liveTokensPerSec: tps,
      }));
      const now = Date.now();
      if (now - lastDbPersistMs > 600) {
        lastDbPersistMs = now;
        pendingDbPersist = pendingDbPersist
          .then(() => (get().nodesById[updated.id] ? saveNodeOnly(updated) : undefined))
          .catch(() => {});
      }
    };

    // Fallback timer ensures background tabs (where rAF pauses) still checkpoint partial output
    checkpointTimer = setInterval(() => {
      flushUi(lastTps);
    }, 1200);

    const genResult = await inferenceClient.generate(
      {
        promptIds,
        maxNewTokens: effectiveMaxNew,
        temperature: settings.temperature,
        topP: settings.topP,
        repetitionPenalty: settings.repetitionPenalty,
        stopStrings: BORIS2_THINK_MANIFEST.stopStrings,
        eosTokenId: BORIS2_THINK_MANIFEST.architecture.eosTokenId,
      },
      (ev) => {
        if (!activeParser) return;
        lastTps = ev.tokensPerSec;
        if (ev.textDelta) {
          activeParser.push(ev.textDelta);
        }
        if (!rafPending) {
          rafPending = true;
          const tps = ev.tokensPerSec;
          requestAnimationFrame(() => {
            rafPending = false;
            flushUi(tps);
          });
        }
      }
    );

    if (checkpointTimer) {
      clearInterval(checkpointTimer);
      checkpointTimer = null;
    }
    await pendingDbPersist;

    const finalParsed = activeParser.finalize();
    const curNode = get().nodesById[asstNode.id];
    if (!curNode) {
      return;
    }

    const finalStatus: ChatNode['status'] =
      genResult.finishReason === 'abort'
        ? 'interrupted'
        : genResult.finishReason === 'error'
          ? 'error'
          : 'complete';
    const thinkingDurationMs =
      thinkingEndedMs !== null
        ? Math.max(0, thinkingEndedMs - thinkingStartMs)
        : finalParsed.thinking.trim()
          ? genResult.totalMs
          : undefined;

    const finalNode: ChatNode = {
      ...curNode,
      rawContent: genResult.cleanText || finalParsed.raw,
      thinking: finalParsed.thinking,
      answer: finalParsed.answer || (finalParsed.usedFallbackRaw ? finalParsed.raw : ''),
      status: finalStatus,
      metadata: {
        modelRepo: BORIS2_THINK_MANIFEST.repo,
        modelRevision: BORIS2_THINK_MANIFEST.commit,
        backend: genResult.backend,
        precision: genResult.precision,
        temperature: settings.temperature,
        topP: settings.topP,
        repetitionPenalty: settings.repetitionPenalty,
        maxNewTokens: effectiveMaxNew,
        promptTokens: genResult.promptTokens,
        generatedTokens: genResult.generatedTokens,
        tokensPerSec: genResult.tokensPerSec,
        ttftMs: genResult.ttftMs,
        totalMs: genResult.totalMs,
        ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
        finishReason: genResult.finishReason,
        multiTurnUsed: settings.multiTurnEnabled,
        previousMessagesIncluded: exactBuilt.messages.filter((m) => m.role !== 'system').length - 1,
      },
    };

    await saveNodeOnly(finalNode);
    set((s) => ({
      nodesById: s.nodesById[finalNode.id]
        ? { ...s.nodesById, [finalNode.id]: finalNode }
        : s.nodesById,
      isGenerating: false,
      activeStreamingNodeId: null,
      thinkingStartTimeMs: null,
      liveTokensPerSec: genResult.tokensPerSec,
    }));
  } catch (err) {
    if (checkpointTimer) {
      clearInterval(checkpointTimer);
      checkpointTimer = null;
    }
    await pendingDbPersist;
    const msg = err instanceof Error ? err.message : String(err);
    const curNode = get().nodesById[asstNode.id];
    if (curNode) {
      const errNode: ChatNode = {
        ...curNode,
        status: 'error',
        errorMessage: msg,
      };
      await saveNodeOnly(errNode);
      set((s) => ({
        nodesById: s.nodesById[errNode.id]
          ? { ...s.nodesById, [errNode.id]: errNode }
          : s.nodesById,
        isGenerating: false,
        activeStreamingNodeId: null,
        thinkingStartTimeMs: null,
        runtimeError: msg,
      }));
    } else {
      set({
        isGenerating: false,
        activeStreamingNodeId: null,
        thinkingStartTimeMs: null,
      });
    }
  } finally {
    if (checkpointTimer) {
      clearInterval(checkpointTimer);
    }
    rafPending = false;
    activeParser = null;
    activeAssistantNodeId = null;
    if (get().activeStreamingNodeId === asstNode.id) {
      set({
        isGenerating: false,
        activeStreamingNodeId: null,
        thinkingStartTimeMs: null,
      });
    }
  }
}
