import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import { getModelManifest, type ModelId } from '../model/manifest';
import type { Boris2PromptMode } from './prompt';
import type { ChatNode, Conversation } from './tree';

export type ThemeMode = 'light' | 'dark' | 'system';
export type AccentId = 'slate' | 'emerald' | 'indigo' | 'amber';
export type FontSizeId = 'sm' | 'md' | 'lg';

export interface AppSettings {
  theme: ThemeMode;
  accent: AccentId;
  fontSize: FontSizeId;
  activeModelId: ModelId;
  compareModelId: ModelId | null;
  boris2PromptMode: Boris2PromptMode;
  useRecommendedSettings: boolean;
  systemPrompt: string;
  temperature: number;
  topP: number;
  repetitionPenalty: number;
  maxNewTokens: number;
  expandThinkingByDefault: boolean;
  reasoningEnabled: boolean;
  keepReasoning: boolean;
  toolSearch: boolean;
  toolCalculator: boolean;
  toolWebPage: boolean;
  toolClock: boolean;
  toolWeather: boolean;
  agentMode: boolean;
  agentInstances: number;
  agentTrace: boolean;
  multiTurnEnabled: boolean;
  multiTurnCount: number;
  limitationsDismissed: boolean;
}

export const DEFAULT_SETTINGS: AppSettings = {
  theme: 'system',
  accent: 'slate',
  fontSize: 'md',
  activeModelId: 'boris-2-think',
  compareModelId: null,
  boris2PromptMode: 'qa',
  useRecommendedSettings: true,
  systemPrompt: '',
  temperature: 0.7,
  topP: 0.9,
  repetitionPenalty: 1.1,
  maxNewTokens: 512,
  expandThinkingByDefault: false,
  reasoningEnabled: true,
  keepReasoning: true,
  toolSearch: false,
  toolCalculator: false,
  toolWebPage: false,
  toolClock: false,
  toolWeather: false,
  agentMode: false,
  agentInstances: 4,
  agentTrace: false,
  multiTurnEnabled: false,
  multiTurnCount: 4,
  limitationsDismissed: false,
};

export interface ResolvedGenerationSettings {
  temperature: number;
  topP: number;
  repetitionPenalty: number;
  maxNewTokens: number;
  reasoningEnabled: boolean;
  boris2PromptMode: Boris2PromptMode;
  usingRecommended: boolean;
}

export function getRecommendedSettingsPatch(modelId: ModelId): Partial<AppSettings> {
  const manifest = getModelManifest(modelId);
  const rec = manifest.recommendedSettings;
  return {
    useRecommendedSettings: true,
    temperature: rec.temperature,
    topP: rec.topP,
    repetitionPenalty: rec.repetitionPenalty,
    maxNewTokens: rec.maxNewTokens,
    reasoningEnabled: rec.reasoningEnabled,
    boris2PromptMode: rec.promptMode,
  };
}

export function resolveGenerationSettings(
  settings: AppSettings,
  modelId: ModelId = settings.activeModelId
): ResolvedGenerationSettings {
  const manifest = getModelManifest(modelId);
  const rec = manifest.recommendedSettings;
  if (settings.useRecommendedSettings) {
    return {
      temperature: rec.temperature,
      topP: rec.topP,
      repetitionPenalty: rec.repetitionPenalty,
      maxNewTokens: rec.maxNewTokens,
      reasoningEnabled: manifest.isReasoningModel ? settings.reasoningEnabled : rec.reasoningEnabled,
      boris2PromptMode: rec.promptMode,
      usingRecommended: true,
    };
  }
  return {
    temperature: settings.temperature,
    topP: settings.topP,
    repetitionPenalty: settings.repetitionPenalty,
    maxNewTokens: settings.maxNewTokens,
    reasoningEnabled: manifest.isReasoningModel ? settings.reasoningEnabled : false,
    boris2PromptMode: settings.boris2PromptMode,
    usingRecommended: false,
  };
}

export const DB_NAME = 'null-ai-db';
export const DB_VERSION = 3;

export interface NullAiDbSchema extends DBSchema {
  conversations: {
    key: string;
    value: Conversation;
    indexes: { 'by-updatedAt': number };
  };
  nodes: {
    key: string;
    value: ChatNode;
    indexes: { 'by-conversationId': string };
  };
  settings: {
    key: string;
    value: AppSettings;
  };
}

export function migrateNullAiDb(
  db: IDBPDatabase<NullAiDbSchema>,
  oldVersion: number
): void {
  if (oldVersion < 1) {
    const convStore = db.createObjectStore('conversations', { keyPath: 'id' });
    convStore.createIndex('by-updatedAt', 'updatedAt');

    const nodeStore = db.createObjectStore('nodes', { keyPath: 'id' });
    nodeStore.createIndex('by-conversationId', 'conversationId');

    db.createObjectStore('settings');
  }
  if (oldVersion < 2) {
    // v2 ensures conversations index exists cleanly and allows pinned sorting in memory
  }
  if (oldVersion < 3) {
    // v3 aligns base-model promptMode resolution via resolveGenerationSettings without dropping user records
  }
}

let dbPromise: Promise<IDBPDatabase<NullAiDbSchema>> | null = null;

export function getDb(): Promise<IDBPDatabase<NullAiDbSchema>> {
  if (!dbPromise) {
    dbPromise = openDB<NullAiDbSchema>(DB_NAME, DB_VERSION, {
      upgrade(db, oldVersion) {
        migrateNullAiDb(db, oldVersion);
      },
      blocking() {
        dbPromise = null;
      },
      terminated() {
        dbPromise = null;
      },
    }).catch((err) => {
      dbPromise = null;
      throw err;
    });
  }
  return dbPromise;
}

export async function loadAllConversationsAndNodes(): Promise<{
  conversations: Conversation[];
  nodes: Record<string, ChatNode>;
  settings: AppSettings;
}> {
  const db = await getDb();
  const [convs, allNodes, savedSettings] = await Promise.all([
    db.getAll('conversations'),
    db.getAll('nodes'),
    db.get('settings', 'app'),
  ]);

  const nodes: Record<string, ChatNode> = {};
  const recovered: ChatNode[] = [];
  for (const n of allNodes) {
    if (n.status === 'streaming') {
      const fixed: ChatNode = { ...n, status: 'interrupted' };
      nodes[fixed.id] = fixed;
      recovered.push(fixed);
    } else {
      nodes[n.id] = n;
    }
  }

  if (recovered.length > 0) {
    const tx = db.transaction('nodes', 'readwrite');
    await Promise.all(recovered.map((n) => tx.store.put(n)));
    await tx.done;
  }

  convs.sort((a, b) => {
    if (a.pinned !== b.pinned) return a.pinned ? -1 : 1;
    return b.updatedAt - a.updatedAt;
  });

  return {
    conversations: convs,
    nodes,
    settings: { ...DEFAULT_SETTINGS, ...(savedSettings ?? {}) },
  };
}

export async function saveConversationAndNodes(
  conv: Conversation,
  updatedNodes: ChatNode[]
): Promise<void> {
  const db = await getDb();
  const tx = db.transaction(['conversations', 'nodes'], 'readwrite');
  await tx.objectStore('conversations').put(conv);
  const nodeStore = tx.objectStore('nodes');
  for (const n of updatedNodes) {
    await nodeStore.put(n);
  }
  await tx.done;
}

export async function saveNodeOnly(node: ChatNode): Promise<void> {
  const db = await getDb();
  await db.put('nodes', node);
}

export async function saveConversationOnly(conv: Conversation): Promise<void> {
  const db = await getDb();
  await db.put('conversations', conv);
}

export async function deleteConversationFromDb(conversationId: string): Promise<void> {
  const db = await getDb();
  const tx = db.transaction(['conversations', 'nodes'], 'readwrite');
  await tx.objectStore('conversations').delete(conversationId);
  const nodeStore = tx.objectStore('nodes');
  const keys = await nodeStore.index('by-conversationId').getAllKeys(conversationId);
  for (const k of keys) {
    await nodeStore.delete(k);
  }
  await tx.done;
}

export async function saveSettingsToDb(settings: AppSettings): Promise<void> {
  const db = await getDb();
  await db.put('settings', settings, 'app');
}

export async function clearAllIdbData(): Promise<void> {
  const db = await getDb();
  const tx = db.transaction(['conversations', 'nodes', 'settings'], 'readwrite');
  await tx.objectStore('conversations').clear();
  await tx.objectStore('nodes').clear();
  await tx.objectStore('settings').clear();
  await tx.done;
}
