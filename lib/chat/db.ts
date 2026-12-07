import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import { getModelManifest, MODEL_LIST, type ModelId } from '../model/manifest';
import type { BackendKind } from '../inference/types';
import type { Boris2PromptMode } from './prompt';
import type { ChatNode, Conversation } from './tree';

export type ThemeMode = 'light' | 'dark' | 'system';
export type AccentId = 'slate' | 'emerald' | 'indigo' | 'amber';
export type FontSizeId = 'sm' | 'md' | 'lg';
export type PreferredBackend = 'auto' | BackendKind;

export interface ModelGenerationConfig {
  useRecommendedSettings: boolean;
  doSample: boolean;
  temperature: number;
  topP: number;
  topK: number;
  repetitionPenalty: number;
  maxNewTokens: number;
  seed: number | null;
  promptMode: Boris2PromptMode;
  reasoningEnabled: boolean;
}

export interface AppSettings {
  theme: ThemeMode;
  accent: AccentId;
  fontSize: FontSizeId;
  activeModelId: ModelId;
  compareModelId: ModelId | null;
  preferredBackend: PreferredBackend;
  // Synced active-model settings mirrors (backward compatible with legacy v1-v3 readers)
  boris2PromptMode: Boris2PromptMode;
  useRecommendedSettings: boolean;
  systemPrompt: string;
  doSample: boolean;
  temperature: number;
  topP: number;
  topK: number;
  repetitionPenalty: number;
  maxNewTokens: number;
  seed: number | null;
  expandThinkingByDefault: boolean;
  reasoningEnabled: boolean;
  keepReasoning: boolean;
  // Per-model persisted settings (DB_VERSION >= 4)
  modelConfigs: Record<ModelId, ModelGenerationConfig>;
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

export function getDefaultModelConfig(modelId: ModelId): ModelGenerationConfig {
  const manifest = getModelManifest(modelId);
  const rec = manifest.recommendedSettings;
  return {
    useRecommendedSettings: true,
    doSample: rec.doSample,
    temperature: rec.temperature,
    topP: rec.topP,
    topK: rec.topK,
    repetitionPenalty: rec.repetitionPenalty,
    maxNewTokens: rec.maxNewTokens,
    seed: rec.seed,
    promptMode: rec.promptMode,
    reasoningEnabled: rec.reasoningEnabled,
  };
}

export function createDefaultModelConfigs(): Record<ModelId, ModelGenerationConfig> {
  return {
    'boris-2-think': getDefaultModelConfig('boris-2-think'),
    'boris-2': getDefaultModelConfig('boris-2'),
    'klm-1.6': getDefaultModelConfig('klm-1.6'),
    'klm-1.6-chat': getDefaultModelConfig('klm-1.6-chat'),
  };
}

export function clampModelConfig(
  modelId: ModelId,
  raw: Partial<ModelGenerationConfig>
): ModelGenerationConfig {
  const manifest = getModelManifest(modelId);
  const def = getDefaultModelConfig(modelId);
  const doSample =
    typeof raw.doSample === 'boolean' ? raw.doSample : def.doSample;
  const rawTemp =
    typeof raw.temperature === 'number' && Number.isFinite(raw.temperature)
      ? raw.temperature
      : def.temperature;
  const temperature = Math.max(0, Math.min(2.0, Math.round(rawTemp * 100) / 100));
  const rawTopP =
    typeof raw.topP === 'number' && Number.isFinite(raw.topP) ? raw.topP : def.topP;
  const topP = Math.max(0.05, Math.min(1.0, Math.round(rawTopP * 100) / 100));
  const rawTopK =
    typeof raw.topK === 'number' && Number.isFinite(raw.topK) ? raw.topK : def.topK;
  const topK = Math.max(0, Math.min(1000, Math.floor(rawTopK)));
  const rawRep =
    typeof raw.repetitionPenalty === 'number' && Number.isFinite(raw.repetitionPenalty)
      ? raw.repetitionPenalty
      : def.repetitionPenalty;
  const repetitionPenalty = Math.max(1.0, Math.min(2.0, Math.round(rawRep * 100) / 100));
  const rawMax =
    typeof raw.maxNewTokens === 'number' && Number.isFinite(raw.maxNewTokens)
      ? raw.maxNewTokens
      : def.maxNewTokens;
  const maxNewTokens = Math.max(16, Math.min(manifest.contextLength, Math.round(rawMax)));
  const seed =
    typeof raw.seed === 'number' && Number.isFinite(raw.seed) ? Math.trunc(raw.seed) : null;
  const promptMode: Boris2PromptMode = manifest.supportsChatML
    ? 'qa'
    : raw.promptMode === 'qa' || raw.promptMode === 'completion'
      ? raw.promptMode
      : def.promptMode;
  const reasoningEnabled = manifest.isReasoningModel
    ? typeof raw.reasoningEnabled === 'boolean'
      ? raw.reasoningEnabled
      : def.reasoningEnabled
    : false;
  const useRecommendedSettings =
    typeof raw.useRecommendedSettings === 'boolean'
      ? raw.useRecommendedSettings
      : def.useRecommendedSettings;

  return {
    useRecommendedSettings,
    doSample,
    temperature,
    topP,
    topK,
    repetitionPenalty,
    maxNewTokens,
    seed,
    promptMode,
    reasoningEnabled,
  };
}

export function isModelConfigModified(
  config: ModelGenerationConfig,
  modelId: ModelId
): boolean {
  const def = getDefaultModelConfig(modelId);
  if (!config.useRecommendedSettings) return true;
  return (
    config.doSample !== def.doSample ||
    config.temperature !== def.temperature ||
    config.topP !== def.topP ||
    config.topK !== def.topK ||
    config.repetitionPenalty !== def.repetitionPenalty ||
    config.maxNewTokens !== def.maxNewTokens ||
    config.seed !== def.seed ||
    config.promptMode !== def.promptMode ||
    config.reasoningEnabled !== def.reasoningEnabled
  );
}

const DEFAULT_ACTIVE_CONFIG = getDefaultModelConfig('boris-2-think');

export const DEFAULT_SETTINGS: AppSettings = {
  theme: 'system',
  accent: 'slate',
  fontSize: 'md',
  activeModelId: 'boris-2-think',
  compareModelId: null,
  preferredBackend: 'auto',
  boris2PromptMode: DEFAULT_ACTIVE_CONFIG.promptMode,
  useRecommendedSettings: DEFAULT_ACTIVE_CONFIG.useRecommendedSettings,
  systemPrompt: '',
  doSample: DEFAULT_ACTIVE_CONFIG.doSample,
  temperature: DEFAULT_ACTIVE_CONFIG.temperature,
  topP: DEFAULT_ACTIVE_CONFIG.topP,
  topK: DEFAULT_ACTIVE_CONFIG.topK,
  repetitionPenalty: DEFAULT_ACTIVE_CONFIG.repetitionPenalty,
  maxNewTokens: DEFAULT_ACTIVE_CONFIG.maxNewTokens,
  seed: DEFAULT_ACTIVE_CONFIG.seed,
  expandThinkingByDefault: false,
  reasoningEnabled: DEFAULT_ACTIVE_CONFIG.reasoningEnabled,
  keepReasoning: true,
  modelConfigs: createDefaultModelConfigs(),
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
  doSample: boolean;
  temperature: number;
  topP: number;
  topK: number;
  repetitionPenalty: number;
  maxNewTokens: number;
  seed: number | null;
  reasoningEnabled: boolean;
  boris2PromptMode: Boris2PromptMode;
  usingRecommended: boolean;
  modified: boolean;
}

export function syncTopLevelFromModelConfig(
  settings: AppSettings,
  modelId: ModelId = settings.activeModelId
): AppSettings {
  const cfg = settings.modelConfigs?.[modelId] ?? getDefaultModelConfig(modelId);
  return {
    ...settings,
    activeModelId: modelId,
    useRecommendedSettings: cfg.useRecommendedSettings,
    doSample: cfg.doSample,
    temperature: cfg.temperature,
    topP: cfg.topP,
    topK: cfg.topK,
    repetitionPenalty: cfg.repetitionPenalty,
    maxNewTokens: cfg.maxNewTokens,
    seed: cfg.seed,
    boris2PromptMode: cfg.promptMode,
    reasoningEnabled: cfg.reasoningEnabled,
  };
}

export function migrateSettingsRecord(saved?: Partial<AppSettings> | null): AppSettings {
  if (!saved) {
    return syncTopLevelFromModelConfig({
      ...DEFAULT_SETTINGS,
      modelConfigs: createDefaultModelConfigs(),
    });
  }

  const activeId = getModelManifest(saved.activeModelId).id;
  const defaults = createDefaultModelConfigs();
  const hasSavedModelConfigs = Boolean(saved.modelConfigs && typeof saved.modelConfigs === 'object');

  const modelConfigs: Record<ModelId, ModelGenerationConfig> = {
    'boris-2-think': defaults['boris-2-think'],
    'boris-2': defaults['boris-2'],
    'klm-1.6': defaults['klm-1.6'],
    'klm-1.6-chat': defaults['klm-1.6-chat'],
  };

  for (const m of MODEL_LIST) {
    const id = m.id;
    const savedPerModel = saved.modelConfigs?.[id];
    if (savedPerModel) {
      modelConfigs[id] = clampModelConfig(id, savedPerModel);
    } else if (!hasSavedModelConfigs && id === activeId) {
      // Legacy v1-v3 flat record upgrade: preserve user's active customization (if not using recommended)
      const useRec = saved.useRecommendedSettings ?? true;
      if (!useRec) {
        modelConfigs[id] = clampModelConfig(id, {
          useRecommendedSettings: false,
          doSample:
            typeof saved.doSample === 'boolean'
              ? saved.doSample
              : (saved.temperature ?? defaults[id].temperature) > 0,
          temperature: saved.temperature,
          topP: saved.topP,
          topK: saved.topK,
          repetitionPenalty: saved.repetitionPenalty,
          maxNewTokens: saved.maxNewTokens,
          seed: saved.seed,
          promptMode: saved.boris2PromptMode,
          reasoningEnabled: saved.reasoningEnabled,
        });
      } else {
        modelConfigs[id] = clampModelConfig(id, {
          useRecommendedSettings: true,
          reasoningEnabled:
            m.isReasoningModel && typeof saved.reasoningEnabled === 'boolean'
              ? saved.reasoningEnabled
              : defaults[id].reasoningEnabled,
        });
      }
    }
  }

  const preferredBackend: PreferredBackend =
    saved.preferredBackend === 'webgpu' || saved.preferredBackend === 'wasm-cpu'
      ? saved.preferredBackend
      : 'auto';

  const base: AppSettings = {
    ...DEFAULT_SETTINGS,
    ...saved,
    activeModelId: activeId,
    compareModelId:
      saved.compareModelId && saved.compareModelId !== activeId
        ? getModelManifest(saved.compareModelId).id
        : null,
    preferredBackend,
    modelConfigs,
  };
  return syncTopLevelFromModelConfig(base, activeId);
}

export function getRecommendedSettingsPatch(modelId: ModelId): Partial<AppSettings> {
  const manifest = getModelManifest(modelId);
  const rec = manifest.recommendedSettings;
  return {
    useRecommendedSettings: true,
    doSample: rec.doSample,
    temperature: rec.temperature,
    topP: rec.topP,
    topK: rec.topK,
    repetitionPenalty: rec.repetitionPenalty,
    maxNewTokens: rec.maxNewTokens,
    seed: rec.seed,
    reasoningEnabled: rec.reasoningEnabled,
    boris2PromptMode: rec.promptMode,
  };
}

export function getGenerationConfigPatch(modelId: ModelId): Partial<ModelGenerationConfig> {
  const manifest = getModelManifest(modelId);
  const gc = manifest.recommendedSettings.generationConfigDefaults;
  return {
    useRecommendedSettings: false,
    doSample: gc.doSample,
    temperature: gc.temperature,
    topP: gc.topP,
    topK: gc.topK,
    repetitionPenalty: gc.repetitionPenalty,
    maxNewTokens: gc.maxNewTokens,
    seed: null,
    promptMode: manifest.recommendedSettings.promptMode,
    reasoningEnabled: manifest.isReasoningModel ? manifest.recommendedSettings.reasoningEnabled : false,
  };
}

export function resolveGenerationSettings(
  settings: AppSettings,
  modelId: ModelId = settings.activeModelId
): ResolvedGenerationSettings {
  const manifest = getModelManifest(modelId);
  const rec = manifest.recommendedSettings;
  const perModel = settings.modelConfigs?.[modelId];
  const cfg: ModelGenerationConfig = perModel
    ? clampModelConfig(modelId, perModel)
    : clampModelConfig(modelId, {
        useRecommendedSettings: settings.useRecommendedSettings,
        doSample: settings.doSample,
        temperature: settings.temperature,
        topP: settings.topP,
        topK: settings.topK,
        repetitionPenalty: settings.repetitionPenalty,
        maxNewTokens: settings.maxNewTokens,
        seed: settings.seed,
        promptMode: settings.boris2PromptMode,
        reasoningEnabled: settings.reasoningEnabled,
      });

  if (cfg.useRecommendedSettings) {
    return {
      doSample: rec.doSample,
      temperature: rec.temperature,
      topP: rec.topP,
      topK: rec.topK,
      repetitionPenalty: rec.repetitionPenalty,
      maxNewTokens: rec.maxNewTokens,
      seed: cfg.seed,
      reasoningEnabled: manifest.isReasoningModel ? cfg.reasoningEnabled : rec.reasoningEnabled,
      boris2PromptMode: rec.promptMode,
      usingRecommended: true,
      modified: isModelConfigModified(
        {
          ...getDefaultModelConfig(modelId),
          seed: cfg.seed,
          reasoningEnabled: manifest.isReasoningModel ? cfg.reasoningEnabled : rec.reasoningEnabled,
        },
        modelId
      ),
    };
  }
  return {
    doSample: cfg.doSample,
    temperature: cfg.temperature,
    topP: cfg.topP,
    topK: cfg.topK,
    repetitionPenalty: cfg.repetitionPenalty,
    maxNewTokens: cfg.maxNewTokens,
    seed: cfg.seed,
    reasoningEnabled: manifest.isReasoningModel ? cfg.reasoningEnabled : false,
    boris2PromptMode: cfg.promptMode,
    usingRecommended: false,
    modified: true,
  };
}

export const DB_NAME = 'null-ai-db';
export const DB_VERSION = 4;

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
  if (oldVersion < 4) {
    // v4 adds per-model modelConfigs and doSample/topK/seed persisted cleanly via migrateSettingsRecord()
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
    settings: migrateSettingsRecord(savedSettings),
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
