import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clampModelConfig,
  DB_VERSION,
  DEFAULT_SETTINGS,
  getDefaultModelConfig,
  getGenerationConfigPatch,
  getRecommendedSettingsPatch,
  isModelConfigModified,
  migrateNullAiDb,
  migrateSettingsRecord,
  resolveGenerationSettings,
  syncTopLevelFromModelConfig,
  type NullAiDbSchema,
} from '../lib/chat/db';
import type { IDBPDatabase } from 'idb';

test('migrateNullAiDb creates required stores and indexes on fresh install and handles v1/v2/v3 -> v4 upgrades', () => {
  const createdStores: Array<{ name: string; keyPath?: string; indexes: string[] }> = [];

  const mockDb = {
    createObjectStore(name: string, opts?: { keyPath?: string }) {
      const storeRec = { name, keyPath: opts?.keyPath, indexes: [] as string[] };
      createdStores.push(storeRec);
      return {
        createIndex(idxName: string) {
          storeRec.indexes.push(idxName);
        },
      };
    },
  } as unknown as IDBPDatabase<NullAiDbSchema>;

  assert.equal(DB_VERSION, 4);

  // Fresh install (oldVersion = 0)
  migrateNullAiDb(mockDb, 0);
  assert.deepEqual(createdStores, [
    { name: 'conversations', keyPath: 'id', indexes: ['by-updatedAt'] },
    { name: 'nodes', keyPath: 'id', indexes: ['by-conversationId'] },
    { name: 'settings', keyPath: undefined, indexes: [] },
  ]);

  // Upgrade v1 -> v4, v2 -> v4, v3 -> v4 should be non-destructive (no duplicate store creation)
  const beforeCount = createdStores.length;
  migrateNullAiDb(mockDb, 1);
  migrateNullAiDb(mockDb, 2);
  migrateNullAiDb(mockDb, 3);
  assert.equal(createdStores.length, beforeCount);
});

test('DEFAULT_SETTINGS enables privacy-safe single-turn defaults and HF Model Card recommended presets', () => {
  assert.equal(DEFAULT_SETTINGS.multiTurnEnabled, false);
  assert.equal(DEFAULT_SETTINGS.useRecommendedSettings, true);
  assert.equal(DEFAULT_SETTINGS.doSample, false);
  assert.equal(DEFAULT_SETTINGS.temperature, 0);
  assert.equal(DEFAULT_SETTINGS.topP, 1.0);
  assert.equal(DEFAULT_SETTINGS.topK, 0);
  assert.equal(DEFAULT_SETTINGS.repetitionPenalty, 1.0);
  assert.equal(DEFAULT_SETTINGS.maxNewTokens, 200);
  assert.equal(DEFAULT_SETTINGS.seed, null);
  assert.equal(DEFAULT_SETTINGS.expandThinkingByDefault, false);

  // Recommended mode resolves per-model HF Model Card defaults & native promptMode
  const thinkRec = resolveGenerationSettings(DEFAULT_SETTINGS, 'boris-2-think');
  assert.equal(thinkRec.usingRecommended, true);
  assert.equal(thinkRec.modified, false);
  assert.equal(thinkRec.doSample, false);
  assert.equal(thinkRec.temperature, 0);
  assert.equal(thinkRec.topP, 1.0);
  assert.equal(thinkRec.topK, 0);
  assert.equal(thinkRec.repetitionPenalty, 1.0);
  assert.equal(thinkRec.maxNewTokens, 200);
  assert.equal(thinkRec.reasoningEnabled, true);
  assert.equal(thinkRec.boris2PromptMode, 'qa');

  const borisRec = resolveGenerationSettings(DEFAULT_SETTINGS, 'boris-2');
  assert.equal(borisRec.usingRecommended, true);
  assert.equal(borisRec.modified, false);
  assert.equal(borisRec.doSample, false);
  assert.equal(borisRec.temperature, 0);
  assert.equal(borisRec.topP, 1.0);
  assert.equal(borisRec.topK, 0);
  assert.equal(borisRec.repetitionPenalty, 1.0);
  assert.equal(borisRec.maxNewTokens, 40);
  assert.equal(borisRec.reasoningEnabled, false);
  assert.equal(borisRec.boris2PromptMode, 'completion');

  const klmRec = resolveGenerationSettings(DEFAULT_SETTINGS, 'klm-1.6');
  assert.equal(klmRec.usingRecommended, true);
  assert.equal(klmRec.modified, false);
  assert.equal(klmRec.doSample, true);
  assert.equal(klmRec.temperature, 0.7);
  assert.equal(klmRec.topP, 0.9);
  assert.equal(klmRec.topK, 0);
  assert.equal(klmRec.repetitionPenalty, 1.0);
  assert.equal(klmRec.maxNewTokens, 200);
  assert.equal(klmRec.reasoningEnabled, false);
  assert.equal(klmRec.boris2PromptMode, 'completion');

  // HF generation_config.json preset patches expose secondary sampling profiles cleanly
  const thinkGc = getGenerationConfigPatch('boris-2-think');
  assert.equal(thinkGc.useRecommendedSettings, false);
  assert.equal(thinkGc.doSample, true);
  assert.equal(thinkGc.temperature, 0.7);
  assert.equal(thinkGc.topP, 0.9);
  assert.equal(thinkGc.repetitionPenalty, 1.1);
  assert.equal(thinkGc.maxNewTokens, 512);

  const borisGc = getGenerationConfigPatch('boris-2');
  assert.equal(borisGc.useRecommendedSettings, false);
  assert.equal(borisGc.doSample, true);
  assert.equal(borisGc.temperature, 0.8);
  assert.equal(borisGc.topP, 0.95);
  assert.equal(borisGc.repetitionPenalty, 1.0);
  assert.equal(borisGc.maxNewTokens, 128);

  // Manual custom settings override per-model defaults, while base models clamp reasoningEnabled to false
  const custom = resolveGenerationSettings(
    {
      ...DEFAULT_SETTINGS,
      modelConfigs: {
        ...DEFAULT_SETTINGS.modelConfigs,
        'klm-1.6': clampModelConfig('klm-1.6', {
          useRecommendedSettings: false,
          promptMode: 'qa',
          doSample: true,
          temperature: 0.25,
          topP: 0.85,
          topK: 40,
          repetitionPenalty: 1.15,
          maxNewTokens: 256,
          seed: 77,
          reasoningEnabled: true,
        }),
      },
    },
    'klm-1.6'
  );
  assert.equal(custom.usingRecommended, false);
  assert.equal(custom.modified, true);
  assert.equal(custom.doSample, true);
  assert.equal(custom.temperature, 0.25);
  assert.equal(custom.topP, 0.85);
  assert.equal(custom.topK, 40);
  assert.equal(custom.repetitionPenalty, 1.15);
  assert.equal(custom.maxNewTokens, 256);
  assert.equal(custom.seed, 77);
  assert.equal(custom.reasoningEnabled, false);
  assert.equal(custom.boris2PromptMode, 'qa');

  // getRecommendedSettingsPatch resets model presets cleanly
  const klmPatch = getRecommendedSettingsPatch('klm-1.6');
  assert.equal(klmPatch.useRecommendedSettings, true);
  assert.equal(klmPatch.doSample, true);
  assert.equal(klmPatch.maxNewTokens, 200);
  assert.equal(klmPatch.boris2PromptMode, 'completion');
  assert.equal(klmPatch.reasoningEnabled, false);
});

test('Per-model modelConfigs persist independently across model switches and upgrade legacy v1-v3 records', () => {
  // 1. Switching activeModelId via syncTopLevelFromModelConfig preserves each model's own customization
  const withCustomModels = {
    ...DEFAULT_SETTINGS,
    modelConfigs: {
      ...DEFAULT_SETTINGS.modelConfigs,
      'boris-2-think': clampModelConfig('boris-2-think', {
        useRecommendedSettings: false,
        doSample: true,
        temperature: 0.55,
        topK: 32,
        seed: 123,
        maxNewTokens: 320,
      }),
      'boris-2': clampModelConfig('boris-2', {
        useRecommendedSettings: false,
        promptMode: 'qa',
        doSample: true,
        temperature: 0.9,
        maxNewTokens: 96,
      }),
    },
  };

  const onThink = syncTopLevelFromModelConfig(withCustomModels, 'boris-2-think');
  assert.equal(onThink.temperature, 0.55);
  assert.equal(onThink.topK, 32);
  assert.equal(onThink.seed, 123);

  const onBoris = syncTopLevelFromModelConfig(onThink, 'boris-2');
  assert.equal(onBoris.temperature, 0.9);
  assert.equal(onBoris.boris2PromptMode, 'qa');
  assert.equal(onBoris.maxNewTokens, 96);

  // Boris-2 custom edit didn't overwrite KLM 1.6 defaults or Think custom config
  assert.equal(isModelConfigModified(onBoris.modelConfigs['klm-1.6'], 'klm-1.6'), false);
  assert.equal(isModelConfigModified(onBoris.modelConfigs['boris-2-think'], 'boris-2-think'), true);
  assert.deepEqual(onBoris.modelConfigs['klm-1.6'], getDefaultModelConfig('klm-1.6'));

  // 2. Legacy v1-v3 flat record upgrade migrates custom flat fields into active model's modelConfigs
  const legacySaved = {
    activeModelId: 'boris-2' as const,
    useRecommendedSettings: false,
    boris2PromptMode: 'qa' as const,
    temperature: 0.45,
    topP: 0.88,
    repetitionPenalty: 1.12,
    maxNewTokens: 160,
  };
  const migrated = migrateSettingsRecord(legacySaved);
  assert.equal(migrated.activeModelId, 'boris-2');
  assert.equal(migrated.modelConfigs['boris-2'].useRecommendedSettings, false);
  assert.equal(migrated.modelConfigs['boris-2'].temperature, 0.45);
  assert.equal(migrated.modelConfigs['boris-2'].promptMode, 'qa');
  assert.equal(migrated.boris2PromptMode, 'qa');
  // Other models keep their clean HF Model Card defaults
  assert.deepEqual(migrated.modelConfigs['boris-2-think'], getDefaultModelConfig('boris-2-think'));
  assert.deepEqual(migrated.modelConfigs['klm-1.6'], getDefaultModelConfig('klm-1.6'));
  assert.deepEqual(migrated.modelConfigs['klm-1.6-chat'], getDefaultModelConfig('klm-1.6-chat'));

  // KLM 1.6 Chat defaults & 32K context clamping
  const klmChatRec = resolveGenerationSettings(DEFAULT_SETTINGS, 'klm-1.6-chat');
  assert.equal(klmChatRec.usingRecommended, true);
  assert.equal(klmChatRec.doSample, true);
  assert.equal(klmChatRec.temperature, 0.7);
  assert.equal(klmChatRec.topP, 0.9);
  assert.equal(klmChatRec.maxNewTokens, 4096);
  assert.equal(klmChatRec.reasoningEnabled, true);
  assert.equal(klmChatRec.boris2PromptMode, 'qa');

  const clamped8k = clampModelConfig('klm-1.6-chat', { maxNewTokens: 8192 });
  assert.equal(clamped8k.maxNewTokens, 8192);
  const clampedMax = clampModelConfig('klm-1.6-chat', { maxNewTokens: 50000 });
  assert.equal(clampedMax.maxNewTokens, 32768);
});

test('preferredBackend defaults to auto and persists cleanly across settings migrations', () => {
  assert.equal(DEFAULT_SETTINGS.preferredBackend, 'auto');

  const migratedDefault = migrateSettingsRecord({});
  assert.equal(migratedDefault.preferredBackend, 'auto');

  const migratedWebgpu = migrateSettingsRecord({ preferredBackend: 'webgpu' });
  assert.equal(migratedWebgpu.preferredBackend, 'webgpu');

  const migratedCpu = migrateSettingsRecord({ preferredBackend: 'wasm-cpu' });
  assert.equal(migratedCpu.preferredBackend, 'wasm-cpu');

  const migratedInvalid = migrateSettingsRecord({
    preferredBackend: 'invalid-backend' as unknown as 'auto',
  });
  assert.equal(migratedInvalid.preferredBackend, 'auto');
});



