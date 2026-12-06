import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DB_VERSION,
  DEFAULT_SETTINGS,
  getRecommendedSettingsPatch,
  migrateNullAiDb,
  resolveGenerationSettings,
  type NullAiDbSchema,
} from '../lib/chat/db';
import type { IDBPDatabase } from 'idb';

test('migrateNullAiDb creates required stores and indexes on fresh install and handles v1/v2 -> v3 upgrades', () => {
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

  assert.equal(DB_VERSION, 3);

  // Fresh install (oldVersion = 0)
  migrateNullAiDb(mockDb, 0);
  assert.deepEqual(createdStores, [
    { name: 'conversations', keyPath: 'id', indexes: ['by-updatedAt'] },
    { name: 'nodes', keyPath: 'id', indexes: ['by-conversationId'] },
    { name: 'settings', keyPath: undefined, indexes: [] },
  ]);

  // Upgrade v1 -> v3 and v2 -> v3 should be non-destructive (no duplicate store creation)
  const beforeCount = createdStores.length;
  migrateNullAiDb(mockDb, 1);
  migrateNullAiDb(mockDb, 2);
  assert.equal(createdStores.length, beforeCount);
});

test('DEFAULT_SETTINGS enables privacy-safe single-turn defaults and Hugging Face recommended presets', () => {
  assert.equal(DEFAULT_SETTINGS.multiTurnEnabled, false);
  assert.equal(DEFAULT_SETTINGS.useRecommendedSettings, true);
  assert.equal(DEFAULT_SETTINGS.temperature, 0.7);
  assert.equal(DEFAULT_SETTINGS.topP, 0.9);
  assert.equal(DEFAULT_SETTINGS.repetitionPenalty, 1.1);
  assert.equal(DEFAULT_SETTINGS.maxNewTokens, 512);
  assert.equal(DEFAULT_SETTINGS.expandThinkingByDefault, false);

  // Recommended mode resolves per-model HF generation_config values & native promptMode
  const thinkRec = resolveGenerationSettings(DEFAULT_SETTINGS, 'boris-2-think');
  assert.equal(thinkRec.usingRecommended, true);
  assert.equal(thinkRec.temperature, 0.7);
  assert.equal(thinkRec.topP, 0.9);
  assert.equal(thinkRec.repetitionPenalty, 1.1);
  assert.equal(thinkRec.maxNewTokens, 512);
  assert.equal(thinkRec.reasoningEnabled, true);
  assert.equal(thinkRec.boris2PromptMode, 'qa');

  const borisRec = resolveGenerationSettings(DEFAULT_SETTINGS, 'boris-2');
  assert.equal(borisRec.usingRecommended, true);
  assert.equal(borisRec.temperature, 0.8);
  assert.equal(borisRec.topP, 0.95);
  assert.equal(borisRec.repetitionPenalty, 1.0);
  assert.equal(borisRec.maxNewTokens, 128);
  assert.equal(borisRec.reasoningEnabled, false);
  assert.equal(borisRec.boris2PromptMode, 'completion');

  const klmRec = resolveGenerationSettings(DEFAULT_SETTINGS, 'klm-1.6');
  assert.equal(klmRec.usingRecommended, true);
  assert.equal(klmRec.temperature, 0.7);
  assert.equal(klmRec.topP, 0.9);
  assert.equal(klmRec.repetitionPenalty, 1.0);
  assert.equal(klmRec.maxNewTokens, 200);
  assert.equal(klmRec.reasoningEnabled, false);
  assert.equal(klmRec.boris2PromptMode, 'completion');

  // Manual custom settings override per-model defaults, while base models clamp reasoningEnabled to false
  const custom = resolveGenerationSettings(
    {
      ...DEFAULT_SETTINGS,
      useRecommendedSettings: false,
      boris2PromptMode: 'qa',
      temperature: 0.25,
      topP: 0.85,
      repetitionPenalty: 1.15,
      maxNewTokens: 256,
      reasoningEnabled: true,
    },
    'klm-1.6'
  );
  assert.equal(custom.usingRecommended, false);
  assert.equal(custom.temperature, 0.25);
  assert.equal(custom.topP, 0.85);
  assert.equal(custom.repetitionPenalty, 1.15);
  assert.equal(custom.maxNewTokens, 256);
  assert.equal(custom.reasoningEnabled, false);
  assert.equal(custom.boris2PromptMode, 'qa');

  // getRecommendedSettingsPatch resets model presets cleanly
  const klmPatch = getRecommendedSettingsPatch('klm-1.6');
  assert.equal(klmPatch.useRecommendedSettings, true);
  assert.equal(klmPatch.maxNewTokens, 200);
  assert.equal(klmPatch.boris2PromptMode, 'completion');
  assert.equal(klmPatch.reasoningEnabled, false);
});
