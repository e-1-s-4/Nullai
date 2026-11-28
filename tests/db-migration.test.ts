import test from 'node:test';
import assert from 'node:assert/strict';
import { DB_VERSION, DEFAULT_SETTINGS, migrateNullAiDb, type NullAiDbSchema } from '../lib/chat/db';
import type { IDBPDatabase } from 'idb';

test('migrateNullAiDb creates required stores and indexes on fresh install and handles v1 -> v2 upgrade', () => {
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

  assert.equal(DB_VERSION, 2);

  // Fresh install (oldVersion = 0)
  migrateNullAiDb(mockDb, 0);
  assert.deepEqual(createdStores, [
    { name: 'conversations', keyPath: 'id', indexes: ['by-updatedAt'] },
    { name: 'nodes', keyPath: 'id', indexes: ['by-conversationId'] },
    { name: 'settings', keyPath: undefined, indexes: [] },
  ]);

  // Upgrade v1 -> v2 should be non-destructive (no duplicate store creation)
  const beforeCount = createdStores.length;
  migrateNullAiDb(mockDb, 1);
  assert.equal(createdStores.length, beforeCount);
});

test('DEFAULT_SETTINGS enforces privacy-safe single-turn defaults and zero-temperature greedy parity', () => {
  assert.equal(DEFAULT_SETTINGS.multiTurnEnabled, false);
  assert.equal(DEFAULT_SETTINGS.temperature, 0);
  assert.equal(DEFAULT_SETTINGS.repetitionPenalty, 1.0);
  assert.equal(DEFAULT_SETTINGS.maxNewTokens, 512);
  assert.equal(DEFAULT_SETTINGS.expandThinkingByDefault, false);
});
