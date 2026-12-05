import {
  getModelManifest,
  MODEL_LIST,
  type ModelId,
} from '../model/manifest';
import type { RandomAccessSource } from './safetensors';

export interface VerifiedStateRecord {
  repo: string;
  commit: string;
  verifiedAt: number;
  files: Record<string, { sizeBytes: number; sha256: string }>;
}

export interface StorageQuotaInfo {
  supported: boolean;
  opfsSupported: boolean;
  quotaBytes: number;
  usageBytes: number;
  availableBytes: number;
  persisted: boolean;
  lowSpaceWarning: boolean;
}

export interface CachedModelStatus {
  modelId: ModelId;
  ready: boolean;
  corruptOrIncomplete: boolean;
  partialBytes: number;
  verifiedRecord: VerifiedStateRecord | null;
}

const ROOT_DIR = 'null-ai';

export async function getStorageQuotaInfo(): Promise<StorageQuotaInfo> {
  const opfsSupported =
    typeof navigator !== 'undefined' &&
    Boolean(navigator.storage && typeof navigator.storage.getDirectory === 'function');
  if (typeof navigator === 'undefined' || !navigator.storage?.estimate) {
    return {
      supported: false,
      opfsSupported,
      quotaBytes: 0,
      usageBytes: 0,
      availableBytes: 0,
      persisted: false,
      lowSpaceWarning: false,
    };
  }
  const est = await navigator.storage.estimate();
  const persisted = navigator.storage.persisted ? await navigator.storage.persisted() : false;
  const quotaBytes = est.quota ?? 0;
  const usageBytes = est.usage ?? 0;
  const availableBytes = Math.max(0, quotaBytes - usageBytes);
  // Warn if less than 750 MB free
  const lowSpaceWarning = quotaBytes > 0 && availableBytes < 750 * 1024 * 1024;
  return {
    supported: true,
    opfsSupported,
    quotaBytes,
    usageBytes,
    availableBytes,
    persisted,
    lowSpaceWarning,
  };
}

export async function requestPersistentStorage(): Promise<boolean> {
  if (typeof navigator === 'undefined' || !navigator.storage?.persist) return false;
  try {
    return await navigator.storage.persist();
  } catch {
    return false;
  }
}

export async function getModelOpfsDir(
  create = false,
  modelId: ModelId = 'boris-2-think'
): Promise<FileSystemDirectoryHandle> {
  const manifest = getModelManifest(modelId);
  const root = await navigator.storage.getDirectory();
  const appDir = await root.getDirectoryHandle(ROOT_DIR, { create });
  const modelDir = await appDir.getDirectoryHandle(manifest.id, { create });
  return modelDir.getDirectoryHandle(manifest.commit, { create });
}

export async function readVerifiedRecord(
  modelId: ModelId = 'boris-2-think'
): Promise<VerifiedStateRecord | null> {
  try {
    const manifest = getModelManifest(modelId);
    const dir = await getModelOpfsDir(false, modelId);
    const fh = await dir.getFileHandle('manifest-verified.json', { create: false });
    const file = await fh.getFile();
    const text = await file.text();
    const rec = JSON.parse(text) as VerifiedStateRecord;
    if (rec.commit !== manifest.commit) return null;
    return rec;
  } catch {
    return null;
  }
}

export async function checkCachedModelStatus(
  modelId: ModelId = 'boris-2-think'
): Promise<CachedModelStatus> {
  const manifest = getModelManifest(modelId);
  try {
    const dir = await getModelOpfsDir(false, modelId);
    const rec = await readVerifiedRecord(modelId);
    if (rec) {
      let allPresent = true;
      for (const spec of manifest.files) {
        if (!spec.requiredForInference) continue;
        try {
          const fh = await dir.getFileHandle(spec.path, { create: false });
          const f = await fh.getFile();
          if (f.size !== spec.sizeBytes) {
            allPresent = false;
            break;
          }
        } catch {
          allPresent = false;
          break;
        }
      }
      if (allPresent) {
        return {
          modelId,
          ready: true,
          corruptOrIncomplete: false,
          partialBytes: 0,
          verifiedRecord: rec,
        };
      }
      return {
        modelId,
        ready: false,
        corruptOrIncomplete: true,
        partialBytes: 0,
        verifiedRecord: null,
      };
    }

    let partialBytes = 0;
    for (const spec of manifest.files) {
      try {
        const fh = await dir.getFileHandle(`${spec.path}.partial`, { create: false });
        const f = await fh.getFile();
        partialBytes += f.size;
      } catch {
        try {
          const fh = await dir.getFileHandle(spec.path, { create: false });
          const f = await fh.getFile();
          partialBytes += f.size;
        } catch {
          // ignore
        }
      }
    }
    return {
      modelId,
      ready: false,
      corruptOrIncomplete: partialBytes > 0,
      partialBytes,
      verifiedRecord: null,
    };
  } catch {
    return {
      modelId,
      ready: false,
      corruptOrIncomplete: false,
      partialBytes: 0,
      verifiedRecord: null,
    };
  }
}

export async function checkAllCachedModelStatuses(): Promise<Record<ModelId, CachedModelStatus>> {
  const results = await Promise.all(
    MODEL_LIST.map((m) => checkCachedModelStatus(m.id))
  );
  const out = {} as Record<ModelId, CachedModelStatus>;
  for (const r of results) {
    out[r.modelId] = r;
  }
  return out;
}

export async function clearOpfsModelCache(modelId?: ModelId): Promise<void> {
  try {
    const root = await navigator.storage.getDirectory();
    if (!modelId) {
      await root.removeEntry(ROOT_DIR, { recursive: true });
      return;
    }
    const appDir = await root.getDirectoryHandle(ROOT_DIR, { create: false });
    await appDir.removeEntry(modelId, { recursive: true });
  } catch {
    // Directory might not exist
  }
}

export class OpfsSyncRandomAccessSource implements RandomAccessSource {
  public readonly byteLength: number;

  constructor(private readonly handle: FileSystemSyncAccessHandle) {
    this.byteLength = handle.getSize();
  }

  readBytes(offset: number, length: number): Uint8Array {
    const buf = new Uint8Array(length);
    let readTotal = 0;
    while (readTotal < length) {
      const n = this.handle.read(buf.subarray(readTotal), { at: offset + readTotal });
      if (n <= 0) {
        throw new Error(`Unexpected EOF reading OPFS handle at offset ${offset + readTotal}`);
      }
      readTotal += n;
    }
    return buf;
  }
}
