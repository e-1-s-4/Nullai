import { createSHA256 } from 'hash-wasm';
import {
  formatBytes,
  getModelManifest,
  type ModelFileSpec,
  type ModelId,
} from '../model/manifest';
import {
  getModelOpfsDir,
  requestPersistentStorage,
  type VerifiedStateRecord,
} from './opfs-storage';
import type { LoadProgress } from './types';

const CHUNK_HASH_BYTES = 4 * 1024 * 1024;
const MAX_RETRIES = 4;

export interface ParsedContentRange {
  start: number;
  end: number;
  total: number | null;
}

export function parseContentRange(headerValue: string | null): ParsedContentRange | null {
  if (!headerValue) return null;
  const match = /^bytes\s+(\d+)-(\d+)\/(\d+|\*)$/i.exec(headerValue.trim());
  if (!match) return null;
  const start = Number(match[1]);
  const end = Number(match[2]);
  const total = match[3] === '*' ? null : Number(match[3]);
  if (
    !Number.isSafeInteger(start) ||
    !Number.isSafeInteger(end) ||
    end < start ||
    (total !== null && (!Number.isSafeInteger(total) || total <= end))
  ) {
    return null;
  }
  return { start, end, total };
}

async function hashOpfsFile(
  handle: FileSystemSyncAccessHandle,
  signal: AbortSignal
): Promise<string> {
  const hasher = await createSHA256();
  hasher.init();
  const size = handle.getSize();
  const buf = new Uint8Array(Math.min(CHUNK_HASH_BYTES, Math.max(1, size)));
  let offset = 0;
  while (offset < size) {
    if (signal.aborted) {
      throw new Error('Download aborted');
    }
    const toRead = Math.min(buf.byteLength, size - offset);
    const slice = buf.subarray(0, toRead);
    const n = handle.read(slice, { at: offset });
    if (n <= 0) break;
    hasher.update(slice.subarray(0, n));
    offset += n;
  }
  return hasher.digest('hex');
}

class HttpStatusError extends Error {
  constructor(
    public readonly status: number,
    message: string
  ) {
    super(message);
    this.name = 'HttpStatusError';
  }
}

async function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) throw new Error('Download aborted');
  await new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(new Error('Download aborted'));
    };
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

async function openSyncHandleSafe(
  fh: FileSystemFileHandle,
  label: string
): Promise<FileSystemSyncAccessHandle> {
  try {
    return await fh.createSyncAccessHandle();
  } catch (err) {
    const name = err instanceof Error ? err.name : '';
    const msg = err instanceof Error ? err.message : String(err);
    if (name === 'NoModificationAllowedError' || msg.includes('NoModificationAllowedError')) {
      throw new Error(
        `MULTI_TAB_LOCK: Cannot access OPFS cache (${label}) while another browser tab holds an exclusive lock.`
      );
    }
    throw err;
  }
}

async function downloadSingleFileWithResume(
  dir: FileSystemDirectoryHandle,
  modelDisplayName: string,
  spec: ModelFileSpec,
  baseCompletedBytes: number,
  totalManifestBytes: number,
  onProgress: (p: LoadProgress) => void,
  signal: AbortSignal,
  onWillModifyCache?: () => Promise<void>
): Promise<boolean> {
  try {
    const existingFh = await dir.getFileHandle(spec.path, { create: false });
    const access = await openSyncHandleSafe(existingFh, spec.path);
    try {
      if (access.getSize() === spec.sizeBytes) {
        onProgress({
          stage: 'verifying',
          file: spec.path,
          loadedBytes: baseCompletedBytes + spec.sizeBytes,
          totalBytes: totalManifestBytes,
          message: `Verifying cached ${modelDisplayName} (${spec.path})…`,
        });
        const digest = await hashOpfsFile(access, signal);
        if (digest === spec.sha256) {
          return false;
        }
      }
    } finally {
      access.close();
    }
    await onWillModifyCache?.();
    await dir.removeEntry(spec.path);
  } catch (err) {
    if (signal.aborted) throw err;
    if (err instanceof Error && err.message.startsWith('MULTI_TAB_LOCK:')) throw err;
    // Does not exist yet
  }

  await onWillModifyCache?.();

  const partialName = `${spec.path}.partial`;
  const partialFh = await dir.getFileHandle(partialName, { create: true });
  const access = await openSyncHandleSafe(partialFh, partialName);

  try {
    let downloaded = access.getSize();
    if (downloaded > spec.sizeBytes) {
      access.truncate(0);
      access.flush();
      downloaded = 0;
    }

    onProgress({
      stage: 'downloading',
      file: spec.path,
      loadedBytes: baseCompletedBytes + downloaded,
      totalBytes: totalManifestBytes,
      message:
        downloaded > 0
          ? `Resuming ${modelDisplayName} (${spec.path})…`
          : `Downloading ${modelDisplayName} (${spec.path})`,
    });

    let attempt = 0;
    let lastSampleTime = performance.now();
    let lastSampleBytes = downloaded;
    let smoothedSpeed = 0;

    while (downloaded < spec.sizeBytes) {
      if (signal.aborted) {
        throw new Error('Download aborted');
      }

      try {
        const headers: Record<string, string> = {};
        if (downloaded > 0) {
          headers['Range'] = `bytes=${downloaded}-`;
        }

        const resp = await fetch(spec.url, { headers, signal });
        if (resp.status === 416 && downloaded > 0) {
          access.truncate(0);
          access.flush();
          downloaded = 0;
          lastSampleBytes = 0;
          continue;
        }
        if (!resp.ok && resp.status !== 206) {
          throw new HttpStatusError(resp.status, `HTTP ${resp.status} downloading ${spec.path}`);
        }

        if (resp.status === 200 && downloaded > 0) {
          access.truncate(0);
          access.flush();
          downloaded = 0;
          lastSampleBytes = 0;
        } else if (resp.status === 206) {
          const parsedRange = parseContentRange(resp.headers.get('content-range'));
          if (
            !parsedRange ||
            (parsedRange.total !== null && parsedRange.total !== spec.sizeBytes) ||
            (parsedRange.start !== downloaded && parsedRange.start !== 0)
          ) {
            await resp.body?.cancel().catch(() => {});
            access.truncate(0);
            access.flush();
            downloaded = 0;
            lastSampleBytes = 0;
            throw new Error(
              `Invalid or unexpected Content-Range header (${resp.headers.get('content-range') ?? 'missing'}) for ${spec.path}`
            );
          }
          if (parsedRange.start === 0 && downloaded > 0) {
            access.truncate(0);
            access.flush();
            downloaded = 0;
            lastSampleBytes = 0;
          }
        }

        const reader = resp.body?.getReader();
        if (!reader) {
          const ab = new Uint8Array(await resp.arrayBuffer());
          if (downloaded + ab.byteLength > spec.sizeBytes) {
            access.truncate(0);
            throw new Error(
              `Downloaded payload exceeds expected size for ${spec.path} (${downloaded + ab.byteLength} > ${spec.sizeBytes})`
            );
          }
          const written = access.write(ab, { at: downloaded });
          if (written !== ab.byteLength) {
            throw new Error(
              `OPFS write quota error for ${spec.path} (wrote ${written} of ${ab.byteLength} bytes).`
            );
          }
          downloaded += written;
        } else {
          while (true) {
            if (signal.aborted) {
              await reader.cancel().catch(() => {});
              throw new Error('Download aborted');
            }
            const { done, value } = await reader.read();
            if (done) break;
            if (value && value.byteLength > 0) {
              if (downloaded + value.byteLength > spec.sizeBytes) {
                await reader.cancel().catch(() => {});
                access.truncate(0);
                throw new Error(
                  `Downloaded stream exceeds expected size for ${spec.path} (${downloaded + value.byteLength} > ${spec.sizeBytes})`
                );
              }
              const written = access.write(value, { at: downloaded });
              if (written !== value.byteLength) {
                await reader.cancel().catch(() => {});
                throw new Error(
                  `OPFS write quota error for ${spec.path} (wrote ${written} of ${value.byteLength} bytes).`
                );
              }
              downloaded += written;

              const now = performance.now();
              const dt = (now - lastSampleTime) / 1000;
              if (dt >= 0.25) {
                const instSpeed = (downloaded - lastSampleBytes) / dt;
                smoothedSpeed =
                  smoothedSpeed === 0 ? instSpeed : smoothedSpeed * 0.7 + instSpeed * 0.3;
                lastSampleTime = now;
                lastSampleBytes = downloaded;

                const overallLoaded = baseCompletedBytes + downloaded;
                const remaining = Math.max(0, totalManifestBytes - overallLoaded);
                const etaSeconds = smoothedSpeed > 0 ? remaining / smoothedSpeed : undefined;

                onProgress({
                  stage: 'downloading',
                  file: spec.path,
                  loadedBytes: overallLoaded,
                  totalBytes: totalManifestBytes,
                  speedBytesPerSec: smoothedSpeed,
                  etaSeconds,
                  message: `Downloading ${modelDisplayName} (${spec.path})`,
                });
              }
            }
          }
        }

        access.flush();
        attempt = 0;
      } catch (err) {
        if (signal.aborted) throw err;
        if (err instanceof HttpStatusError) {
          const nonRetryable4xx =
            err.status >= 400 && err.status < 500 && err.status !== 408 && err.status !== 429;
          if (nonRetryable4xx) {
            throw err;
          }
        }
        const msg = err instanceof Error ? err.message : String(err);
        if (msg.includes('QuotaExceededError') || msg.toLowerCase().includes('quota')) {
          throw new Error(
            `Insufficient browser storage quota for ${modelDisplayName} (${formatBytes(totalManifestBytes)} required). Free disk space or clear another cached model in Settings.`
          );
        }
        attempt++;
        if (attempt > MAX_RETRIES) {
          throw new Error(`Failed downloading ${spec.path} after ${MAX_RETRIES} retries: ${msg}`);
        }
        await sleepAbortable(1000 * Math.pow(2, attempt - 1), signal);
      }
    }

    onProgress({
      stage: 'verifying',
      file: spec.path,
      loadedBytes: baseCompletedBytes + spec.sizeBytes,
      totalBytes: totalManifestBytes,
      message: `Verifying SHA-256 for ${modelDisplayName} (${spec.path})…`,
    });

    const actualSize = access.getSize();
    if (actualSize !== spec.sizeBytes) {
      access.truncate(0);
      throw new Error(
        `Size mismatch for ${spec.path}: got ${actualSize}, expected ${spec.sizeBytes} (downloaded=${downloaded})`
      );
    }

    const digest = await hashOpfsFile(access, signal);
    if (digest !== spec.sha256) {
      access.truncate(0);
      throw new Error(
        `SHA-256 mismatch for ${spec.path}: got ${digest}, expected ${spec.sha256}`
      );
    }
    access.flush();
  } finally {
    try {
      access.flush();
    } catch {
      // ignore flush error during teardown
    }
    access.close();
  }

  const partialHandle = await dir.getFileHandle(partialName, { create: false });
  const movable = partialHandle as unknown as { move?: (name: string) => Promise<void> };
  let moved = false;
  if (typeof movable.move === 'function') {
    try {
      await movable.move(spec.path);
      moved = true;
    } catch {
      moved = false;
    }
  }
  if (!moved) {
    const destFh = await dir.getFileHandle(spec.path, { create: true });
    const srcAccess = await partialHandle.createSyncAccessHandle();
    const dstAccess = await destFh.createSyncAccessHandle();
    try {
      const size = srcAccess.getSize();
      const buf = new Uint8Array(Math.min(CHUNK_HASH_BYTES, size));
      let offset = 0;
      while (offset < size) {
        if (signal.aborted) {
          throw new Error('Download aborted');
        }
        const n = srcAccess.read(buf, { at: offset });
        if (n <= 0) break;
        dstAccess.write(buf.subarray(0, n), { at: offset });
        offset += n;
      }
      dstAccess.flush();
    } finally {
      srcAccess.close();
      dstAccess.close();
    }
    await dir.removeEntry(partialName);
  }
  return true;
}

async function runDownloadAndVerify(
  onProgress: (p: LoadProgress) => void,
  signal: AbortSignal,
  modelId: ModelId
): Promise<void> {
  const manifest = getModelManifest(modelId);
  await requestPersistentStorage();
  const dir = await getModelOpfsDir(true, modelId);

  const totalBytes = manifest.totalDownloadBytes;
  let completedBytes = 0;
  const verifiedFiles: VerifiedStateRecord['files'] = {};
  let invalidatedMarker = false;
  let modifiedAnyFile = false;

  const invalidateVerifiedMarker = async () => {
    if (invalidatedMarker) return;
    invalidatedMarker = true;
    try {
      await dir.removeEntry('manifest-verified.json');
    } catch {
      // ignore if not present
    }
  };

  for (const spec of manifest.files) {
    const changed = await downloadSingleFileWithResume(
      dir,
      manifest.displayName,
      spec,
      completedBytes,
      totalBytes,
      onProgress,
      signal,
      invalidateVerifiedMarker
    );
    if (changed) modifiedAnyFile = true;
    completedBytes += spec.sizeBytes;
    verifiedFiles[spec.path] = {
      sizeBytes: spec.sizeBytes,
      sha256: spec.sha256,
    };
  }

  let hasCurrentMarker = false;
  if (!modifiedAnyFile) {
    try {
      const existingMarker = await dir.getFileHandle('manifest-verified.json', { create: false });
      const file = await existingMarker.getFile();
      const parsed = JSON.parse(await file.text()) as VerifiedStateRecord;
      hasCurrentMarker =
        parsed.repo === manifest.repo &&
        parsed.commit === manifest.commit &&
        manifest.files.every(
          (f) =>
            parsed.files?.[f.path]?.sizeBytes === f.sizeBytes &&
            parsed.files?.[f.path]?.sha256 === f.sha256
        );
    } catch {
      hasCurrentMarker = false;
    }
  }

  if (modifiedAnyFile || !hasCurrentMarker) {
    const record: VerifiedStateRecord = {
      repo: manifest.repo,
      commit: manifest.commit,
      verifiedAt: Date.now(),
      files: verifiedFiles,
    };
    const fh = await dir.getFileHandle('manifest-verified.json', { create: true });
    const access = await openSyncHandleSafe(fh, 'manifest-verified.json');
    try {
      const bytes = new TextEncoder().encode(JSON.stringify(record, null, 2));
      access.truncate(0);
      access.write(bytes, { at: 0 });
      access.flush();
    } finally {
      access.close();
    }
  }
}

export async function ensureModelDownloadedAndVerified(
  onProgress: (p: LoadProgress) => void,
  signal: AbortSignal,
  modelId: ModelId = 'boris-2-think'
): Promise<void> {
  const manifest = getModelManifest(modelId);
  if (typeof navigator !== 'undefined' && 'locks' in navigator && navigator.locks) {
    const lockName = `null-ai-opfs-download-${manifest.id}`;
    await navigator.locks.request(lockName, { ifAvailable: true }, async (lock) => {
      if (!lock) {
        throw new Error(
          `MULTI_TAB_LOCK: ${manifest.displayName} download is already running in another browser tab.`
        );
      }
      await runDownloadAndVerify(onProgress, signal, manifest.id);
    });
    return;
  }
  await runDownloadAndVerify(onProgress, signal, manifest.id);
}
