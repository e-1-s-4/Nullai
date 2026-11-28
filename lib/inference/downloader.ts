import { createSHA256 } from 'hash-wasm';
import { BORIS2_THINK_MANIFEST, type ModelFileSpec } from '../model/manifest';
import {
  getModelOpfsDir,
  requestPersistentStorage,
  type VerifiedStateRecord,
} from './opfs-storage';
import type { LoadProgress } from './types';

const CHUNK_HASH_BYTES = 4 * 1024 * 1024;
const MAX_RETRIES = 4;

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

async function downloadSingleFileWithResume(
  dir: FileSystemDirectoryHandle,
  spec: ModelFileSpec,
  baseCompletedBytes: number,
  totalManifestBytes: number,
  onProgress: (p: LoadProgress) => void,
  signal: AbortSignal
): Promise<void> {
  // Check if final verified file already exists with exact hash
  try {
    const existingFh = await dir.getFileHandle(spec.path, { create: false });
    const access = await existingFh.createSyncAccessHandle();
    try {
      if (access.getSize() === spec.sizeBytes) {
        onProgress({
          stage: 'verifying',
          file: spec.path,
          loadedBytes: baseCompletedBytes + spec.sizeBytes,
          totalBytes: totalManifestBytes,
          message: `Verifying cached ${spec.path}…`,
        });
        const digest = await hashOpfsFile(access, signal);
        if (digest === spec.sha256) {
          return;
        }
      }
    } finally {
      access.close();
    }
    // Corrupt existing file -> remove
    await dir.removeEntry(spec.path);
  } catch {
    // Does not exist yet
  }

  const partialName = `${spec.path}.partial`;
  const partialFh = await dir.getFileHandle(partialName, { create: true });
  const access = await partialFh.createSyncAccessHandle();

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
      message: downloaded > 0 ? `Resuming ${spec.path}…` : `Downloading ${spec.path}`,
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
          // Stale or mismatched partial byte offset; reset cleanly from 0 and retry immediately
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
          // Server ignored Range header; restart cleanly from 0
          access.truncate(0);
          access.flush();
          downloaded = 0;
          lastSampleBytes = 0;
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
          access.write(ab, { at: downloaded });
          downloaded += ab.byteLength;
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
              access.write(value, { at: downloaded });
              downloaded += value.byteLength;

              const now = performance.now();
              const dt = (now - lastSampleTime) / 1000;
              if (dt >= 0.25) {
                const instSpeed = (downloaded - lastSampleBytes) / dt;
                smoothedSpeed = smoothedSpeed === 0 ? instSpeed : smoothedSpeed * 0.7 + instSpeed * 0.3;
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
                  message: `Downloading ${spec.path}`,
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
            'Insufficient browser storage quota for Boris-2-Think (581 MB required). Free disk space or clear other site data.'
          );
        }
        attempt++;
        if (attempt > MAX_RETRIES) {
          throw new Error(`Failed downloading ${spec.path} after ${MAX_RETRIES} retries: ${msg}`);
        }
        await sleepAbortable(1000 * Math.pow(2, attempt - 1), signal);
      }
    }

    // Verify exact byte size & SHA-256
    onProgress({
      stage: 'verifying',
      file: spec.path,
      loadedBytes: baseCompletedBytes + spec.sizeBytes,
      totalBytes: totalManifestBytes,
      message: `Verifying SHA-256 for ${spec.path}…`,
    });

    if (access.getSize() !== spec.sizeBytes) {
      access.truncate(0);
      throw new Error(
        `Size mismatch for ${spec.path}: got ${access.getSize()}, expected ${spec.sizeBytes}`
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

  // Promote .partial -> final path by copying into final file handle via SyncAccessHandle
  // (OPFS FileSystemFileHandle.move() may not be supported on all Chromium builds, so copy+remove is safest;
  // check move() first for zero-copy O(1) rename!)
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
}

export async function ensureModelDownloadedAndVerified(
  onProgress: (p: LoadProgress) => void,
  signal: AbortSignal
): Promise<void> {
  await requestPersistentStorage();
  const dir = await getModelOpfsDir(true);

  const totalBytes = BORIS2_THINK_MANIFEST.totalDownloadBytes;
  let completedBytes = 0;
  const verifiedFiles: VerifiedStateRecord['files'] = {};

  // Remove old verification marker until all files pass
  try {
    await dir.removeEntry('manifest-verified.json');
  } catch {
    // ignore
  }

  for (const spec of BORIS2_THINK_MANIFEST.files) {
    await downloadSingleFileWithResume(
      dir,
      spec,
      completedBytes,
      totalBytes,
      onProgress,
      signal
    );
    completedBytes += spec.sizeBytes;
    verifiedFiles[spec.path] = {
      sizeBytes: spec.sizeBytes,
      sha256: spec.sha256,
    };
  }

  // Write atomic verification manifest
  const record: VerifiedStateRecord = {
    repo: BORIS2_THINK_MANIFEST.repo,
    commit: BORIS2_THINK_MANIFEST.commit,
    verifiedAt: Date.now(),
    files: verifiedFiles,
  };
  const fh = await dir.getFileHandle('manifest-verified.json', { create: true });
  const access = await fh.createSyncAccessHandle();
  try {
    const bytes = new TextEncoder().encode(JSON.stringify(record, null, 2));
    access.truncate(0);
    access.write(bytes, { at: 0 });
    access.flush();
  } finally {
    access.close();
  }
}
