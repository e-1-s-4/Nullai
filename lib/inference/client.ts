import type { ModelId } from '../model/manifest';
import type {
  BackendKind,
  EngineStatus,
  GenerateRequest,
  GenerationResult,
  LoadProgress,
  ScoreOptionsRequest,
  SwarmBatchProgressEvent,
  SwarmBatchRequest,
  SwarmBatchResult,
  TokenEvent,
} from './types';
import type {
  DiagnosticsBundle,
  DiagnosticsReport,
  WorkerInboundMessage,
  WorkerOutboundMessage,
} from './worker-protocol';

interface PendingCall {
  resolve: (val: unknown) => void;
  reject: (err: Error & { code?: string }) => void;
  onProgress?: (p: LoadProgress) => void;
  onToken?: (t: TokenEvent) => void;
  onSwarmProgress?: (ev: SwarmBatchProgressEvent) => void;
  onDiagProgress?: (msg: string, completed: number, total: number) => void;
}

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

class InferenceWorkerClient {
  private worker: Worker | null = null;
  private pending = new Map<string, PendingCall>();
  private reqSeq = 0;
  private deviceLostHandlers = new Set<(reason: string) => void>();

  private ensureWorker(): Worker {
    if (typeof window === 'undefined') {
      throw new Error('Inference worker can only run in browser.');
    }
    if (!this.worker) {
      this.worker = new Worker(new URL('../../workers/inference.worker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker.onmessage = (e: MessageEvent<WorkerOutboundMessage>) => {
        const msg = e.data;
        if (msg.id === 'device-lost' && msg.type === 'error') {
          for (const h of this.deviceLostHandlers) h(msg.message);
          return;
        }
        const call = this.pending.get(msg.id);
        if (!call) return;
        if (msg.type === 'progress') {
          call.onProgress?.(msg.progress);
        } else if (msg.type === 'token') {
          call.onToken?.(msg.event);
        } else if (msg.type === 'swarmBatchProgress') {
          call.onSwarmProgress?.(msg.event);
        } else if (msg.type === 'diagProgress') {
          call.onDiagProgress?.(msg.message, msg.completed, msg.total);
        } else if (msg.type === 'result') {
          this.pending.delete(msg.id);
          call.resolve(msg.payload);
        } else if (msg.type === 'status') {
          this.pending.delete(msg.id);
          call.resolve(msg.status);
        } else if (msg.type === 'error') {
          this.pending.delete(msg.id);
          const err = new Error(msg.message) as Error & { code?: string };
          err.code = msg.code;
          call.reject(err);
        }
      };
      this.worker.onerror = (ev) => {
        const err = new Error(ev.message || 'Worker crashed');
        for (const [id, call] of this.pending.entries()) {
          this.pending.delete(id);
          call.reject(err);
        }
      };
      const terminateOnUnload = (ev?: PageTransitionEvent | BeforeUnloadEvent) => {
        if (ev && 'persisted' in ev && ev.persisted) {
          return;
        }
        window.removeEventListener('pagehide', terminateOnUnload);
        window.removeEventListener('beforeunload', terminateOnUnload);
        const err = new Error('Inference worker terminated.');
        for (const [id, call] of this.pending.entries()) {
          this.pending.delete(id);
          call.reject(err);
        }
        if (this.worker) {
          this.worker.terminate();
          this.worker = null;
        }
      };
      window.addEventListener('pagehide', terminateOnUnload);
      window.addEventListener('beforeunload', terminateOnUnload, { once: true });
    }
    return this.worker;
  }

  private call<T>(
    msg: DistributiveOmit<WorkerInboundMessage, 'id'>,
    callbacks?: {
      onProgress?: (p: LoadProgress) => void;
      onToken?: (t: TokenEvent) => void;
      onSwarmProgress?: (ev: SwarmBatchProgressEvent) => void;
      onDiagProgress?: (msg: string, completed: number, total: number) => void;
    },
    transfer?: Transferable[]
  ): Promise<T> {
    const w = this.ensureWorker();
    const id = `req_${++this.reqSeq}`;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (val: unknown) => void,
        reject,
        ...callbacks,
      });
      if (transfer && transfer.length > 0) {
        w.postMessage({ ...msg, id } as WorkerInboundMessage, transfer);
      } else {
        w.postMessage({ ...msg, id } as WorkerInboundMessage);
      }
    });
  }

  public onDeviceLost(fn: (reason: string) => void): () => void {
    this.deviceLostHandlers.add(fn);
    return () => this.deviceLostHandlers.delete(fn);
  }

  public downloadAndLoad(
    preferredBackend: 'auto' | BackendKind,
    onProgress: (p: LoadProgress) => void,
    modelId: ModelId = 'boris-2-think'
  ): Promise<EngineStatus> {
    return this.call<EngineStatus>(
      { type: 'downloadAndLoad', modelId, preferredBackend },
      { onProgress }
    );
  }

  public loadCached(
    preferredBackend: 'auto' | BackendKind,
    onProgress: (p: LoadProgress) => void,
    modelId: ModelId = 'boris-2-think'
  ): Promise<EngineStatus> {
    return this.call<EngineStatus>(
      { type: 'loadCached', modelId, preferredBackend },
      { onProgress }
    );
  }

  public generate(
    request: GenerateRequest,
    onToken: (t: TokenEvent) => void
  ): Promise<GenerationResult> {
    return this.call<GenerationResult>({ type: 'generate', request }, { onToken });
  }

  public generateSwarmBatch(
    request: SwarmBatchRequest,
    onSwarmProgress: (ev: SwarmBatchProgressEvent) => void
  ): Promise<SwarmBatchResult> {
    return this.call<SwarmBatchResult>(
      { type: 'generateSwarmBatch', request },
      { onSwarmProgress }
    );
  }

  public scoreOptions(request: ScoreOptionsRequest): Promise<number[]> {
    return this.call<number[]>({ type: 'scoreOptions', request });
  }

  public abort(): Promise<boolean> {
    if (!this.worker) return Promise.resolve(true);
    return this.call<boolean>({ type: 'abort' });
  }

  public encodeText(text: string, modelId?: ModelId): Promise<number[]> {
    return this.call<number[]>({ type: 'countTokens', text, modelId });
  }

  public clearCache(modelId?: ModelId): Promise<boolean> {
    return this.call<boolean>({ type: 'clearCache', modelId });
  }

  public unload(): Promise<boolean> {
    if (!this.worker) return Promise.resolve(true);
    return this.call<boolean>({ type: 'unload' });
  }

  public getStatus(): Promise<EngineStatus> {
    if (!this.worker) {
      return Promise.resolve({
        state: 'uninitialized',
        modelId: null,
        backend: null,
        precision: 'float32',
        kvCacheEnabled: true,
        adapterInfo: null,
      });
    }
    return this.call<EngineStatus>({ type: 'getStatus' });
  }

  public runDiagnostics(
    bundle: DiagnosticsBundle | null,
    fullLogitsBuffer: ArrayBuffer | null,
    onDiagProgress: (msg: string, completed: number, total: number) => void
  ): Promise<DiagnosticsReport> {
    const transfer = fullLogitsBuffer ? [fullLogitsBuffer] : undefined;
    return this.call<DiagnosticsReport>(
      { type: 'runDiagnostics', bundle, fullLogitsBuffer },
      { onDiagProgress },
      transfer
    );
  }
}

export const inferenceClient = new InferenceWorkerClient();
