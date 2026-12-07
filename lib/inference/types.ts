import type { ModelId } from '../model/manifest';

export type BackendKind = 'webgpu' | 'wasm-cpu';
export type PrecisionKind = 'float32';

export interface LoadProgress {
  stage: 'checking' | 'downloading' | 'verifying' | 'loading' | 'ready';
  file?: string;
  loadedBytes: number;
  totalBytes: number;
  speedBytesPerSec?: number;
  etaSeconds?: number;
  message?: string;
}

export interface GenerateRequest {
  promptIds: number[];
  maxNewTokens: number;
  doSample?: boolean; // false = greedy argmax regardless of temperature
  temperature: number; // 0 = greedy argmax
  topP: number;
  topK?: number; // 0 = disabled
  seed?: number | null;
  repetitionPenalty?: number;
  stopStrings: string[];
  eosTokenId: number;
  stopTokenIds?: number[];
  suppressTokenIds?: number[];
}

export interface ScoreOptionsRequest {
  promptIds: number[];
  optionTokenIds: number[];
  temperature?: number;
}

export interface TokenEvent {
  tokenId: number;
  textDelta: string;
  generatedCount: number;
  tokensPerSec: number;
}

export type FinishReason = 'stop' | 'length' | 'abort' | 'error';

export interface GenerationResult {
  generatedIds: number[];
  rawText: string;
  cleanText: string;
  finishReason: FinishReason;
  stopReasonDetail?: string;
  promptTokens: number;
  generatedTokens: number;
  ttftMs: number;
  decodeMs?: number;
  totalMs: number;
  tokensPerSec: number;
  backend: BackendKind;
  precision: PrecisionKind;
  modelId?: ModelId;
}

export interface SwarmBatchCandidateSpec {
  id: number;
  promptIds: number[];
  maxNewTokens: number;
  doSample?: boolean;
  temperature: number;
  topP: number;
  topK?: number;
  seed?: number | null;
  repetitionPenalty?: number;
  stopStrings: string[];
}

export interface SwarmBatchRequest {
  candidates: SwarmBatchCandidateSpec[];
  eosTokenId: number;
  stopTokenIds?: number[];
  suppressTokenIds?: number[];
  checkLooped?: boolean;
}

export interface SwarmBatchCandidateResult {
  id: number;
  generatedIds: number[];
  rawText: string;
  cleanText: string;
  finishReason: FinishReason;
  promptTokens: number;
  generatedTokens: number;
  looped: boolean;
}

export interface SwarmBatchProgressEvent {
  activeIds: number[];
  completedIds: number[];
  totalTokens: number;
  tokensPerSec: number;
}

export interface SwarmBatchResult {
  results: SwarmBatchCandidateResult[];
  backend: BackendKind;
  decodeMs: number;
  totalMs: number;
  tokensPerSec: number;
}

export interface AdapterDetails {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
  isFallbackAdapter?: boolean;
  maxStorageBufferBindingSize?: number;
  maxBufferSize?: number;
}

export interface EngineStatus {
  state: 'uninitialized' | 'loading' | 'ready' | 'generating' | 'error';
  modelId?: ModelId | null;
  backend: BackendKind | null;
  precision: PrecisionKind;
  kvCacheEnabled: boolean;
  adapterInfo?: AdapterDetails | null;
  memoryBytesEstimate?: number;
  error?: string;
}

export interface InferenceEngine {
  load(onProgress: (p: LoadProgress) => void, signal?: AbortSignal): Promise<void>;
  generate(req: GenerateRequest, onToken: (t: TokenEvent) => void): Promise<GenerationResult>;
  generateSwarmBatch?(
    req: SwarmBatchRequest,
    onProgress: (ev: SwarmBatchProgressEvent) => void
  ): Promise<SwarmBatchResult>;
  scoreOptions?(req: ScoreOptionsRequest): Promise<number[]>;
  abort(): void;
  unload(): Promise<void>;
  getStatus(): EngineStatus;
}
