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
  TokenEvent,
} from './types';

export interface DiagnosticsFixturePrompt {
  id: string;
  category: string;
  raw_prompt: string;
  serialized_template: string;
  prompt_ids: number[];
  generated_ids: number[];
  generated_text: string;
  clean_text: string;
  step_top20: Array<Array<[number, number]>>;
  teacher_forced_ids: number[];
  teacher_forced_top20: Array<Array<[number, number]>>;
  full_logits: {
    steps: number;
    vocab_size: number;
    byte_offset: number;
    byte_length: number;
  } | null;
}

export interface DiagnosticsBundle {
  model: string;
  commit: string;
  dtype: string;
  suppress_token_ids?: number[];
  tokenizer_cases: Array<{ text: string; ids: number[]; decoded: string }>;
  prompts: DiagnosticsFixturePrompt[];
}

export interface DiagnosticsPromptResult {
  id: string;
  category: string;
  tokenizerExact: boolean;
  teacherForcedMaxAbsDiff: number;
  teacherForcedMeanAbsDiff: number;
  teacherForcedTop1Agreement: number;
  greedyExactMatch: boolean;
  firstDivergingStep: number | null;
  top1Top2MarginAtDivergence: number | null;
  fullLogitsMaxAbsDiff: number | null;
  kvCacheExact: boolean | null;
  tokensPerSec: number;
  generatedPreview: string;
  referencePreview: string;
}

export interface DiagnosticsReport {
  timestamp: string;
  modelId: ModelId;
  commit?: string;
  referenceType?: 'pytorch_fixture' | 'native_self_check';
  backend: BackendKind;
  precision: 'float32';
  adapterInfo: EngineStatus['adapterInfo'];
  userAgent: string;
  tokenizerCasesTotal: number;
  tokenizerCasesPassed: number;
  stopBehaviorPassed: boolean;
  abortBehaviorPassed: boolean;
  contextLimitBehaviorPassed: boolean;
  prompts: DiagnosticsPromptResult[];
  overallPassed: boolean;
}

export type WorkerInboundMessage =
  | {
      id: string;
      type: 'downloadAndLoad';
      modelId?: ModelId;
      preferredBackend?: 'auto' | BackendKind;
    }
  | {
      id: string;
      type: 'loadCached';
      modelId?: ModelId;
      preferredBackend?: 'auto' | BackendKind;
    }
  | { id: string; type: 'generate'; request: GenerateRequest }
  | { id: string; type: 'generateSwarmBatch'; request: SwarmBatchRequest }
  | { id: string; type: 'scoreOptions'; request: ScoreOptionsRequest }
  | { id: string; type: 'abort' }
  | { id: string; type: 'unload' }
  | { id: string; type: 'clearCache'; modelId?: ModelId }
  | { id: string; type: 'getStatus' }
  | {
      id: string;
      type: 'countTokens';
      text: string;
      modelId?: ModelId;
    }
  | {
      id: string;
      type: 'runDiagnostics';
      bundle?: DiagnosticsBundle | null;
      fullLogitsBuffer?: ArrayBuffer | null;
    };

export type WorkerOutboundMessage =
  | { id: string; type: 'progress'; progress: LoadProgress }
  | { id: string; type: 'token'; event: TokenEvent }
  | { id: string; type: 'swarmBatchProgress'; event: SwarmBatchProgressEvent }
  | { id: string; type: 'result'; payload: unknown }
  | {
      id: string;
      type: 'error';
      message: string;
      code?: 'MULTI_TAB_LOCK' | 'DEVICE_LOST' | 'QUOTA' | 'GENERAL';
    }
  | { id: string; type: 'status'; status: EngineStatus }
  | { id: string; type: 'diagProgress'; message: string; completed: number; total: number };

export type WorkerGenerationOutcome = GenerationResult;
