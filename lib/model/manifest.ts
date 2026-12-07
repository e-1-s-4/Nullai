export type ModelId = 'boris-2-think' | 'boris-2' | 'klm-1.6' | 'klm-1.6-chat';

export interface ModelFileSpec {
  id: 'weights' | 'tokenizer' | 'config' | 'tokenizerConfig' | 'generationConfig';
  path: string;
  url: string;
  sizeBytes: number;
  sha256: string;
  requiredForInference: boolean;
}

export interface Boris2ArchitectureConfig {
  modelType: 'boris2';
  vocabSize: number;
  hiddenSize: number;
  intermediateSize: number;
  numHiddenLayers: number;
  numAttentionHeads: number;
  numKeyValueHeads: number;
  headDim: number;
  rmsNormEps: number;
  ropeTheta: number;
  maxPositionEmbeddings: number;
  canonKernel: number;
  ngramInsertAfter: number;
  ngramRank: number;
  ngramRows: number;
  ngramOovRow: number;
  ngramBigramEntries: number;
  ngramTrigramEntries: number;
  eosResetsContext: boolean;
  eosTokenId: number;
  padTokenId: number;
  tieWordEmbeddings: boolean;
}

export interface KlmArchitectureConfig {
  modelType: 'klm';
  vocabSize: number;
  activeVocabSize: number;
  hiddenSize: number;
  intermediateSize: number;
  numHiddenLayers: number;
  attentionEvery: number;
  numAttentionHeads: number;
  numKeyValueHeads: number;
  headDim: number;
  gdnHeads: number;
  gdnHeadDim: number;
  gdnConvKernel: number;
  rmsNormEps: number;
  gdnNormEps: number;
  decayFloor: number;
  ropeTheta: number;
  maxPositionEmbeddings: number;
  yarnFactor?: number;
  yarnOriginalMaxPositionEmbeddings?: number;
  nBigrams: number;
  nTrigrams: number;
  ngramDim: number;
  ngramOovRow: number;
  eosResetsContext: boolean;
  bosTokenId: number;
  eosTokenId: number;
  padTokenId: number;
  tieWordEmbeddings: boolean;
}

export type ModelArchitectureConfig = Boris2ArchitectureConfig | KlmArchitectureConfig;

export type SettingProvenance = 'generation_config' | 'model_card' | 'app_default';

export interface RecommendedSettingsProvenance {
  doSample: SettingProvenance;
  temperature: SettingProvenance;
  topP: SettingProvenance;
  topK: SettingProvenance;
  repetitionPenalty: SettingProvenance;
  maxNewTokens: SettingProvenance;
  promptMode: SettingProvenance;
  reasoningEnabled: SettingProvenance;
  suppressedTokenIds: SettingProvenance;
  stopStrings: SettingProvenance;
}

export interface GenerationConfigProfile {
  doSample: boolean;
  temperature: number;
  topP: number;
  topK: number;
  repetitionPenalty: number;
  maxNewTokens: number;
}

export interface RecommendedGenerationSettings {
  doSample: boolean;
  temperature: number;
  topP: number;
  topK: number;
  repetitionPenalty: number;
  maxNewTokens: number;
  seed: number | null;
  reasoningEnabled: boolean;
  promptMode: 'qa' | 'completion';
  notes: string;
  provenance: RecommendedSettingsProvenance;
  generationConfigDefaults: GenerationConfigProfile;
}

export interface ModelManifest {
  id: ModelId;
  displayName: string;
  shortName: string;
  paramLabel: string;
  description: string;
  limitations: string[];
  isReasoningModel: boolean;
  supportsChatML: boolean;
  supportsThinkingTokens?: boolean;
  repo: string;
  commit: string;
  license: string;
  author: string;
  contextLength: number;
  defaultMaxNewTokens: number;
  recommendedSettings: RecommendedGenerationSettings;
  stopStrings: string[];
  stopTokenIds?: number[];
  suppressedTokenIds?: number[];
  eosToken: string;
  dtype: 'float32';
  files: ModelFileSpec[];
  totalDownloadBytes: number;
  inferenceDownloadBytes: number;
  architecture: ModelArchitectureConfig;
  promptFormat: {
    imStart: string;
    imEnd: string;
    roleSeparator: string;
    turnSeparator: string;
    supportsSystemRole: boolean;
    priorAssistantTemplate: (answer: string) => string;
  };
}

const SHARED_ARCHITECTURE: Boris2ArchitectureConfig = {
  modelType: 'boris2',
  vocabSize: 32768,
  hiddenSize: 512,
  intermediateSize: 1664,
  numHiddenLayers: 31,
  numAttentionHeads: 8,
  numKeyValueHeads: 8,
  headDim: 64,
  rmsNormEps: 1e-5,
  ropeTheta: 10000.0,
  maxPositionEmbeddings: 2048,
  canonKernel: 3,
  ngramInsertAfter: 2,
  ngramRank: 64,
  ngramRows: 234376,
  ngramOovRow: 0,
  ngramBigramEntries: 210938,
  ngramTrigramEntries: 23437,
  eosResetsContext: true,
  eosTokenId: 0,
  padTokenId: 0,
  tieWordEmbeddings: true,
};

const KLM_ARCHITECTURE: KlmArchitectureConfig = {
  modelType: 'klm',
  vocabSize: 4160,
  activeVocabSize: 4100,
  hiddenSize: 512,
  intermediateSize: 1408,
  numHiddenLayers: 24,
  attentionEvery: 4,
  numAttentionHeads: 8,
  numKeyValueHeads: 4,
  headDim: 64,
  gdnHeads: 4,
  gdnHeadDim: 128,
  gdnConvKernel: 4,
  rmsNormEps: 1e-6,
  gdnNormEps: 1e-5,
  decayFloor: -20.0,
  ropeTheta: 10000.0,
  maxPositionEmbeddings: 2048,
  nBigrams: 125000,
  nTrigrams: 38000,
  ngramDim: 32,
  ngramOovRow: 0,
  eosResetsContext: true,
  bosTokenId: 1,
  eosTokenId: 2,
  padTokenId: 0,
  tieWordEmbeddings: true,
};

function hfResolveUrl(repo: string, commit: string, filename: string): string {
  return `https://huggingface.co/${repo}/resolve/${commit}/${filename}`;
}

const BORIS2_THINK_REPO = 'opencerebral/Boris-2-Think';
const BORIS2_THINK_COMMIT = '4342d623a1c00fa62fbe86ced96cf384c2b4c876';

const BORIS2_THINK_FILES: ModelFileSpec[] = [
  {
    id: 'weights',
    path: 'model.safetensors',
    url: hfResolveUrl(BORIS2_THINK_REPO, BORIS2_THINK_COMMIT, 'model.safetensors'),
    sizeBytes: 578_671_072,
    sha256: 'cef4c0e17e5d5d3aca1db7498992887984cab4e366a757509d1ea8bdeb088a4f',
    requiredForInference: true,
  },
  {
    id: 'tokenizer',
    path: 'tokenizer.json',
    url: hfResolveUrl(BORIS2_THINK_REPO, BORIS2_THINK_COMMIT, 'tokenizer.json'),
    sizeBytes: 2_323_682,
    sha256: '161294df90a5bc7449ca9e040bfa1928f5f6a8b4021bf6f042efeada5fc3591b',
    requiredForInference: true,
  },
  {
    id: 'config',
    path: 'config.json',
    url: hfResolveUrl(BORIS2_THINK_REPO, BORIS2_THINK_COMMIT, 'config.json'),
    sizeBytes: 828,
    sha256: '2f5a564dfc962d84e0eba44e2cd39858d5723d1037406df0be7ed09f4b626211',
    requiredForInference: true,
  },
  {
    id: 'tokenizerConfig',
    path: 'tokenizer_config.json',
    url: hfResolveUrl(BORIS2_THINK_REPO, BORIS2_THINK_COMMIT, 'tokenizer_config.json'),
    sizeBytes: 382,
    sha256: '28d766252487e4967c7516480d5b815e8d36aecf6fede2bc27e8edf4a38529a3',
    requiredForInference: false,
  },
  {
    id: 'generationConfig',
    path: 'generation_config.json',
    url: hfResolveUrl(BORIS2_THINK_REPO, BORIS2_THINK_COMMIT, 'generation_config.json'),
    sizeBytes: 215,
    sha256: 'de921794d98098a8dfc912c654c73ad57d7f63ec701e847c2be1e8d5f2433eba',
    requiredForInference: false,
  },
];

export const BORIS2_THINK_MANIFEST: ModelManifest = {
  id: 'boris-2-think',
  displayName: 'Boris-2-Think',
  shortName: 'Boris-2-Think',
  paramLabel: '144M · Thinking',
  description: 'ChatML Q&A and short reasoning model (<think>…</think>).',
  limitations: [
    '144M-parameter local Q&A model with a 2,048-token context window; greedy decoding works best for short reasoning, while harder deduction can miss steps.',
    'Trained for question-answering rather than open-ended multi-turn chat; factual accuracy on live or obscure topics requires optional tools.',
  ],
  isReasoningModel: true,
  supportsChatML: true,
  supportsThinkingTokens: true,
  repo: BORIS2_THINK_REPO,
  commit: BORIS2_THINK_COMMIT,
  license: 'Apache-2.0',
  author: 'OpenCerebral',
  contextLength: 2048,
  defaultMaxNewTokens: 200,
  recommendedSettings: {
    doSample: false,
    temperature: 0,
    topP: 1.0,
    topK: 0,
    repetitionPenalty: 1.0,
    maxNewTokens: 200,
    seed: null,
    reasoningEnabled: true,
    promptMode: 'qa',
    notes:
      'HF Model Card: greedy decoding (do_sample=False, temp=0, max=200) works best for short ChatML <think> reasoning. HF generation_config.json also ships a sampling fallback (temp=0.7, top_p=0.9, rep=1.1, max=512).',
    provenance: {
      doSample: 'model_card',
      temperature: 'model_card',
      topP: 'app_default',
      topK: 'app_default',
      repetitionPenalty: 'app_default',
      maxNewTokens: 'model_card',
      promptMode: 'model_card',
      reasoningEnabled: 'model_card',
      suppressedTokenIds: 'app_default',
      stopStrings: 'model_card',
    },
    generationConfigDefaults: {
      doSample: true,
      temperature: 0.7,
      topP: 0.9,
      topK: 0,
      repetitionPenalty: 1.1,
      maxNewTokens: 512,
    },
  },
  stopStrings: ['<|im_end|>'],
  eosToken: '<|endoftext|>',
  dtype: 'float32',
  files: BORIS2_THINK_FILES,
  totalDownloadBytes: BORIS2_THINK_FILES.reduce((sum, f) => sum + f.sizeBytes, 0),
  inferenceDownloadBytes: BORIS2_THINK_FILES.filter((f) => f.requiredForInference).reduce(
    (sum, f) => sum + f.sizeBytes,
    0
  ),
  architecture: SHARED_ARCHITECTURE,
  promptFormat: {
    imStart: '<|im_start|>',
    imEnd: '<|im_end|>',
    roleSeparator: '\n',
    turnSeparator: '\n',
    supportsSystemRole: true,
    priorAssistantTemplate: (answer: string) => `<think>\n</think>\n\nFinal answer: ${answer}`,
  },
};

const BORIS2_REPO = 'opencerebral/Boris-2';
const BORIS2_COMMIT = '118661fe24f6234eaaad7b71324cfb146de46764';

const BORIS2_FILES: ModelFileSpec[] = [
  {
    id: 'weights',
    path: 'model.safetensors',
    url: hfResolveUrl(BORIS2_REPO, BORIS2_COMMIT, 'model.safetensors'),
    sizeBytes: 578_671_072,
    sha256: '69204cf88e2fb1eb004b72f9c6d2dbbc9371d0cf674b0f0890361f8e47d4e4d6',
    requiredForInference: true,
  },
  {
    id: 'tokenizer',
    path: 'tokenizer.json',
    url: hfResolveUrl(BORIS2_REPO, BORIS2_COMMIT, 'tokenizer.json'),
    sizeBytes: 2_323_682,
    sha256: '161294df90a5bc7449ca9e040bfa1928f5f6a8b4021bf6f042efeada5fc3591b',
    requiredForInference: true,
  },
  {
    id: 'config',
    path: 'config.json',
    url: hfResolveUrl(BORIS2_REPO, BORIS2_COMMIT, 'config.json'),
    sizeBytes: 828,
    sha256: '2f5a564dfc962d84e0eba44e2cd39858d5723d1037406df0be7ed09f4b626211',
    requiredForInference: true,
  },
  {
    id: 'tokenizerConfig',
    path: 'tokenizer_config.json',
    url: hfResolveUrl(BORIS2_REPO, BORIS2_COMMIT, 'tokenizer_config.json'),
    sizeBytes: 194,
    sha256: 'b02ba3e9c9b655866177c6d4afc15ade0c5d72e02dff585d05988bae8e45995d',
    requiredForInference: false,
  },
  {
    id: 'generationConfig',
    path: 'generation_config.json',
    url: hfResolveUrl(BORIS2_REPO, BORIS2_COMMIT, 'generation_config.json'),
    sizeBytes: 188,
    sha256: '0145b8e6bc5cb4af40c0fbafffcb232b1e4929775bc2aa43e660e15fd6c99701',
    requiredForInference: false,
  },
];

export const BORIS2_MANIFEST: ModelManifest = {
  id: 'boris-2',
  displayName: 'Boris-2',
  shortName: 'Boris-2',
  paramLabel: '144M · Base',
  description: 'Foundation pretrained base model for raw text continuation and comparison.',
  limitations: [
    'Base continuation model without instruction or chat alignment; native mode is raw text completion.',
    'May repeat itself under greedy decoding (max_new_tokens=40 default from Model Card; switch to HF generation_config sampling temp=0.8, top_p=0.95, max=128 for longer creative continuations).',
  ],
  isReasoningModel: false,
  supportsChatML: false,
  supportsThinkingTokens: false,
  repo: BORIS2_REPO,
  commit: BORIS2_COMMIT,
  license: 'Apache-2.0',
  author: 'OpenCerebral',
  contextLength: 2048,
  defaultMaxNewTokens: 40,
  recommendedSettings: {
    doSample: false,
    temperature: 0,
    topP: 1.0,
    topK: 0,
    repetitionPenalty: 1.0,
    maxNewTokens: 40,
    seed: null,
    reasoningEnabled: false,
    promptMode: 'completion',
    notes:
      'HF Model Card usage: raw continuation with do_sample=False, temp=0, max=40 (note: greedy may repeat on longer runs). HF generation_config.json specifies sampling at temp=0.8, top_p=0.95, max=128.',
    provenance: {
      doSample: 'model_card',
      temperature: 'model_card',
      topP: 'app_default',
      topK: 'app_default',
      repetitionPenalty: 'app_default',
      maxNewTokens: 'model_card',
      promptMode: 'model_card',
      reasoningEnabled: 'model_card',
      suppressedTokenIds: 'app_default',
      stopStrings: 'generation_config',
    },
    generationConfigDefaults: {
      doSample: true,
      temperature: 0.8,
      topP: 0.95,
      topK: 0,
      repetitionPenalty: 1.0,
      maxNewTokens: 128,
    },
  },
  stopStrings: ['<|endoftext|>', '<|im_end|>'],
  eosToken: '<|endoftext|>',
  dtype: 'float32',
  files: BORIS2_FILES,
  totalDownloadBytes: BORIS2_FILES.reduce((sum, f) => sum + f.sizeBytes, 0),
  inferenceDownloadBytes: BORIS2_FILES.filter((f) => f.requiredForInference).reduce(
    (sum, f) => sum + f.sizeBytes,
    0
  ),
  architecture: SHARED_ARCHITECTURE,
  promptFormat: {
    imStart: '',
    imEnd: '',
    roleSeparator: '\n',
    turnSeparator: '\n\n',
    supportsSystemRole: false,
    priorAssistantTemplate: (answer: string) => answer,
  },
};

const KLM_1_6_REPO = 'MinimaLabs/KLM-1.6';
const KLM_1_6_COMMIT = '8fabc98abe194f7450cf19ed743caa7e85a4e5b0';

const KLM_1_6_FILES: ModelFileSpec[] = [
  {
    id: 'weights',
    path: 'model.safetensors',
    url: hfResolveUrl(KLM_1_6_REPO, KLM_1_6_COMMIT, 'model.safetensors'),
    sizeBytes: 396_104_400,
    sha256: 'a30da057d1eae14194260474215630686f50e63b714b68833854bd6a46edf4be',
    requiredForInference: true,
  },
  {
    id: 'tokenizer',
    path: 'tokenizer.json',
    url: hfResolveUrl(KLM_1_6_REPO, KLM_1_6_COMMIT, 'tokenizer.json'),
    sizeBytes: 264_391,
    sha256: 'ae751ad0bb6c5ace7056bddc8ed00246cf7477583f0ac6b8217fb5f61deac91a',
    requiredForInference: true,
  },
  {
    id: 'config',
    path: 'config.json',
    url: hfResolveUrl(KLM_1_6_REPO, KLM_1_6_COMMIT, 'config.json'),
    sizeBytes: 773,
    sha256: 'b656237949276aa56ff7ad6a8902e4037175e52740704d4b02ee839204aa229e',
    requiredForInference: true,
  },
  {
    id: 'tokenizerConfig',
    path: 'tokenizer_config.json',
    url: hfResolveUrl(KLM_1_6_REPO, KLM_1_6_COMMIT, 'tokenizer_config.json'),
    sizeBytes: 418,
    sha256: 'e95f28f8dd89a2a1fc6efe32546d69666459ab4059b67cc9acbd98a0285574c3',
    requiredForInference: false,
  },
  {
    id: 'generationConfig',
    path: 'generation_config.json',
    url: hfResolveUrl(KLM_1_6_REPO, KLM_1_6_COMMIT, 'generation_config.json'),
    sizeBytes: 798,
    sha256: '71a90d83fef081008ff991785f58c4ced3d0eadefdc88986495f94d5885bf2e2',
    requiredForInference: false,
  },
];

const KLM_SUPPRESSED_TOKEN_IDS: number[] = [
  0, // <pad>
  1, // <bos>
  ...Array.from({ length: 60 }, (_, i) => 4100 + i), // unused embedding padding [4100..4159]
];

export const KLM_1_6_MANIFEST: ModelManifest = {
  id: 'klm-1.6',
  displayName: 'KLM 1.6',
  shortName: 'KLM 1.6',
  paramLabel: '99M · Hybrid',
  description:
    'Hybrid Gated DeltaNet-2 + GQA base continuation model with AttnRes and bigram/trigram memory.',
  limitations: [
    'Base text-continuation model (not instruction- or chat-tuned); ChatML/<think> tokens exist in the tokenizer only for future fine-tunes.',
    '99M parameters and 2,048-token context window; Q&A framing and tool calling are experimental app-side wrappers.',
  ],
  isReasoningModel: false,
  supportsChatML: false,
  supportsThinkingTokens: false,
  repo: KLM_1_6_REPO,
  commit: KLM_1_6_COMMIT,
  license: 'Apache-2.0',
  author: 'MinimaLabs',
  contextLength: 2048,
  defaultMaxNewTokens: 200,
  recommendedSettings: {
    doSample: true,
    temperature: 0.7,
    topP: 0.9,
    topK: 0,
    repetitionPenalty: 1.0,
    maxNewTokens: 200,
    seed: null,
    reasoningEnabled: false,
    promptMode: 'completion',
    notes:
      'HF Model Card & generation_config.json: hybrid GDN-2 + GQA base continuation (do_sample=True, temp=0.7, top_p=0.9, max=200, padded tokens 4100..4159 suppressed). App also suppresses <pad>/<bos> [0, 1].',
    provenance: {
      doSample: 'generation_config',
      temperature: 'generation_config',
      topP: 'generation_config',
      topK: 'app_default',
      repetitionPenalty: 'app_default',
      maxNewTokens: 'generation_config',
      promptMode: 'model_card',
      reasoningEnabled: 'model_card',
      suppressedTokenIds: 'app_default',
      stopStrings: 'generation_config',
    },
    generationConfigDefaults: {
      doSample: true,
      temperature: 0.7,
      topP: 0.9,
      topK: 0,
      repetitionPenalty: 1.0,
      maxNewTokens: 200,
    },
  },
  stopStrings: ['<eos>', '<|im_end|>'],
  suppressedTokenIds: KLM_SUPPRESSED_TOKEN_IDS,
  eosToken: '<eos>',
  dtype: 'float32',
  files: KLM_1_6_FILES,
  totalDownloadBytes: KLM_1_6_FILES.reduce((sum, f) => sum + f.sizeBytes, 0),
  inferenceDownloadBytes: KLM_1_6_FILES.filter((f) => f.requiredForInference).reduce(
    (sum, f) => sum + f.sizeBytes,
    0
  ),
  architecture: KLM_ARCHITECTURE,
  promptFormat: {
    imStart: '',
    imEnd: '',
    roleSeparator: '\n',
    turnSeparator: '\n\n',
    supportsSystemRole: false,
    priorAssistantTemplate: (answer: string) => answer,
  },
};

const KLM_1_6_CHAT_REPO = 'MinimaLabs/KLM-1.6-Chat';
const KLM_1_6_CHAT_COMMIT = '8fb7672abf4334913d92627c1bd2b568e0c7e5c1';

const KLM_1_6_CHAT_ARCHITECTURE: KlmArchitectureConfig = {
  ...KLM_ARCHITECTURE,
  maxPositionEmbeddings: 32768,
  yarnFactor: 16.0,
  yarnOriginalMaxPositionEmbeddings: 2048,
};

const KLM_1_6_CHAT_FILES: ModelFileSpec[] = [
  {
    id: 'weights',
    path: 'model.safetensors',
    url: hfResolveUrl(KLM_1_6_CHAT_REPO, KLM_1_6_CHAT_COMMIT, 'model.safetensors'),
    sizeBytes: 396_104_400,
    sha256: '1f71a9a82b27e72b84f557492e4dc16f6f234b8aca93e521590fbc258013f27e',
    requiredForInference: true,
  },
  {
    id: 'tokenizer',
    path: 'tokenizer.json',
    url: hfResolveUrl(KLM_1_6_CHAT_REPO, KLM_1_6_CHAT_COMMIT, 'tokenizer.json'),
    sizeBytes: 264_391,
    sha256: 'ae751ad0bb6c5ace7056bddc8ed00246cf7477583f0ac6b8217fb5f61deac91a',
    requiredForInference: true,
  },
  {
    id: 'config',
    path: 'config.json',
    url: hfResolveUrl(KLM_1_6_CHAT_REPO, KLM_1_6_CHAT_COMMIT, 'config.json'),
    sizeBytes: 846,
    sha256: 'c2e60adcad8441dce7237117d7bec342df187f203a234124ae0497ac0f8aed43',
    requiredForInference: true,
  },
  {
    id: 'tokenizerConfig',
    path: 'tokenizer_config.json',
    url: hfResolveUrl(KLM_1_6_CHAT_REPO, KLM_1_6_CHAT_COMMIT, 'tokenizer_config.json'),
    sizeBytes: 2_164,
    sha256: 'a1dc4fd1cb72fdfa659f9d59b46280c3d13c4426f0b7304745e5b2719f0a7e07',
    requiredForInference: false,
  },
  {
    id: 'generationConfig',
    path: 'generation_config.json',
    url: hfResolveUrl(KLM_1_6_CHAT_REPO, KLM_1_6_CHAT_COMMIT, 'generation_config.json'),
    sizeBytes: 819,
    sha256: 'f3576cdcf8a897ba7affc477686e87e03cf7b01732631239ec0181b61de733bc',
    requiredForInference: false,
  },
];

export const KLM_1_6_CHAT_MANIFEST: ModelManifest = {
  id: 'klm-1.6-chat',
  displayName: 'KLM 1.6 Chat',
  shortName: 'KLM 1.6 Chat',
  paramLabel: '99M · Chat · 32K',
  description:
    'Hybrid Gated DeltaNet-2 + GQA ChatML reasoning & tool-calling model (32K YaRN context, <think>…</think>).',
  limitations: [
    '99M-parameter instruction-tuned hybrid GDN-2 + GQA model with 32,768-token YaRN context; supports /think and /no_think modes and XML <tool_call> loops.',
    'Small parameter count means complex multi-step deduction or obscure facts benefit from enabling tools or Agent Swarm consensus.',
  ],
  isReasoningModel: true,
  supportsChatML: true,
  supportsThinkingTokens: true,
  repo: KLM_1_6_CHAT_REPO,
  commit: KLM_1_6_CHAT_COMMIT,
  license: 'Apache-2.0',
  author: 'MinimaLabs',
  contextLength: 32768,
  defaultMaxNewTokens: 4096,
  recommendedSettings: {
    doSample: true,
    temperature: 0.7,
    topP: 0.9,
    topK: 0,
    repetitionPenalty: 1.0,
    maxNewTokens: 4096,
    seed: null,
    reasoningEnabled: true,
    promptMode: 'qa',
    notes:
      'HF generation_config.json & Model Card: ChatML reasoning (/think or /no_think) with do_sample=True, temp=0.7, top_p=0.9, max_new_tokens=4096, eos=[<|im_end|>, <eos>], and YaRN 32K context.',
    provenance: {
      doSample: 'generation_config',
      temperature: 'generation_config',
      topP: 'generation_config',
      topK: 'app_default',
      repetitionPenalty: 'app_default',
      maxNewTokens: 'generation_config',
      promptMode: 'model_card',
      reasoningEnabled: 'model_card',
      suppressedTokenIds: 'generation_config',
      stopStrings: 'generation_config',
    },
    generationConfigDefaults: {
      doSample: true,
      temperature: 0.7,
      topP: 0.9,
      topK: 0,
      repetitionPenalty: 1.0,
      maxNewTokens: 4096,
    },
  },
  stopStrings: ['<|im_end|>', '<eos>'],
  stopTokenIds: [4097, 2],
  suppressedTokenIds: KLM_SUPPRESSED_TOKEN_IDS,
  eosToken: '<eos>',
  dtype: 'float32',
  files: KLM_1_6_CHAT_FILES,
  totalDownloadBytes: KLM_1_6_CHAT_FILES.reduce((sum, f) => sum + f.sizeBytes, 0),
  inferenceDownloadBytes: KLM_1_6_CHAT_FILES.filter((f) => f.requiredForInference).reduce(
    (sum, f) => sum + f.sizeBytes,
    0
  ),
  architecture: KLM_1_6_CHAT_ARCHITECTURE,
  promptFormat: {
    imStart: '<|im_start|>',
    imEnd: '<|im_end|>',
    roleSeparator: '\n',
    turnSeparator: '\n',
    supportsSystemRole: true,
    priorAssistantTemplate: (answer: string) => answer,
  },
};

export const MODEL_MANIFESTS: Record<ModelId, ModelManifest> = {
  'boris-2-think': BORIS2_THINK_MANIFEST,
  'boris-2': BORIS2_MANIFEST,
  'klm-1.6': KLM_1_6_MANIFEST,
  'klm-1.6-chat': KLM_1_6_CHAT_MANIFEST,
};

export const MODEL_LIST: ModelManifest[] = [
  BORIS2_THINK_MANIFEST,
  BORIS2_MANIFEST,
  KLM_1_6_MANIFEST,
  KLM_1_6_CHAT_MANIFEST,
];

export function getModelManifest(id?: string | null): ModelManifest {
  if (id === 'boris-2') return BORIS2_MANIFEST;
  if (id === 'klm-1.6') return KLM_1_6_MANIFEST;
  if (id === 'klm-1.6-chat') return KLM_1_6_CHAT_MANIFEST;
  return BORIS2_THINK_MANIFEST;
}

export function getRecommendedSettings(id?: string | null): RecommendedGenerationSettings {
  return getModelManifest(id).recommendedSettings;
}

export function getModelLoadTotalSteps(manifest: ModelManifest): number {
  return manifest.architecture.numHiddenLayers + 3;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const mb = bytes / (1000 * 1000);
  if (mb >= 1) return `${mb.toFixed(1)} MB`;
  const kb = bytes / 1000;
  return `${kb.toFixed(1)} KB`;
}
