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

export interface ModelManifest {
  id: string;
  displayName: string;
  repo: string;
  commit: string;
  license: string;
  author: string;
  contextLength: number;
  defaultMaxNewTokens: number;
  stopStrings: string[];
  eosToken: string;
  dtype: 'float32';
  files: ModelFileSpec[];
  totalDownloadBytes: number;
  inferenceDownloadBytes: number;
  architecture: Boris2ArchitectureConfig;
  promptFormat: {
    imStart: string;
    imEnd: string;
    roleSeparator: string;
    turnSeparator: string;
    supportsSystemRole: boolean;
    priorAssistantTemplate: (answer: string) => string;
  };
}

const HF_REPO = 'opencerebral/Boris-2-Think';
const HF_COMMIT = '4342d623a1c00fa62fbe86ced96cf384c2b4c876';

function hfResolveUrl(filename: string): string {
  return `https://huggingface.co/${HF_REPO}/resolve/${HF_COMMIT}/${filename}`;
}

const FILES: ModelFileSpec[] = [
  {
    id: 'weights',
    path: 'model.safetensors',
    url: hfResolveUrl('model.safetensors'),
    sizeBytes: 578_671_072,
    sha256: 'cef4c0e17e5d5d3aca1db7498992887984cab4e366a757509d1ea8bdeb088a4f',
    requiredForInference: true,
  },
  {
    id: 'tokenizer',
    path: 'tokenizer.json',
    url: hfResolveUrl('tokenizer.json'),
    sizeBytes: 2_323_682,
    sha256: '161294df90a5bc7449ca9e040bfa1928f5f6a8b4021bf6f042efeada5fc3591b',
    requiredForInference: true,
  },
  {
    id: 'config',
    path: 'config.json',
    url: hfResolveUrl('config.json'),
    sizeBytes: 828,
    sha256: '2f5a564dfc962d84e0eba44e2cd39858d5723d1037406df0be7ed09f4b626211',
    requiredForInference: true,
  },
  {
    id: 'tokenizerConfig',
    path: 'tokenizer_config.json',
    url: hfResolveUrl('tokenizer_config.json'),
    sizeBytes: 382,
    sha256: '28d766252487e4967c7516480d5b815e8d36aecf6fede2bc27e8edf4a38529a3',
    requiredForInference: false,
  },
  {
    id: 'generationConfig',
    path: 'generation_config.json',
    url: hfResolveUrl('generation_config.json'),
    sizeBytes: 215,
    sha256: 'de921794d98098a8dfc912c654c73ad57d7f63ec701e847c2be1e8d5f2433eba',
    requiredForInference: false,
  },
];

export const BORIS2_THINK_MANIFEST: ModelManifest = {
  id: 'boris-2-think',
  displayName: 'Boris-2-Think',
  repo: HF_REPO,
  commit: HF_COMMIT,
  license: 'Apache-2.0',
  author: 'OpenCerebral',
  contextLength: 2048,
  defaultMaxNewTokens: 512,
  stopStrings: ['<|im_end|>'],
  eosToken: '<|endoftext|>',
  dtype: 'float32',
  files: FILES,
  totalDownloadBytes: FILES.reduce((sum, f) => sum + f.sizeBytes, 0),
  inferenceDownloadBytes: FILES.filter((f) => f.requiredForInference).reduce((sum, f) => sum + f.sizeBytes, 0),
  architecture: {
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
  },
  promptFormat: {
    imStart: '<|im_start|>',
    imEnd: '<|im_end|>',
    roleSeparator: '\n',
    turnSeparator: '\n',
    supportsSystemRole: true,
    priorAssistantTemplate: (answer: string) => `<think>\n</think>\n\nFinal answer: ${answer}`,
  },
};

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const mb = bytes / (1000 * 1000);
  if (mb >= 1) return `${mb.toFixed(1)} MB`;
  const kb = bytes / 1000;
  return `${kb.toFixed(1)} KB`;
}
