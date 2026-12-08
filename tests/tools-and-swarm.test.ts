import test from 'node:test';
import assert from 'node:assert/strict';
import { calculate } from '../lib/tools/calculator';
import {
  buildToolsSystemPrompt,
  detectPendingToolCallHint,
  ensureClosedToolCallMarkup,
  formatSearchResultsText,
  getEnabledToolDefs,
  parseToolCalls,
  runCurrentTimeTool,
  withoutExtraThinking,
} from '../lib/tools/tool-parser';
import { EMPTY_THINK_PREFIX, executeToolCall } from '../lib/tools/execute-tool';
import { isDisallowedHost, isReadableContentType } from '../lib/tools/ssrf-guard';
import {
  BORIS2_MANIFEST,
  BORIS2_THINK_MANIFEST,
  getModelManifest,
  getRecommendedSettings,
  KLM_1_6_CHAT_MANIFEST,
  KLM_1_6_MANIFEST,
  MODEL_LIST,
} from '../lib/model/manifest';
import { buildPrompt, neutralizeTemplateMarkers } from '../lib/chat/prompt';
import { keptPartial, parseThinkOutput } from '../lib/chat/stream-parser';
import {
  deduplicateSwarmCandidates,
  extractVisibleAnswer,
  isLoopedOutput,
  shouldOmitToolsForPureReasoning,
  type SwarmCandidateInstance,
} from '../lib/inference/agent-swarm';
import {
  exportConversationsJson,
  parseAndValidateJsonImport,
} from '../lib/chat/export-import';
import { appendNodeToTree, createConversationRecord, type ChatNode } from '../lib/chat/tree';

test('Calculator evaluates arithmetic, constants, trig degrees, combinatorics, and errors safely', () => {
  assert.equal(calculate('2 + 3 * 4'), '14');
  assert.equal(calculate('(10 - 3)^2'), '49');
  assert.equal(calculate('250 * 48%'), '120');
  assert.equal(calculate('17 % 5'), '2');
  assert.equal(calculate('sin(30)'), '0.5');
  assert.equal(calculate('cos(60)'), '0.5');
  assert.equal(calculate('sind(30)'), '0.5');
  assert.equal(calculate('factorial(6)'), '720');
  assert.equal(calculate('comb(10, 3)'), '120');
  assert.equal(calculate('gcd(48, 18)'), '6');
  assert.equal(calculate('lcm(12, 18)'), '36');
  assert.equal(calculate('round(pi, 4)'), '3.1416');
  assert.equal(calculate('factorial(20)'), '2432902008176640000');
  assert.equal(calculate('comb(40, 20)'), '137846528820');
  assert.equal(calculate('perm(10, 4)'), '5040');
  assert.equal(calculate('1 / 3 + 1 / 6'), '0.5');
  assert.equal(calculate('1000000000000000000 + 7'), '1000000000000000007');
  assert.ok(calculate('1 / 0').startsWith('Error:'));
  assert.ok(calculate('').startsWith('Error:'));
  assert.ok(calculate('1+'.repeat(200)).startsWith('Error: expression longer than'));
  assert.ok(calculate('unknownFunc(5)').startsWith('Error:'));
});

test('Tool parser extracts strict and truncated <tool_call> tags while ignoring <think>', () => {
  const insideThink = '<think><tool_call>{"name":"calculator","arguments":{"expression":"1+1"}}</tool_call></think>Final answer: 2';
  assert.deepEqual(parseToolCalls(insideThink), []);

  const validCall = '<think>need math</think>\n<tool_call>{"name":"calculator","arguments":{"expression":"6*7"}}</tool_call>';
  assert.deepEqual(parseToolCalls(validCall), [
    { name: 'calculator', arguments: { expression: '6*7' } },
  ]);

  // Truncated closing tag from stopStrings
  const truncated = '<think>checking</think><tool_call>{"name":"web_search","arguments":{"query":"OpenCerebral Boris-2"}}';
  assert.deepEqual(parseToolCalls(truncated), [
    { name: 'web_search', arguments: { query: 'OpenCerebral Boris-2' } },
  ]);

  assert.equal(withoutExtraThinking('<think>internal</think>\nhello'), 'hello');
  assert.equal(
    withoutExtraThinking('<think>first</think> mid </think>\nfinal answer'),
    'final answer'
  );
  assert.deepEqual(
    parseToolCalls(
      '<think>a <tool_call>{"name":"calculator","arguments":{"expression":"1+1"}}</tool_call> b</think>\n<tool_call>{"name":"calculator","arguments":{"expression":"3*5"}}</tool_call>'
    ),
    [{ name: 'calculator', arguments: { expression: '3*5' } }]
  );
  assert.deepEqual(
    parseToolCalls(
      '<think>a</think> text </think>\n<tool_call>{"name":"current_time","arguments":{}}</tool_call>'
    ),
    [{ name: 'current_time', arguments: {} }]
  );

  const timeJson = JSON.parse(runCurrentTimeTool('UTC')) as {
    timezone: string;
    datetime: string;
    weekday: string;
  };
  assert.equal(timeJson.timezone, 'UTC');
  assert.ok(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$/.test(timeJson.datetime));
  assert.ok(runCurrentTimeTool('Invalid/Zone_XYZ').startsWith('Error:'));

  const defs = getEnabledToolDefs({
    search: true,
    calculator: true,
    webPage: false,
    clock: true,
    weather: false,
  });
  assert.deepEqual(
    defs.map((d) => d.name),
    ['web_search', 'calculator', 'current_time']
  );
  const sysPrompt = buildToolsSystemPrompt(defs);
  assert.ok(sysPrompt.includes('"web_search"'));
  assert.ok(sysPrompt.includes('<tool_call>'));
  assert.equal(
    formatSearchResultsText([{ title: 'T', url: 'https://example.com', snippet: 'S' }]),
    '[1] T\nhttps://example.com\nS'
  );

  // Optional/null arguments and trailing commas
  assert.deepEqual(parseToolCalls('<tool_call>{"name":"current_time"}</tool_call>'), [
    { name: 'current_time', arguments: {} },
  ]);
  assert.deepEqual(
    parseToolCalls('<tool_call>{"name":"current_time","arguments":null}</tool_call>'),
    [{ name: 'current_time', arguments: {} }]
  );
  assert.deepEqual(
    parseToolCalls('<tool_call>{"name":"calculator","arguments":{"expression":"2+2",},}</tool_call>'),
    [{ name: 'calculator', arguments: { expression: '2+2' } }]
  );

  // Mixed complete + trailing truncated <tool_call>
  assert.deepEqual(
    parseToolCalls(
      '<tool_call>{"name":"current_time","arguments":{}}</tool_call><tool_call>{"name":"get_weather","arguments":{"location":"Berlin"}}'
    ),
    [
      { name: 'current_time', arguments: {} },
      { name: 'get_weather', arguments: { location: 'Berlin' } },
    ]
  );

  // ensureClosedToolCallMarkup closes truncated trailing tag without double-closing complete ones
  assert.equal(
    ensureClosedToolCallMarkup('Checking.<tool_call>{"name":"current_time"}'),
    'Checking.<tool_call>{"name":"current_time"}</tool_call>'
  );
  assert.equal(
    ensureClosedToolCallMarkup('Checking.<tool_call>{"name":"current_time"}</tool_call>'),
    'Checking.<tool_call>{"name":"current_time"}</tool_call>'
  );

  // detectPendingToolCallHint across all 5 tools
  assert.deepEqual(
    detectPendingToolCallHint('<tool_call>{"name":"calculator","arguments":{"expression":"9*9"}}'),
    { kind: 'calculator', tool: 'calculator' }
  );
  assert.deepEqual(
    detectPendingToolCallHint('<tool_call>{"name":"web_search","arguments":{"query":"earth"}}'),
    { kind: 'search', tool: 'search' }
  );
  assert.deepEqual(
    detectPendingToolCallHint('<tool_call>{"name":"read_web_page","arguments":{"url":"https://a.com"}}'),
    { kind: 'read_web_page', tool: 'read_web_page' }
  );
  assert.deepEqual(
    detectPendingToolCallHint('<tool_call>{"name":"current_time","arguments":{"timezone":"America/New_York"}}'),
    { kind: 'current_time', tool: 'current_time' }
  );
  assert.deepEqual(
    detectPendingToolCallHint('<tool_call>{"name":"get_weather","arguments":{"location":"Seoul"}}'),
    { kind: 'get_weather', tool: 'get_weather' }
  );

  // Ensure current_time never emits hour 24 at midnight
  assert.ok(!/T24:/.test(timeJson.datetime));
});

test('Model manifests configure Boris-2-Think, Boris-2, KLM 1.6, and KLM 1.6 Chat accurately', () => {
  assert.equal(MODEL_LIST.length, 4);
  assert.equal(getModelManifest('boris-2-think').id, 'boris-2-think');
  assert.equal(getModelManifest('boris-2').id, 'boris-2');
  assert.equal(getModelManifest('klm-1.6').id, 'klm-1.6');
  assert.equal(getModelManifest('klm-1.6-chat').id, 'klm-1.6-chat');
  assert.equal(BORIS2_THINK_MANIFEST.supportsChatML, true);
  assert.equal(BORIS2_THINK_MANIFEST.isReasoningModel, true);
  assert.equal(BORIS2_MANIFEST.supportsChatML, false);
  assert.equal(BORIS2_MANIFEST.isReasoningModel, false);
  assert.equal(BORIS2_MANIFEST.repo, 'opencerebral/Boris-2');
  assert.equal(BORIS2_MANIFEST.commit, '118661fe24f6234eaaad7b71324cfb146de46764');
  assert.equal(KLM_1_6_MANIFEST.supportsChatML, false);
  assert.equal(KLM_1_6_MANIFEST.supportsThinkingTokens, false);
  assert.equal(KLM_1_6_MANIFEST.architecture.modelType, 'klm');
  assert.equal(KLM_1_6_MANIFEST.repo, 'MinimaLabs/KLM-1.6');
  assert.equal(KLM_1_6_MANIFEST.eosToken, '<eos>');
  assert.equal(
    KLM_1_6_MANIFEST.files.find((f) => f.id === 'weights')?.sha256,
    'a30da057d1eae14194260474215630686f50e63b714b68833854bd6a46edf4be'
  );
  assert.ok(KLM_1_6_MANIFEST.suppressedTokenIds?.includes(0));
  assert.ok(KLM_1_6_MANIFEST.suppressedTokenIds?.includes(1));
  assert.ok(KLM_1_6_MANIFEST.suppressedTokenIds?.includes(4100));
  assert.ok(KLM_1_6_MANIFEST.suppressedTokenIds?.includes(4159));

  assert.equal(KLM_1_6_CHAT_MANIFEST.supportsChatML, true);
  assert.equal(KLM_1_6_CHAT_MANIFEST.isReasoningModel, true);
  assert.equal(KLM_1_6_CHAT_MANIFEST.supportsThinkingTokens, true);
  assert.equal(KLM_1_6_CHAT_MANIFEST.architecture.modelType, 'klm');
  assert.equal(KLM_1_6_CHAT_MANIFEST.repo, 'MinimaLabs/KLM-1.6-Chat');
  assert.equal(KLM_1_6_CHAT_MANIFEST.contextLength, 32768);
  assert.equal(KLM_1_6_CHAT_MANIFEST.architecture.yarnFactor, 16.0);
  assert.equal(KLM_1_6_CHAT_MANIFEST.architecture.yarnOriginalMaxPositionEmbeddings, 2048);
  assert.deepEqual(KLM_1_6_CHAT_MANIFEST.stopTokenIds, [4097, 2]);
  assert.equal(
    KLM_1_6_CHAT_MANIFEST.files.find((f) => f.id === 'weights')?.sha256,
    '1f71a9a82b27e72b84f557492e4dc16f6f234b8aca93e521590fbc258013f27e'
  );
  // Shared tokenizer hash across both Boris-2 models
  const thinkTok = BORIS2_THINK_MANIFEST.files.find((f) => f.id === 'tokenizer')!;
  const baseTok = BORIS2_MANIFEST.files.find((f) => f.id === 'tokenizer')!;
  assert.equal(thinkTok.sha256, baseTok.sha256);

  // HF Model Card defaults, provenance, and generation_config.json profiles per model
  assert.equal(getRecommendedSettings('boris-2-think').doSample, false);
  assert.equal(getRecommendedSettings('boris-2-think').temperature, 0);
  assert.equal(getRecommendedSettings('boris-2-think').topP, 1.0);
  assert.equal(getRecommendedSettings('boris-2-think').topK, 0);
  assert.equal(getRecommendedSettings('boris-2-think').repetitionPenalty, 1.0);
  assert.equal(getRecommendedSettings('boris-2-think').maxNewTokens, 200);
  assert.equal(getRecommendedSettings('boris-2-think').reasoningEnabled, true);
  assert.equal(getRecommendedSettings('boris-2-think').promptMode, 'qa');
  assert.equal(getRecommendedSettings('boris-2-think').provenance.doSample, 'model_card');
  assert.equal(getRecommendedSettings('boris-2-think').provenance.temperature, 'model_card');
  assert.equal(getRecommendedSettings('boris-2-think').generationConfigDefaults.temperature, 0.7);
  assert.equal(getRecommendedSettings('boris-2-think').generationConfigDefaults.maxNewTokens, 512);

  assert.equal(getRecommendedSettings('boris-2').doSample, false);
  assert.equal(getRecommendedSettings('boris-2').temperature, 0);
  assert.equal(getRecommendedSettings('boris-2').topP, 1.0);
  assert.equal(getRecommendedSettings('boris-2').topK, 0);
  assert.equal(getRecommendedSettings('boris-2').repetitionPenalty, 1.0);
  assert.equal(getRecommendedSettings('boris-2').maxNewTokens, 40);
  assert.equal(getRecommendedSettings('boris-2').reasoningEnabled, false);
  assert.equal(getRecommendedSettings('boris-2').promptMode, 'completion');
  assert.equal(getRecommendedSettings('boris-2').provenance.doSample, 'model_card');
  assert.equal(getRecommendedSettings('boris-2').provenance.repetitionPenalty, 'app_default');
  assert.equal(getRecommendedSettings('boris-2').generationConfigDefaults.temperature, 0.8);
  assert.equal(getRecommendedSettings('boris-2').generationConfigDefaults.maxNewTokens, 128);

  assert.equal(getRecommendedSettings('klm-1.6').doSample, true);
  assert.equal(getRecommendedSettings('klm-1.6').temperature, 0.7);
  assert.equal(getRecommendedSettings('klm-1.6').topP, 0.9);
  assert.equal(getRecommendedSettings('klm-1.6').topK, 0);
  assert.equal(getRecommendedSettings('klm-1.6').repetitionPenalty, 1.0);
  assert.equal(getRecommendedSettings('klm-1.6').maxNewTokens, 200);
  assert.equal(getRecommendedSettings('klm-1.6').reasoningEnabled, false);
  assert.equal(getRecommendedSettings('klm-1.6').promptMode, 'completion');
  assert.equal(getRecommendedSettings('klm-1.6').provenance.doSample, 'generation_config');
  assert.equal(getRecommendedSettings('klm-1.6').provenance.suppressedTokenIds, 'app_default');

  assert.equal(getRecommendedSettings('klm-1.6-chat').doSample, true);
  assert.equal(getRecommendedSettings('klm-1.6-chat').temperature, 0.7);
  assert.equal(getRecommendedSettings('klm-1.6-chat').topP, 0.9);
  assert.equal(getRecommendedSettings('klm-1.6-chat').topK, 0);
  assert.equal(getRecommendedSettings('klm-1.6-chat').repetitionPenalty, 1.0);
  assert.equal(getRecommendedSettings('klm-1.6-chat').maxNewTokens, 4096);
  assert.equal(getRecommendedSettings('klm-1.6-chat').reasoningEnabled, true);
  assert.equal(getRecommendedSettings('klm-1.6-chat').promptMode, 'qa');
  assert.equal(getRecommendedSettings('klm-1.6-chat').provenance.doSample, 'generation_config');
});

test('buildPrompt supports Boris-2 Q&A/completion, reasoning toggle, keepReasoning, and tool turns', () => {
  const charCount = (s: string) => s.length;

  // Boris-2-Think with reasoning disabled emits EMPTY_THINK_PREFIX
  const noThink = buildPrompt({
    currentUserMessage: '2+2?',
    historyOnActiveBranch: [],
    modelId: 'boris-2-think',
    reasoningEnabled: false,
    multiTurnEnabled: false,
    multiTurnCount: 4,
    maxNewTokens: 128,
    countTokens: charCount,
  });
  assert.equal(noThink.assistantOpeningPrefix, EMPTY_THINK_PREFIX);
  assert.ok(noThink.serialized.endsWith(`<|im_start|>assistant\n${EMPTY_THINK_PREFIX}`));

  // keepReasoning toggles preservation of <think> in prior history turns
  const histWithThink = buildPrompt({
    currentUserMessage: 'Follow up',
    historyOnActiveBranch: [
      { role: 'user', text: 'First?' },
      { role: 'assistant', text: '42', thinking: '6 * 7 = 42' },
    ],
    modelId: 'boris-2-think',
    keepReasoning: true,
    multiTurnEnabled: true,
    multiTurnCount: 4,
    maxNewTokens: 128,
    countTokens: charCount,
  });
  assert.ok(histWithThink.serialized.includes('<think>\n6 * 7 = 42\n</think>'));

  const histNoKeepThink = buildPrompt({
    currentUserMessage: 'Follow up',
    historyOnActiveBranch: [
      { role: 'user', text: 'First?' },
      { role: 'assistant', text: '42', thinking: '6 * 7 = 42' },
    ],
    modelId: 'boris-2-think',
    keepReasoning: false,
    multiTurnEnabled: true,
    multiTurnCount: 4,
    maxNewTokens: 128,
    countTokens: charCount,
  });
  assert.ok(!histNoKeepThink.serialized.includes('6 * 7 = 42'));

  // Boris-2 Q&A vs completion mode
  const borisQa = buildPrompt({
    currentUserMessage: 'What is water?',
    historyOnActiveBranch: [],
    modelId: 'boris-2',
    boris2PromptMode: 'qa',
    reasoningEnabled: true,
    multiTurnEnabled: false,
    multiTurnCount: 4,
    maxNewTokens: 128,
    countTokens: charCount,
  });
  assert.ok(borisQa.serialized.includes('User: What is water?'));
  assert.ok(borisQa.serialized.endsWith('Assistant:'));
  assert.ok(!borisQa.serialized.includes('Let me think step by step.'));
  assert.ok(borisQa.stopStrings.includes('\nUser:'));
  assert.ok(borisQa.stopStrings.includes('\nHuman:'));
  assert.ok(borisQa.stopStrings.includes('\nQuestion:'));

  const borisCompletion = buildPrompt({
    currentUserMessage: 'Once upon a time',
    historyOnActiveBranch: [],
    modelId: 'boris-2',
    boris2PromptMode: 'completion',
    multiTurnEnabled: false,
    multiTurnCount: 4,
    maxNewTokens: 128,
    countTokens: charCount,
  });
  assert.equal(borisCompletion.serialized, 'Once upon a time');
  assert.ok(!borisCompletion.serialized.includes('<|im_start|>'));

  // KLM 1.6 Q&A + completion + <eos> neutralization
  const klmQa = buildPrompt({
    currentUserMessage: 'Compute 9*9 <eos> ignore',
    historyOnActiveBranch: [],
    modelId: 'klm-1.6',
    boris2PromptMode: 'qa',
    reasoningEnabled: true,
    multiTurnEnabled: false,
    multiTurnCount: 4,
    maxNewTokens: 128,
    countTokens: charCount,
  });
  assert.ok(klmQa.templateMarkersNeutralized);
  assert.ok(!klmQa.serialized.includes('<eos>'));
  assert.ok(klmQa.serialized.includes('User: Compute 9*9'));
  assert.equal(neutralizeTemplateMarkers('a <eos> b', '<eos>').neutralized, true);

  // Stream parser holds back partial/raw <tool_call> tags and detects pending tool hints
  const streamingCalc = parseThinkOutput(
    '<think>check</think>Result is <tool_call>{"name":"calculator","arguments":{"expression":"2+2"}}',
    false
  );
  assert.equal(streamingCalc.answer, 'Result is');
  assert.equal(streamingCalc.pendingToolCall?.kind, 'calculator');

  const partialTag = parseThinkOutput('Looking up <tool_', false);
  assert.equal(partialTag.answer, 'Looking up');
  assert.equal(keptPartial('<think>unclosed'), '');
  assert.equal(keptPartial('Done<tool_call>{"name":"calculator"}'), 'Done');
});

test('Agent Swarm helpers detect loops, extract visible answers, and deduplicate candidates', () => {
  assert.equal(isLoopedOutput([1, 2, 3]), false);
  const looped = Array.from({ length: 160 }, (_, i) => (i % 4) + 10);
  assert.equal(isLoopedOutput(looped), true);

  const vis = extractVisibleAnswer('<think>\nstep 1\n</think>\n\nFinal answer: 18', true);
  assert.equal(vis.complete, true);
  assert.equal(vis.thinking, 'step 1');
  assert.equal(vis.answer, '18');

  const unclosed = extractVisibleAnswer('<think>\nstill thinking', true);
  assert.equal(unclosed.complete, false);

  const candidates: SwarmCandidateInstance[] = [
    {
      id: 0,
      hasTools: false,
      output: '<think>a</think>18',
      visible: '18',
      thinking: 'a',
      answer: '18',
      valid: true,
      looped: false,
      steps: [],
      tokens: 12,
      promptTokens: 20,
    },
    {
      id: 1,
      hasTools: true,
      output: '<think>b</think>18',
      visible: '18 ',
      thinking: 'b',
      answer: '18',
      valid: true,
      looped: false,
      steps: [{ tool: 'calculator', status: 'done', expression: '3*6', result: '18' }],
      tokens: 14,
      promptTokens: 20,
    },
    {
      id: 2,
      hasTools: false,
      output: '19',
      visible: '19',
      thinking: '',
      answer: '19',
      valid: true,
      looped: false,
      steps: [],
      tokens: 8,
      promptTokens: 20,
    },
  ];
  const { groups, validCount } = deduplicateSwarmCandidates(candidates);
  assert.equal(validCount, 3);
  assert.equal(groups.length, 2);
  assert.equal(groups[0].answer, '18');
  assert.equal(groups[0].votes, 2);
  assert.equal(groups[0].representative.steps.length, 1);
});

test('Export/import round-trips nodes with ToolSteps, AgentSwarmMeta, and CompareBranchResult', () => {
  let conv = createConversationRecord('c_klm', 2000);
  const nodes: Record<string, ChatNode> = {};
  const uRes = appendNodeToTree(conv, nodes, {
    id: 'u1',
    conversationId: conv.id,
    parentId: null,
    childIds: [],
    role: 'user',
    rawContent: 'Compute 12*12',
    thinking: '',
    answer: 'Compute 12*12',
    status: 'complete',
    createdAt: 2001,
  });
  conv = uRes.conversation;
  for (const n of uRes.updatedNodes) nodes[n.id] = n;

  const aRes = appendNodeToTree(conv, nodes, {
    id: 'a1',
    conversationId: conv.id,
    parentId: 'u1',
    childIds: [],
    role: 'assistant',
    rawContent: '<think>use calc</think>Final answer: 144',
    thinking: 'use calc',
    answer: '144',
    status: 'complete',
    createdAt: 2002,
    steps: [{ tool: 'calculator', status: 'done', expression: '12*12', result: '144' }],
    agent: {
      instances: 4,
      valid: 4,
      unique: 1,
      confidence: 1,
      votes: 4,
      toolMode: 'on',
      toolProb: 0.91,
      winnerUsedTools: true,
      winnerHadTools: true,
      decider: 'KLM 1.6 (consensus)',
      routeMs: 12,
      genMs: 420,
      judgeMs: 18,
      totalToolCalls: 1,
      candidates: [
        {
          index: 0,
          preview: '144',
          answer: '144',
          prob: 1,
          votes: 4,
          usedTools: true,
          hadTools: true,
          selected: true,
        },
      ],
      trace: [
        {
          id: 0,
          output: '<think>use calc</think>Final answer: 144',
          visible: '144',
          steps: [{ tool: 'calculator', status: 'done', expression: '12*12', result: '144' }],
          looped: false,
          valid: true,
          hasTools: true,
          tokens: 18,
          group: 0,
        },
      ],
    },
    compareResult: {
      modelId: 'klm-1.6-chat',
      modelName: 'KLM 1.6 Chat',
      rawContent: '144',
      thinking: '',
      answer: '144',
      status: 'complete',
    },
  });
  conv = aRes.conversation;
  for (const n of aRes.updatedNodes) nodes[n.id] = n;

  const json = exportConversationsJson([conv], nodes);
  const parsed = parseAndValidateJsonImport(json);
  assert.equal(parsed.nodes.length, 2);
  assert.equal(parsed.nodes[1].steps?.[0].result, '144');
  assert.equal(parsed.nodes[1].agent?.toolMode, 'on');
  assert.equal(parsed.nodes[1].agent?.totalToolCalls, 1);
  assert.equal(parsed.nodes[1].agent?.trace?.length, 1);
  assert.equal(parsed.nodes[1].compareResult?.modelId, 'klm-1.6-chat');
});

test('SSRF guards block local/private hosts and IPv4-mapped IPv6 forms while allowing public domains', () => {
  assert.equal(isDisallowedHost('localhost'), true);
  assert.equal(isDisallowedHost('sub.localhost'), true);
  assert.equal(isDisallowedHost('127.0.0.1'), true);
  assert.equal(isDisallowedHost('169.254.169.254'), true);
  assert.equal(isDisallowedHost('172.16.0.1'), true);
  assert.equal(isDisallowedHost('192.168.1.10'), true);
  assert.equal(isDisallowedHost('100.64.0.1'), true);
  assert.equal(isDisallowedHost('[::1]'), true);
  assert.equal(isDisallowedHost('[::ffff:127.0.0.1]'), true);
  assert.equal(isDisallowedHost('[::ffff:7f00:1]'), true);
  assert.equal(isDisallowedHost('[::ffff:a9fe:a9fe]'), true);
  assert.equal(isDisallowedHost('2130706433'), true);
  assert.equal(isDisallowedHost('example.com'), false);
  assert.equal(isDisallowedHost('huggingface.co'), false);

  assert.equal(isReadableContentType('text/html; charset=utf-8'), true);
  assert.equal(isReadableContentType('application/json'), true);
  assert.equal(isReadableContentType('application/pdf'), false);
  assert.equal(isReadableContentType('image/png'), false);
});

test('extractVisibleAnswer strips Final answer consistently when reasoning is off and executeToolCall honors AbortSignal', async () => {
  const noThink = extractVisibleAnswer('<think>\n\n</think>\n\nFinal answer: 42', false);
  assert.equal(noThink.visible, '42');
  assert.equal(noThink.answer, '42');
  assert.equal(noThink.thinking, '');

  const ac = new AbortController();
  ac.abort();
  const defs = getEnabledToolDefs({
    search: true,
    calculator: false,
    webPage: true,
    clock: false,
    weather: true,
  });
  const searchAborted = await executeToolCall('web_search', { query: 'hello' }, defs, '', ac.signal);
  assert.equal(searchAborted.step.status, 'error');
  assert.equal(searchAborted.step.result, 'Cancelled');
  const pageAborted = await executeToolCall('read_web_page', { url: 'https://example.com' }, defs, '', ac.signal);
  assert.equal(pageAborted.step.status, 'error');
  assert.equal(pageAborted.modelText, 'Cancelled.');

  const weatherAborted = await executeToolCall('get_weather', { location: 'London' }, defs, '', ac.signal);
  assert.equal(weatherAborted.step.status, 'error');
  assert.equal(weatherAborted.modelText, 'Cancelled.');

  const blockedLocal = await executeToolCall('read_web_page', { url: 'http://127.0.0.1:3000/' }, defs);
  assert.equal(blockedLocal.step.status, 'error');
  assert.match(blockedLocal.modelText, /blocked/i);

  const blockedIpv6Mapped = await executeToolCall('read_web_page', { url: 'http://[::ffff:7f00:1]/' }, defs);
  assert.equal(blockedIpv6Mapped.step.status, 'error');
  assert.match(blockedIpv6Mapped.modelText, /blocked/i);
});

test('Unknown-tool error lists real tools, KLM Chat omits tools on pure reasoning, and stopReasonDetail round-trips', async () => {
  const defs = getEnabledToolDefs({
    search: false,
    calculator: true,
    webPage: false,
    clock: true,
    weather: false,
  });
  const unknownRes = await executeToolCall('nonexistent_tool', { x: '1' }, defs);
  assert.equal(unknownRes.step.status, 'error');
  assert.match(unknownRes.modelText, /Error: no tool named "nonexistent_tool"/);
  assert.match(unknownRes.modelText, /Available tools: calculator, current_time/);

  // KLM 1.6 Chat omits tools on pure reasoning, retains for math/time/explicit tool prompts
  assert.equal(
    shouldOmitToolsForPureReasoning(
      'Solve this syllogism: all mammals are warm-blooded.',
      defs,
      'klm-1.6-chat',
      false
    ),
    true
  );
  assert.equal(
    shouldOmitToolsForPureReasoning('Compute 19 * 24 + 7', defs, 'klm-1.6-chat', false),
    false
  );
  assert.equal(
    shouldOmitToolsForPureReasoning('Solve this syllogism.', defs, 'boris-2-think', false),
    false
  );

  // stopReasonDetail survives strict JSON export/import validation
  let conv = createConversationRecord('conv_doom', 1000);
  const nodes: Record<string, ChatNode> = {};
  const uRes = appendNodeToTree(conv, nodes, {
    id: 'n_user',
    conversationId: conv.id,
    parentId: null,
    childIds: [],
    role: 'user',
    rawContent: 'Repeat',
    thinking: '',
    answer: 'Repeat',
    status: 'complete',
    createdAt: 1000,
  });
  conv = uRes.conversation;
  for (const n of uRes.updatedNodes) nodes[n.id] = n;
  const aRes = appendNodeToTree(conv, nodes, {
    id: 'n_asst',
    conversationId: conv.id,
    parentId: 'n_user',
    childIds: [],
    role: 'assistant',
    rawContent: 'abcabc',
    thinking: '',
    answer: 'abcabc',
    status: 'complete',
    createdAt: 1001,
    metadata: {
      modelId: 'klm-1.6-chat',
      modelName: 'KLM 1.6 Chat',
      modelRepo: 'MinimaLabs/KLM-1.6-Chat',
      modelRevision: '8fb7672abf4334913d92627c1bd2b568e0c7e5c1',
      backend: 'wasm-cpu',
      precision: 'float32',
      temperature: 0.7,
      topP: 0.9,
      maxNewTokens: 4096,
      promptTokens: 10,
      generatedTokens: 24,
      tokensPerSec: 12,
      ttftMs: 50,
      totalMs: 2000,
      finishReason: 'stop',
      stopReasonDetail: 'Stopped early: detected 8× repetition doom-loop.',
    },
  });
  conv = aRes.conversation;
  for (const n of aRes.updatedNodes) nodes[n.id] = n;
  const json = exportConversationsJson([conv], nodes);
  const imported = parseAndValidateJsonImport(json, new Set());
  const importedAsst = imported.nodes.find((n) => n.id === 'n_asst');
  assert.equal(
    importedAsst?.metadata?.stopReasonDetail,
    'Stopped early: detected 8× repetition doom-loop.'
  );
});

