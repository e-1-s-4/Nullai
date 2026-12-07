import { buildPrompt, serializeChatML, type Boris2PromptMode, type HistoryTurnInput } from '../chat/prompt';
import { parseThinkOutput } from '../chat/stream-parser';
import { getModelManifest, type ModelId } from '../model/manifest';
import {
  EMPTY_THINK_PREFIX,
  executeToolCall,
  MAX_OTHER_TOOL_CALLS,
  MAX_TOOL_CALCS,
  MAX_TOOL_SEARCHES,
  type ToolExecutionOutcome,
} from '../tools/execute-tool';
import {
  buildToolsSystemPrompt,
  ensureClosedToolCallMarkup,
  extractThinkingBody,
  parseToolCalls,
  withoutExtraThinking,
  type ToolDefinition,
  type ToolStep,
} from '../tools/tool-parser';
import { inferenceClient } from './client';
import type { BackendKind } from './types';

export const MIN_AGENT_INSTANCES = 2;
export const MAX_AGENT_INSTANCES = 20;

export interface SwarmCandidateSummary {
  index: number;
  preview: string;
  answer: string;
  prob: number;
  probFwd?: number;
  probRev?: number;
  votes: number;
  usedTools: boolean;
  hadTools: boolean;
  selected: boolean;
}

export interface SwarmTraceEntry {
  id: number;
  output: string;
  visible: string;
  steps: ToolStep[];
  looped: boolean;
  valid: boolean;
  hasTools: boolean;
  tokens: number;
  group?: number | null;
}

export interface AgentSwarmMeta {
  instances: number;
  valid: number;
  unique: number;
  confidence: number;
  votes: number;
  toolMode: 'on' | 'off' | 'hybrid' | 'disabled';
  toolProb: number | null;
  winnerUsedTools: boolean;
  winnerHadTools: boolean;
  totalToolCalls?: number;
  decider: string;
  routeMs: number;
  genMs: number;
  judgeMs: number;
  candidates: SwarmCandidateSummary[];
  trace?: SwarmTraceEntry[];
}

export type SwarmPhase = 'routing' | 'routed' | 'generating' | 'judging' | 'done';

export interface SwarmLiveProgress {
  phase: SwarmPhase;
  total: number;
  done: number;
  active: number;
  tools: number;
  toolMode: 'on' | 'off' | 'hybrid' | 'disabled';
  toolProb: number | null;
  valid?: number;
  unique?: number;
  agentStates: Array<'queued' | 'running' | 'done' | 'error'>;
}

export interface SwarmCandidateInstance {
  id: number;
  hasTools: boolean;
  output: string;
  visible: string;
  thinking: string;
  answer: string;
  valid: boolean;
  looped: boolean;
  steps: ToolStep[];
  tokens: number;
  promptTokens: number;
}

export interface AgentSwarmOutcome {
  winnerRawOutput: string;
  winnerThinking: string;
  winnerAnswer: string;
  steps: ToolStep[];
  stopped: boolean;
  promptTokens: number;
  totalGeneratedTokens: number;
  latencyMs: number;
  tokensPerSec: number;
  backend: BackendKind;
  agentMeta: AgentSwarmMeta;
}

const DECIDER_SYSTEM =
  'Apply the criterion to the evidence. Choose exactly one listed option. Answer with its letter only.';
const DECIDER_CHOICE_QUESTION =
  "Which response is the most accurate, helpful, well-reasoned, and well-formatted reply to the user's latest message?";
const TOOL_ROUTE_QUESTION =
  "Does answering the user's latest message genuinely need external tools (web search for current events or obscure facts, reading a URL, exact calculator arithmetic, current date/time, or live weather)?";
const TOOL_ROUTE_YES =
  'Needs external tools to look up live facts, browse a URL, check time/weather, or compute exact arithmetic';
const TOOL_ROUTE_NO =
  'Better answered with pure reasoning and general knowledge without tools (writing, coding, logic, explanations, chat)';

const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
const TOOL_HIGH_THRESHOLD = 0.72;
const TOOL_LOW_THRESHOLD = 0.28;
const MAX_AGENT_TOOL_ROUNDS = 4;

export function normalizeAnswerText(text: string): string {
  return text.toLowerCase().replace(/\s+/g, ' ').trim();
}

export function extractVisibleAnswer(
  rawText: string,
  reasoningEnabled: boolean
): { visible: string; thinking: string; answer: string; complete: boolean } {
  const parsed = parseThinkOutput(rawText, true);
  if (!reasoningEnabled) {
    const clean = withoutExtraThinking(rawText).trim();
    const stripped = parseThinkOutput(clean, true);
    const cleanAnswer = (stripped.answer || clean).trim();
    return {
      visible: cleanAnswer,
      thinking: '',
      answer: cleanAnswer,
      complete: cleanAnswer.length > 0,
    };
  }
  if (rawText.includes('<think>') && !rawText.includes('</think>')) {
    return {
      visible: '',
      thinking: parsed.thinking,
      answer: '',
      complete: false,
    };
  }
  const answer = parsed.answer || (parsed.usedFallbackRaw ? parsed.raw.trim() : '');
  return {
    visible: answer,
    thinking: parsed.thinking,
    answer,
    complete: answer.length > 0,
  };
}

export function isLoopedOutput(ids: number[]): boolean {
  if (ids.length < 96) return false;
  const tail = ids.slice(-192);
  const n = tail.length;
  const last = tail[n - 1];
  const limit = Math.min(64, Math.floor(n / 4));
  for (let p = 1; p <= limit; p++) {
    if (tail[n - 1 - p] !== last) continue;
    const run = Math.max(4 * p, 64);
    if (run <= n) {
      let same = true;
      for (let k = 0; k < run - p; k++) {
        if (tail[n - run + p + k] !== tail[n - run + k]) {
          same = false;
          break;
        }
      }
      if (same) return true;
    }
  }
  return false;
}

export interface DeduplicatedGroup {
  normKey: string;
  answer: string;
  votes: number;
  representative: SwarmCandidateInstance;
}

export function deduplicateSwarmCandidates(
  instances: SwarmCandidateInstance[]
): { groups: DeduplicatedGroup[]; validCount: number } {
  const validCount = instances.filter((x) => x.valid).length;
  const groupsMap = new Map<string, DeduplicatedGroup>();

  for (const inst of instances) {
    const text = (inst.visible || inst.output).trim();
    const key = normalizeAnswerText(text) || `__empty_${inst.id}`;
    const existing = groupsMap.get(key);
    if (existing) {
      existing.votes += 1;
      if (
        (inst.valid && !existing.representative.valid) ||
        (inst.valid === existing.representative.valid &&
          inst.steps.length > existing.representative.steps.length)
      ) {
        existing.representative = inst;
        existing.answer = text;
      }
    } else {
      groupsMap.set(key, {
        normKey: key,
        answer: text,
        votes: 1,
        representative: inst,
      });
    }
  }

  const groups = Array.from(groupsMap.values()).sort((a, b) => {
    if (a.representative.valid !== b.representative.valid) {
      return a.representative.valid ? -1 : 1;
    }
    if (b.votes !== a.votes) return b.votes - a.votes;
    return b.representative.steps.length - a.representative.steps.length;
  });

  return { groups, validCount };
}

function heuristicToolNeedScore(prompt: string, tools: ToolDefinition[]): number {
  const lower = prompt.toLowerCase();
  const hasName = (n: string) => tools.some((t) => t.name === n);
  let score = 0.25;
  if (hasName('read_web_page') && /https?:\/\//i.test(prompt)) score = Math.max(score, 0.92);
  if (
    hasName('get_weather') &&
    /\b(weather|forecast|temperature|rain|snow|humid|wind)\b/i.test(lower)
  ) {
    score = Math.max(score, 0.88);
  }
  if (
    hasName('current_time') &&
    /\b(current time|what time|today'?s date|day of the week|timezone)\b/i.test(lower)
  ) {
    score = Math.max(score, 0.88);
  }
  if (
    hasName('web_search') &&
    /\b(latest|recent|news|today|yesterday|2025|2026|current|price of|who won|release date|look up|search)\b/i.test(
      lower
    )
  ) {
    score = Math.max(score, 0.78);
  }
  if (
    hasName('calculator') &&
    (/\d\s*[\+\-\*\/\^×÷]\s*\d/.test(prompt) ||
      /\b(sqrt|factorial|percent|compound interest|calculate|compute|sin|cos|tan|logarithm)\b/i.test(
        lower
      ))
  ) {
    score = Math.max(score, 0.74);
  }
  return score;
}

async function getOptionLetterTokenIds(
  count: number,
  modelId: ModelId
): Promise<number[]> {
  const ids: number[] = [];
  for (let i = 0; i < count; i++) {
    const ch = LETTERS[i] ?? 'A';
    const toks = await inferenceClient.encodeText(ch, modelId);
    ids.push(toks[toks.length - 1] ?? 0);
  }
  return ids;
}

function buildDecisionPromptText(
  evidence: string,
  options: string[],
  question: string,
  modelId: ModelId
): string {
  const optLines = options.map((opt, idx) => `${LETTERS[idx]}) ${opt}`);
  const userContent = `Evidence:\n${evidence || '(none)'}\n\nQuestion: ${question}\nOptions:\n${optLines.join(
    '\n'
  )}\n\nAnswer letter:`;
  const manifest = getModelManifest(modelId);
  if (manifest.supportsChatML) {
    const isKlmChat = manifest.id === 'klm-1.6-chat';
    return serializeChatML(
      [
        {
          role: 'system',
          content: isKlmChat ? `${DECIDER_SYSTEM}\n\n/no_think` : DECIDER_SYSTEM,
        },
        { role: 'user', content: userContent },
      ],
      true,
      isKlmChat ? EMPTY_THINK_PREFIX : ''
    );
  }
  return `${DECIDER_SYSTEM}\n\n${userContent} `;
}

export async function routeToolsForSwarm(
  prompt: string,
  tools: ToolDefinition[],
  modelId: ModelId
): Promise<{ mode: 'on' | 'off' | 'hybrid' | 'disabled'; prob: number | null }> {
  if (tools.length === 0) return { mode: 'disabled', prob: null };

  const heur = heuristicToolNeedScore(prompt, tools);
  const manifest = getModelManifest(modelId);
  if (!manifest.supportsChatML) {
    const mode =
      heur >= TOOL_HIGH_THRESHOLD ? 'on' : heur <= TOOL_LOW_THRESHOLD ? 'off' : 'hybrid';
    return { mode, prob: Number(heur.toFixed(4)) };
  }

  try {
    const toolNames = tools.map((t) => t.name).join(', ');
    const q = `${TOOL_ROUTE_QUESTION} Available tools: ${toolNames}.`;
    const decPrompt = buildDecisionPromptText(
      `user: ${prompt}`,
      [`yes: ${TOOL_ROUTE_YES}`, `no: ${TOOL_ROUTE_NO}`],
      q,
      modelId
    );
    const promptIds = await inferenceClient.encodeText(decPrompt, modelId);
    const optionTokenIds = await getOptionLetterTokenIds(2, modelId);
    const probs = await inferenceClient.scoreOptions({
      promptIds,
      optionTokenIds,
      temperature: 1.25,
    });
    const modelYes = probs[0] ?? 0.5;
    const blended = heur * 0.55 + modelYes * 0.45;
    const mode =
      blended >= TOOL_HIGH_THRESHOLD
        ? 'on'
        : blended <= TOOL_LOW_THRESHOLD
          ? 'off'
          : 'hybrid';
    return { mode, prob: Number(blended.toFixed(4)) };
  } catch {
    const mode =
      heur >= TOOL_HIGH_THRESHOLD ? 'on' : heur <= TOOL_LOW_THRESHOLD ? 'off' : 'hybrid';
    return { mode, prob: Number(heur.toFixed(4)) };
  }
}

export interface RunSwarmParams {
  modelId: ModelId;
  boris2PromptMode: Boris2PromptMode;
  userMessage: string;
  history: HistoryTurnInput[];
  systemPrompt: string;
  reasoningEnabled: boolean;
  keepReasoning: boolean;
  multiTurnEnabled: boolean;
  multiTurnCount: number;
  doSample?: boolean;
  temperature: number;
  topP: number;
  topK?: number;
  seed?: number | null;
  repetitionPenalty: number;
  maxNewTokens: number;
  enabledTools: ToolDefinition[];
  agentCount: number;
  returnTrace?: boolean;
  timeBudgetMs?: number;
  abortSignal?: AbortSignal;
  onProgress: (p: SwarmLiveProgress) => void;
  isCancelled: () => boolean;
}

export async function runAgentSwarm(params: RunSwarmParams): Promise<AgentSwarmOutcome> {
  const tStart = performance.now();
  const manifest = getModelManifest(params.modelId);
  const n = Math.max(
    MIN_AGENT_INSTANCES,
    Math.min(MAX_AGENT_INSTANCES, Math.round(params.agentCount || 4))
  );
  const temp = Math.max(0, params.temperature);
  const timeBudgetMs = Math.max(15_000, params.timeBudgetMs ?? 120_000);
  const agentStates: Array<'queued' | 'running' | 'done' | 'error'> = Array.from(
    { length: n },
    () => 'queued'
  );

  // 1. Tool routing phase
  const tRouteStart = performance.now();
  let toolRoute: { mode: 'on' | 'off' | 'hybrid' | 'disabled'; prob: number | null } = {
    mode: 'disabled',
    prob: null,
  };
  if (params.enabledTools.length > 0 && !params.isCancelled()) {
    params.onProgress({
      phase: 'routing',
      total: n,
      done: 0,
      active: 0,
      tools: 0,
      toolMode: 'hybrid',
      toolProb: null,
      agentStates: [...agentStates],
    });
    toolRoute = await routeToolsForSwarm(
      params.userMessage,
      params.enabledTools,
      params.modelId
    );
  }
  const routeMs = Math.round(performance.now() - tRouteStart);

  params.onProgress({
    phase: 'routed',
    total: n,
    done: 0,
    active: 0,
    tools: 0,
    toolMode: toolRoute.mode,
    toolProb: toolRoute.prob,
    agentStates: [...agentStates],
  });

  // Tokenize helper + per-run deduplicated tool execution cache
  const tokCache = new Map<string, number>();
  const toolCache = new Map<string, ToolExecutionOutcome>();
  const countTokensSync = (s: string) => tokCache.get(s) ?? Math.ceil(s.length / 3) + 16;
  const warmTokenCount = async (s: string) => {
    if (tokCache.has(s)) return tokCache.get(s)!;
    const ids = await inferenceClient.encodeText(s, params.modelId);
    tokCache.set(s, ids.length);
    return ids.length;
  };

  // 2. Generation phase across N agent trajectories
  const tGenStart = performance.now();
  const instances: SwarmCandidateInstance[] = [];
  let totalToolsUsed = 0;
  let totalGeneratedTokens = 0;
  let sharedPromptTokens = 0;
  let lastBackend: BackendKind = 'wasm-cpu';

  const half = Math.floor(n / 2);

  for (let i = 0; i < n; i++) {
    if (params.isCancelled()) break;
    if (i > 0 && performance.now() - tStart >= timeBudgetMs) break;

    const useTools =
      toolRoute.mode === 'on' || (toolRoute.mode === 'hybrid' && i < half);
    const agentTools = useTools ? params.enabledTools : [];
    const toolsSysPrompt = agentTools.length > 0 ? buildToolsSystemPrompt(agentTools) : '';

    agentStates[i] = 'running';
    params.onProgress({
      phase: 'generating',
      total: n,
      done: instances.length,
      active: 1,
      tools: totalToolsUsed,
      toolMode: toolRoute.mode,
      toolProb: toolRoute.prob,
      agentStates: [...agentStates],
    });

    try {
      const steps: ToolStep[] = [];
      const intermediateToolMessages: Array<{ role: 'assistant' | 'tool'; content: string }> = [];
      let agentOut = '';
      let agentGenTokens = 0;
      let agentLooped = false;
      let agentPromptTokens = 0;

      for (let round = 0; round < MAX_AGENT_TOOL_ROUNDS; round++) {
        if (params.isCancelled()) break;
        const remainingBudget = Math.max(32, params.maxNewTokens - agentGenTokens);
        if (remainingBudget <= 0) break;

        let built = buildPrompt({
          currentUserMessage: params.userMessage,
          historyOnActiveBranch: params.history,
          systemPrompt: params.systemPrompt,
          toolsSystemPrompt: toolsSysPrompt,
          modelId: params.modelId,
          boris2PromptMode: params.boris2PromptMode,
          reasoningEnabled: params.reasoningEnabled,
          keepReasoning: params.keepReasoning,
          intermediateToolMessages,
          multiTurnEnabled: params.multiTurnEnabled,
          multiTurnCount: params.multiTurnCount,
          maxNewTokens: remainingBudget,
          countTokens: countTokensSync,
        });
        for (let iter = 0; iter < 16; iter++) {
          const missing = new Set<string>();
          built = buildPrompt({
            currentUserMessage: params.userMessage,
            historyOnActiveBranch: params.history,
            systemPrompt: params.systemPrompt,
            toolsSystemPrompt: toolsSysPrompt,
            modelId: params.modelId,
            boris2PromptMode: params.boris2PromptMode,
            reasoningEnabled: params.reasoningEnabled,
            keepReasoning: params.keepReasoning,
            intermediateToolMessages,
            multiTurnEnabled: params.multiTurnEnabled,
            multiTurnCount: params.multiTurnCount,
            maxNewTokens: remainingBudget,
            countTokens: (s) => {
              const v = tokCache.get(s);
              if (v === undefined) missing.add(s);
              return v ?? Math.ceil(s.length / 3) + 16;
            },
          });
          if (missing.size === 0) break;
          await Promise.all(Array.from(missing, (s) => warmTokenCount(s)));
        }

        const promptIds = await inferenceClient.encodeText(built.serialized, params.modelId);
        if (round === 0) {
          agentPromptTokens = promptIds.length;
          if (sharedPromptTokens === 0) sharedPromptTokens = promptIds.length;
        }
        const effectiveMaxNew = Math.max(
          16,
          Math.min(remainingBudget, manifest.contextLength - promptIds.length)
        );
        if (promptIds.length >= manifest.contextLength - 24) break;

        const genRes = await inferenceClient.generate(
          {
            promptIds,
            maxNewTokens: effectiveMaxNew,
            doSample: params.doSample,
            temperature: temp,
            topP: params.topP,
            topK: params.topK,
            seed:
              params.seed != null && Number.isFinite(params.seed)
                ? params.seed + i * 101 + round
                : null,
            repetitionPenalty: params.repetitionPenalty,
            stopStrings: built.stopStrings,
            stopTokenIds: manifest.stopTokenIds,
            eosTokenId: manifest.architecture.eosTokenId,
            suppressTokenIds: manifest.suppressedTokenIds,
          },
          () => {}
        );
        lastBackend = genRes.backend;
        agentGenTokens += genRes.generatedTokens;
        totalGeneratedTokens += genRes.generatedTokens;
        if (isLoopedOutput(genRes.generatedIds)) agentLooped = true;

        const rawRoundText =
          (built.assistantOpeningPrefix || '') +
          (genRes.cleanText ?? genRes.rawText);
        agentOut = !params.reasoningEnabled && manifest.supportsChatML
          ? EMPTY_THINK_PREFIX + withoutExtraThinking(rawRoundText)
          : rawRoundText;

        if (agentTools.length === 0 || params.isCancelled()) break;

        const calls = parseToolCalls(agentOut);
        if (calls.length === 0) break;

        const roundToolResults: string[] = [];
        let limitHit = false;
        for (let k = 0; k < calls.length; k++) {
          if (params.isCancelled() || params.abortSignal?.aborted) break;
          const call = calls[k];
          const thinkBody = k === 0 ? extractThinkingBody(agentOut) : '';
          if (
            call.name === 'calculator' &&
            steps.filter((s) => s.tool === 'calculator').length >= MAX_TOOL_CALCS
          ) {
            limitHit = true;
            break;
          }
          if (
            call.name === 'web_search' &&
            steps.filter((s) => s.tool === 'search').length >= MAX_TOOL_SEARCHES
          ) {
            limitHit = true;
            break;
          }
          if (
            call.name !== 'calculator' &&
            call.name !== 'web_search' &&
            steps.filter((s) => s.tool !== 'calculator' && s.tool !== 'search').length >=
              MAX_OTHER_TOOL_CALLS
          ) {
            limitHit = true;
            break;
          }

          const cacheKey = `${call.name}:${JSON.stringify(call.arguments)}`;
          let outcome = toolCache.get(cacheKey);
          if (outcome) {
            outcome = {
              modelText: outcome.modelText,
              step: { ...outcome.step, think: thinkBody },
            };
          } else {
            outcome = await executeToolCall(
              call.name,
              call.arguments,
              agentTools,
              thinkBody,
              params.abortSignal
            );
            if (params.isCancelled() || params.abortSignal?.aborted) {
              break;
            }
            toolCache.set(cacheKey, outcome);
          }

          steps.push(outcome.step);
          roundToolResults.push(outcome.modelText);
          totalToolsUsed++;
        }
        if (limitHit || roundToolResults.length === 0 || params.isCancelled()) break;
        intermediateToolMessages.push({
          role: 'assistant',
          content: ensureClosedToolCallMarkup(agentOut),
        });
        for (const r of roundToolResults) {
          intermediateToolMessages.push({ role: 'tool', content: r });
        }
      }

      const vis = extractVisibleAnswer(
        agentOut,
        params.reasoningEnabled && manifest.isReasoningModel
      );
      const valid = vis.complete && !agentLooped && vis.visible.trim().length > 0;
      instances.push({
        id: i,
        hasTools: useTools,
        output: agentOut,
        visible: vis.visible,
        thinking: vis.thinking,
        answer: vis.answer,
        valid,
        looped: agentLooped,
        steps,
        tokens: agentGenTokens,
        promptTokens: agentPromptTokens,
      });
      agentStates[i] = 'done';
    } catch {
      agentStates[i] = 'error';
    }

    params.onProgress({
      phase: 'generating',
      total: n,
      done: instances.length,
      active: 0,
      tools: totalToolsUsed,
      toolMode: toolRoute.mode,
      toolProb: toolRoute.prob,
      agentStates: [...agentStates],
    });

    // Early unanimous consensus termination once >= 80% (min 4) of large swarms strongly agree
    if (n >= 5 && instances.length >= Math.max(4, Math.ceil(n * 0.8))) {
      const validInsts = instances.filter((x) => x.valid);
      if (validInsts.length >= Math.max(4, Math.ceil(n * 0.8))) {
        const distinctKeys = new Set(
          validInsts.map((x) => normalizeAnswerText(x.visible || x.answer))
        );
        if (distinctKeys.size === 1) {
          break;
        }
      }
    }
  }

  const genMs = Math.max(1, Math.round(performance.now() - tGenStart));

  if (instances.length === 0) {
    return {
      winnerRawOutput: '',
      winnerThinking: '',
      winnerAnswer: '',
      steps: [],
      stopped: params.isCancelled(),
      promptTokens: sharedPromptTokens,
      totalGeneratedTokens,
      latencyMs: Math.round(performance.now() - tStart),
      tokensPerSec: 0,
      backend: lastBackend,
      agentMeta: {
        instances: 0,
        valid: 0,
        unique: 0,
        confidence: 0,
        votes: 0,
        toolMode: toolRoute.mode,
        toolProb: toolRoute.prob,
        winnerUsedTools: false,
        winnerHadTools: false,
        totalToolCalls: 0,
        decider: manifest.displayName,
        routeMs,
        genMs,
        judgeMs: 0,
        candidates: [],
      },
    };
  }

  // 3. Deduplicate & score unique candidates
  const { groups, validCount } = deduplicateSwarmCandidates(instances);
  params.onProgress({
    phase: 'judging',
    total: instances.length,
    done: instances.length,
    active: 0,
    tools: totalToolsUsed,
    toolMode: toolRoute.mode,
    toolProb: toolRoute.prob,
    valid: validCount,
    unique: groups.length,
    agentStates: [...agentStates],
  });

  const tJudgeStart = performance.now();
  let winIdx = 0;
  let probs: number[] = groups.map((g) => g.votes / Math.max(1, instances.length));
  let probFwd: number[] | undefined;
  let probRev: number[] | undefined;
  let deciderName =
    params.doSample === false || temp <= 0
      ? `${manifest.displayName} (greedy consensus)`
      : `${manifest.displayName} (consensus)`;

  if (groups.length > 1 && manifest.supportsChatML && !params.isCancelled()) {
    try {
      const topGroups = groups.slice(0, Math.min(8, groups.length));
      const candidatesTexts = topGroups.map((g) => g.answer.slice(0, 600));
      const evidence = `user: ${params.userMessage}`;
      const fwdPrompt = buildDecisionPromptText(
        evidence,
        candidatesTexts,
        DECIDER_CHOICE_QUESTION,
        params.modelId
      );
      const revPrompt = buildDecisionPromptText(
        evidence,
        [...candidatesTexts].reverse(),
        DECIDER_CHOICE_QUESTION,
        params.modelId
      );
      const [fwdIds, revIds, optTokenIds] = await Promise.all([
        inferenceClient.encodeText(fwdPrompt, params.modelId),
        inferenceClient.encodeText(revPrompt, params.modelId),
        getOptionLetterTokenIds(topGroups.length, params.modelId),
      ]);
      const rawFwd = await inferenceClient.scoreOptions({
        promptIds: fwdIds,
        optionTokenIds: optTokenIds,
        temperature: 1.1,
      });
      const rawRev = await inferenceClient.scoreOptions({
        promptIds: revIds,
        optionTokenIds: optTokenIds,
        temperature: 1.1,
      });
      const alignedRev = topGroups.map(
        (_, i) => rawRev[topGroups.length - 1 - i] ?? 0
      );
      probFwd = rawFwd;
      probRev = alignedRev;

      const totalVotes = topGroups.reduce((s, g) => s + g.votes, 0) || 1;
      const blended = topGroups.map((g, i) => {
        const bidir = ((rawFwd[i] ?? 0) + (alignedRev[i] ?? 0)) * 0.5;
        const voteShare = g.votes / totalVotes;
        const validBonus = g.representative.valid ? 0.15 : 0;
        const toolBonus = g.representative.steps.length > 0 ? 0.08 : 0;
        return bidir * 0.45 + voteShare * 0.55 + validBonus + toolBonus;
      });
      const sumBlended = blended.reduce((a, b) => a + b, 0) || 1;
      const normTop = blended.map((v) => v / sumBlended);

      probs = groups.map((_, idx) => (idx < normTop.length ? normTop[idx] : 0));
      winIdx = probs.reduce(
        (best, cur, idx) => (cur > probs[best] ? idx : best),
        0
      );
      deciderName = `${manifest.displayName} (bidir + consensus)`;
    } catch {
      // Consensus fallback already initialized
    }
  } else if (groups.length === 1) {
    probs = [1];
    winIdx = 0;
  }

  const judgeMs = Math.round(performance.now() - tJudgeStart);
  const winnerGroup = groups[winIdx];
  const winner = winnerGroup.representative;

  const rankedIndices = groups
    .map((_, i) => i)
    .sort((a, b) => (probs[b] ?? 0) - (probs[a] ?? 0));

  const summaryLimit = params.returnTrace ? rankedIndices.length : 8;
  const candidatesSummary: SwarmCandidateSummary[] = rankedIndices
    .slice(0, summaryLimit)
    .map((idx) => {
      const g = groups[idx];
      return {
        index: idx,
        preview: g.answer.slice(0, 260),
        answer: g.answer.slice(0, 2000),
        prob: Number((probs[idx] ?? 0).toFixed(4)),
        ...(probFwd && probRev && idx < probFwd.length
          ? {
              probFwd: Number(probFwd[idx].toFixed(4)),
              probRev: Number(probRev[idx].toFixed(4)),
            }
          : {}),
        votes: g.votes,
        usedTools: g.representative.steps.length > 0,
        hadTools: g.representative.hasTools,
        selected: idx === winIdx,
      };
    });

  let trace: SwarmTraceEntry[] | undefined;
  if (params.returnTrace) {
    const normToGroup = new Map<string, number>();
    groups.forEach((g, gi) => normToGroup.set(g.normKey, gi));
    trace = instances.map((inst) => ({
      id: inst.id,
      output: inst.output,
      visible: inst.visible,
      steps: inst.steps,
      looped: inst.looped,
      valid: inst.valid,
      hasTools: inst.hasTools,
      tokens: inst.tokens,
      group: normToGroup.get(normalizeAnswerText(inst.visible || inst.output)) ?? null,
    }));
  }

  const totalMs = Math.max(1, Math.round(performance.now() - tStart));
  const agentMeta: AgentSwarmMeta = {
    instances: instances.length,
    valid: validCount,
    unique: groups.length,
    confidence: Number((probs[winIdx] ?? 1).toFixed(4)),
    votes: winnerGroup.votes,
    toolMode: toolRoute.mode,
    toolProb: toolRoute.prob,
    winnerUsedTools: winner.steps.length > 0,
    winnerHadTools: winner.hasTools,
    totalToolCalls: totalToolsUsed,
    decider: deciderName,
    routeMs,
    genMs,
    judgeMs,
    candidates: candidatesSummary,
    ...(trace ? { trace } : {}),
  };

  params.onProgress({
    phase: 'done',
    total: instances.length,
    done: instances.length,
    active: 0,
    tools: totalToolsUsed,
    toolMode: toolRoute.mode,
    toolProb: toolRoute.prob,
    valid: validCount,
    unique: groups.length,
    agentStates: [...agentStates],
  });

  return {
    winnerRawOutput: winner.output,
    winnerThinking: winner.thinking,
    winnerAnswer: winner.answer || winnerGroup.answer,
    steps: winner.steps,
    stopped: params.isCancelled(),
    promptTokens: winner.promptTokens || sharedPromptTokens,
    totalGeneratedTokens,
    latencyMs: totalMs,
    tokensPerSec: totalGeneratedTokens / Math.max(0.001, genMs / 1000),
    backend: lastBackend,
    agentMeta,
  };
}
