import { getModelManifest, type ModelId } from '../model/manifest';
import { EMPTY_THINK_PREFIX } from '../tools/execute-tool';

export type Boris2PromptMode = 'qa' | 'completion';

export interface ChatTurnMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
}

export interface HistoryTurnInput {
  role: 'user' | 'assistant';
  /** For user turns, raw user prompt; for assistant turns, final answer text. */
  text: string;
  /** Optional reasoning trace preserved when keepReasoning is enabled. */
  thinking?: string;
}

export interface BuildPromptOptions {
  currentUserMessage: string;
  historyOnActiveBranch: HistoryTurnInput[];
  systemPrompt?: string;
  toolsSystemPrompt?: string;
  modelId?: ModelId;
  boris2PromptMode?: Boris2PromptMode;
  reasoningEnabled?: boolean;
  keepReasoning?: boolean;
  intermediateToolMessages?: Array<{ role: 'assistant' | 'tool'; content: string }>;
  multiTurnEnabled: boolean;
  multiTurnCount: number; // number of individual previous messages
  maxNewTokens: number;
  contextLength?: number;
  countTokens: (serializedText: string) => number;
  encode?: (text: string) => number[];
  decode?: (ids: number[]) => string;
}

export interface BuiltPromptResult {
  messages: ChatTurnMessage[];
  serialized: string;
  assistantOpeningPrefix: string;
  stopStrings: string[];
  promptTokens: number;
  effectiveMaxNewTokens: number;
  droppedHistoryMessages: number;
  currentMessageTruncated: boolean;
  templateMarkersNeutralized: boolean;
}

const MARKER_RE = /<\|(im_start|im_end|endoftext)\|>/g;
const EOS_TAG_RE = /<eos>/g;

export function containsTemplateMarkers(text: string): boolean {
  MARKER_RE.lastIndex = 0;
  return MARKER_RE.test(text);
}

/**
 * Neutralize plain-text control markers so user text or replayed turns cannot
 * break role boundaries or inject fake stop triggers (<|im_end|> or <eos>).
 */
export function neutralizeTemplateMarkers(
  text: string,
  eosToken?: string
): {
  text: string;
  neutralized: boolean;
} {
  let neutralized = false;
  let out = text.replace(MARKER_RE, (_m, inner: string) => {
    neutralized = true;
    return `<|\u200B${inner}|>`;
  });
  if (eosToken === '<eos>') {
    out = out.replace(EOS_TAG_RE, () => {
      neutralized = true;
      return `<\u200Beos>`;
    });
  }
  return { text: out, neutralized };
}

/**
 * Exact ChatML serialization matching Boris-2-Think tokenizer_config.json.
 */
export function serializeChatML(
  messages: ChatTurnMessage[],
  addGenerationPrompt = true,
  assistantPrefix = ''
): string {
  let out = '';
  for (const m of messages) {
    out += `<|im_start|>${m.role}\n${m.content.trim()}<|im_end|>\n`;
  }
  if (addGenerationPrompt) {
    out += `<|im_start|>assistant\n${assistantPrefix}`;
  }
  return out;
}

/**
 * Serialize prompts for pretrained base/foundation models (Boris-2, KLM 1.6)
 * in either structured Q&A mode or pure Text Continuation mode.
 */
export function serializeBoris2Base(
  messages: ChatTurnMessage[],
  mode: Boris2PromptMode,
  _reasoningEnabled = false
): string {
  if (mode === 'completion') {
    const parts: string[] = [];
    for (const m of messages) {
      if (m.role === 'system') {
        if (m.content.trim()) parts.push(m.content.trim());
      } else if (m.role === 'tool') {
        parts.push(`[Tool result]: ${m.content.trim()}`);
      } else {
        parts.push(m.content);
      }
    }
    return parts.join('\n\n');
  }

  // Q&A structured mode for base foundation models (no fabricated CoT prefix)
  const lines: string[] = [];
  for (const m of messages) {
    if (m.role === 'system') {
      if (m.content.trim()) lines.push(`Instruction: ${m.content.trim()}`);
    } else if (m.role === 'user') {
      lines.push(`User: ${m.content.trim()}`);
    } else if (m.role === 'assistant') {
      lines.push(`Assistant: ${m.content.trim()}`);
    } else if (m.role === 'tool') {
      lines.push(`Tool Output: ${m.content.trim()}`);
    }
  }
  lines.push('Assistant:');
  return lines.join('\n\n');
}

export const serializeBaseModel = serializeBoris2Base;

export function buildPrompt(opts: BuildPromptOptions): BuiltPromptResult {
  const manifest = getModelManifest(opts.modelId);
  const ctxLen = opts.contextLength ?? manifest.contextLength;
  const requestedMaxNew = Math.max(1, Math.floor(opts.maxNewTokens));
  const isChatML = manifest.supportsChatML;
  const boris2Mode = opts.boris2PromptMode ?? manifest.recommendedSettings.promptMode;
  const reasoningEnabled =
    manifest.isReasoningModel && (opts.reasoningEnabled ?? manifest.recommendedSettings.reasoningEnabled);
  const keepReasoning = opts.keepReasoning ?? true;

  let templateMarkersNeutralized = false;

  const isKlmChat = manifest.id === 'klm-1.6-chat';
  const thinkingDirective = reasoningEnabled ? '/think' : '/no_think';

  const assistantOpeningPrefix = !isChatML
    ? ''
    : isKlmChat
      ? reasoningEnabled
        ? '<think>\n'
        : EMPTY_THINK_PREFIX
      : !reasoningEnabled
        ? EMPTY_THINK_PREFIX
        : '';

  const userSys = opts.systemPrompt?.trim() ?? '';
  const toolSys = opts.toolsSystemPrompt?.trim() ?? '';
  const baseStops = isChatML
    ? [...manifest.stopStrings]
    : boris2Mode === 'completion'
      ? [...manifest.stopStrings]
      : [
          ...manifest.stopStrings,
          '\nUser:',
          '\n\nUser:',
          '\nHuman:',
          '\n\nHuman:',
          '\nQuestion:',
          '\n\nQuestion:',
        ];
  const stopStrings =
    toolSys && !baseStops.includes('</tool_call>')
      ? [...baseStops, '</tool_call>']
      : baseStops;

  const serializeMessages = (msgs: ChatTurnMessage[], withPrompt: boolean): string => {
    if (isChatML) {
      return serializeChatML(msgs, withPrompt, withPrompt ? assistantOpeningPrefix : '');
    }
    return serializeBoris2Base(msgs, boris2Mode, reasoningEnabled);
  };

  const rawCombinedSystem = [userSys, toolSys].filter(Boolean).join('\n\n');
  const combinedSystem = isKlmChat
    ? rawCombinedSystem
      ? `${rawCombinedSystem}\n\n${thinkingDirective}`
      : thinkingDirective
    : rawCombinedSystem;

  let sysMsg: ChatTurnMessage | null = combinedSystem
    ? (() => {
        const res = neutralizeTemplateMarkers(combinedSystem, manifest.eosToken);
        if (res.neutralized) templateMarkersNeutralized = true;
        return { role: 'system', content: res.text };
      })()
    : null;

  const userNeutral = neutralizeTemplateMarkers(
    boris2Mode === 'completion' && !isChatML
      ? opts.currentUserMessage
      : opts.currentUserMessage.trim(),
    manifest.eosToken
  );
  if (userNeutral.neutralized) templateMarkersNeutralized = true;
  let currentMsg: ChatTurnMessage = { role: 'user', content: userNeutral.text };

  const hardPromptLimit = Math.max(16, ctxLen - 16);
  if (sysMsg) {
    const sysReserveLimit = Math.max(16, Math.floor(hardPromptLimit * 0.55));
    const sysOnlyTokens = opts.countTokens(
      serializeMessages([sysMsg, { role: 'user', content: '' }], true)
    );
    if (sysOnlyTokens > sysReserveLimit) {
      const directiveSuffix = isKlmChat ? `\n\n${thinkingDirective}` : '';
      const sysBody =
        isKlmChat && sysMsg.content.endsWith(directiveSuffix)
          ? sysMsg.content.slice(0, -directiveSuffix.length)
          : isKlmChat && sysMsg.content === thinkingDirective
            ? ''
            : sysMsg.content;

      if (isKlmChat && sysBody.length === 0) {
        sysMsg = { role: 'system', content: thinkingDirective };
      } else if (opts.encode && opts.decode) {
        const overhead = opts.countTokens(
          serializeMessages(
            [{ role: 'system', content: directiveSuffix ? thinkingDirective : '' }, { role: 'user', content: '' }],
            true
          )
        );
        const allowedSys = Math.max(1, sysReserveLimit - overhead - 2);
        const sysIds = opts.encode(sysBody);
        let loTok = 0;
        let hiTok = Math.min(sysIds.length, allowedSys);
        let bestSys = `${opts.decode(sysIds.slice(0, Math.min(8, hiTok))).trimEnd()}…${directiveSuffix}`;
        while (loTok <= hiTok) {
          const midTok = (loTok + hiTok) >>> 1;
          const candText = `${opts.decode(sysIds.slice(0, midTok)).trimEnd()}…${directiveSuffix}`;
          const t = opts.countTokens(
            serializeMessages(
              [{ role: 'system', content: candText }, { role: 'user', content: '' }],
              true
            )
          );
          if (t <= sysReserveLimit) {
            bestSys = candText;
            loTok = midTok + 1;
          } else {
            hiTok = midTok - 1;
          }
        }
        sysMsg = { role: 'system', content: bestSys };
      } else {
        let lo = 1;
        let hi = sysBody.length;
        let best = `${sysBody.slice(0, 32)}…${directiveSuffix}`;
        while (lo <= hi) {
          const mid = (lo + hi) >>> 1;
          const candidateSys = {
            role: 'system' as const,
            content: `${sysBody.slice(0, mid)}…${directiveSuffix}`,
          };
          const t = opts.countTokens(
            serializeMessages([candidateSys, { role: 'user', content: '' }], true)
          );
          if (t <= sysReserveLimit) {
            best = candidateSys.content;
            lo = mid + 1;
          } else {
            hi = mid - 1;
          }
        }
        sysMsg = { role: 'system', content: best };
      }
    }
  }

  const prevLimit = opts.multiTurnEnabled ? Math.max(0, Math.floor(opts.multiTurnCount)) : 0;
  const selectedRaw =
    prevLimit > 0 ? opts.historyOnActiveBranch.slice(-prevLimit) : [];

  const historyMsgs: ChatTurnMessage[] = selectedRaw.map((h) => {
    if (h.role === 'assistant') {
      const n = neutralizeTemplateMarkers(h.text.trim(), manifest.eosToken);
      if (n.neutralized) templateMarkersNeutralized = true;
      const thinkTrim = h.thinking?.trim() ?? '';
      if (isChatML && keepReasoning && thinkTrim) {
        const tn = neutralizeTemplateMarkers(thinkTrim, manifest.eosToken);
        if (tn.neutralized) templateMarkersNeutralized = true;
        return {
          role: 'assistant',
          content: isKlmChat
            ? `<think>\n${tn.text}\n</think>\n\n${n.text}`
            : `<think>\n${tn.text}\n</think>\n\nFinal answer: ${n.text}`,
        };
      }
      return {
        role: 'assistant',
        content: manifest.promptFormat.priorAssistantTemplate(n.text),
      };
    }
    const n = neutralizeTemplateMarkers(h.text.trim(), manifest.eosToken);
    if (n.neutralized) templateMarkersNeutralized = true;
    return { role: 'user', content: n.text };
  });

  const intermediateMsgs: ChatTurnMessage[] = (opts.intermediateToolMessages ?? []).map((m) => {
    const n = neutralizeTemplateMarkers(m.content, manifest.eosToken);
    if (n.neutralized) templateMarkersNeutralized = true;
    return { role: m.role, content: n.text };
  });

  const targetMaxPromptTokens = Math.max(1, ctxLen - requestedMaxNew);
  let droppedHistoryMessages = 0;

  while (historyMsgs.length > 0) {
    const candidate = [
      ...(sysMsg ? [sysMsg] : []),
      ...historyMsgs,
      currentMsg,
      ...intermediateMsgs,
    ];
    const ser = serializeMessages(candidate, true);
    if (opts.countTokens(ser) <= targetMaxPromptTokens) {
      break;
    }
    historyMsgs.shift();
    droppedHistoryMessages++;
  }

  let currentMessageTruncated = false;
  let messages = [
    ...(sysMsg ? [sysMsg] : []),
    ...historyMsgs,
    currentMsg,
    ...intermediateMsgs,
  ];
  let serialized = serializeMessages(messages, true);
  let promptTokens = opts.countTokens(serialized);

  if (promptTokens > hardPromptLimit) {
    currentMessageTruncated = true;
    if (opts.encode && opts.decode) {
      const overheadMsgs = [
        ...(sysMsg ? [sysMsg] : []),
        { role: 'user' as const, content: '' },
        ...intermediateMsgs,
      ];
      const overheadTokens = opts.countTokens(serializeMessages(overheadMsgs, true));
      const allowedUserTokens = Math.max(1, hardPromptLimit - overheadTokens - 2);
      const userIds = opts.encode(currentMsg.content);
      let loTok = 0;
      let hiTok = Math.min(userIds.length, allowedUserTokens);
      let bestUser = `${opts.decode(userIds.slice(0, Math.min(8, hiTok))).trimEnd()}…`;
      while (loTok <= hiTok) {
        const midTok = (loTok + hiTok) >>> 1;
        const candMsg = {
          role: 'user' as const,
          content: `${opts.decode(userIds.slice(0, midTok)).trimEnd()}…`,
        };
        const t = opts.countTokens(
          serializeMessages(
            [...(sysMsg ? [sysMsg] : []), candMsg, ...intermediateMsgs],
            true
          )
        );
        if (t <= hardPromptLimit) {
          bestUser = candMsg.content;
          loTok = midTok + 1;
        } else {
          hiTok = midTok - 1;
        }
      }
      currentMsg = { role: 'user', content: bestUser };
    } else {
      let lo = 1;
      let hi = currentMsg.content.length;
      let best = currentMsg.content.slice(0, 32);
      while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const candidateMsg = {
          role: 'user' as const,
          content: `${currentMsg.content.slice(0, mid)}…`,
        };
        const t = opts.countTokens(
          serializeMessages(
            [...(sysMsg ? [sysMsg] : []), candidateMsg, ...intermediateMsgs],
            true
          )
        );
        if (t <= hardPromptLimit) {
          best = candidateMsg.content;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
      currentMsg = { role: 'user', content: best };
    }
    messages = [...(sysMsg ? [sysMsg] : []), currentMsg, ...intermediateMsgs];
    serialized = serializeMessages(messages, true);
    promptTokens = opts.countTokens(serialized);
  }

  const effectiveMaxNewTokens = Math.max(1, Math.min(requestedMaxNew, ctxLen - promptTokens));

  return {
    messages,
    serialized,
    assistantOpeningPrefix,
    stopStrings,
    promptTokens,
    effectiveMaxNewTokens,
    droppedHistoryMessages,
    currentMessageTruncated,
    templateMarkersNeutralized,
  };
}

export interface ContinuePromptOptions extends Omit<BuildPromptOptions, 'intermediateToolMessages'> {
  existingRawContent: string;
  existingAnswer?: string;
}

export interface BuiltContinuePromptResult {
  serialized: string;
  stopStrings: string[];
  promptTokens: number;
  effectiveMaxNewTokens: number;
  existingPrefixUsed: string;
}

/**
 * Build a continuation prompt appending the already-generated assistant output
 * cleanly onto the serialized prompt while staying within the context window.
 */
export function buildContinuePrompt(opts: ContinuePromptOptions): BuiltContinuePromptResult {
  const manifest = getModelManifest(opts.modelId);
  const ctxLen = opts.contextLength ?? manifest.contextLength;
  const requestedMaxNew = Math.max(1, Math.floor(opts.maxNewTokens));

  const base = buildPrompt({
    ...opts,
    maxNewTokens: Math.min(requestedMaxNew, Math.max(32, Math.floor(ctxLen / 3))),
  });

  // Neutralize any stray control tokens inside the partial prefix so it cannot terminate early
  const rawSeed = opts.existingRawContent || opts.existingAnswer || '';
  const sanitizedSeed = neutralizeTemplateMarkers(rawSeed, manifest.eosToken).text;

  // Strip assistantOpeningPrefix if buildPrompt already appended it and sanitizedSeed also starts with it
  let seedToAppend = sanitizedSeed;
  if (
    base.assistantOpeningPrefix &&
    seedToAppend.startsWith(base.assistantOpeningPrefix)
  ) {
    seedToAppend = seedToAppend.slice(base.assistantOpeningPrefix.length);
  } else if (
    !manifest.supportsChatML &&
    opts.boris2PromptMode !== 'completion' &&
    seedToAppend.length > 0 &&
    !seedToAppend.startsWith(' ') &&
    !seedToAppend.startsWith('\n')
  ) {
    // In Q&A mode base serialized ends with "Assistant:"
    seedToAppend = ` ${seedToAppend}`;
  }

  let serialized = base.serialized + seedToAppend;
  let promptTokens = opts.countTokens(serialized);
  const hardPromptLimit = Math.max(16, ctxLen - 16);

  if (promptTokens > hardPromptLimit) {
    // Keep as much trailing assistant context as fits after the base user prompt
    const baseTokens = opts.countTokens(base.serialized);
    const maxSeedBudget = Math.max(1, hardPromptLimit - baseTokens);
    if (opts.encode && opts.decode) {
      const seedIds = opts.encode(seedToAppend);
      const sliced = seedIds.slice(-maxSeedBudget);
      seedToAppend = opts.decode(sliced);
      serialized = base.serialized + seedToAppend;
      promptTokens = opts.countTokens(serialized);
    } else {
      const ratio = maxSeedBudget / Math.max(1, promptTokens - baseTokens);
      const keepChars = Math.max(16, Math.floor(seedToAppend.length * ratio));
      seedToAppend = seedToAppend.slice(-keepChars);
      serialized = base.serialized + seedToAppend;
      promptTokens = opts.countTokens(serialized);
    }
  }

  const effectiveMaxNewTokens = Math.max(1, Math.min(requestedMaxNew, ctxLen - promptTokens));

  return {
    serialized,
    stopStrings: base.stopStrings,
    promptTokens,
    effectiveMaxNewTokens,
    existingPrefixUsed: seedToAppend,
  };
}
