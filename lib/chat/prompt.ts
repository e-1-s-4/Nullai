import { BORIS2_THINK_MANIFEST } from '../model/manifest';

export interface ChatTurnMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface HistoryTurnInput {
  role: 'user' | 'assistant';
  /** For user turns, raw user prompt; for assistant turns, final answer text (not reasoning). */
  text: string;
}

export interface BuildPromptOptions {
  currentUserMessage: string;
  historyOnActiveBranch: HistoryTurnInput[];
  systemPrompt?: string;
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
  promptTokens: number;
  effectiveMaxNewTokens: number;
  droppedHistoryMessages: number;
  currentMessageTruncated: boolean;
  templateMarkersNeutralized: boolean;
}

const MARKER_RE = /<\|(im_start|im_end|endoftext)\|>/g;

export function containsTemplateMarkers(text: string): boolean {
  MARKER_RE.lastIndex = 0;
  return MARKER_RE.test(text);
}

/**
 * Neutralize plain-text ChatML markers so user text or replayed turns cannot
 * break role boundaries or inject fake <|im_end|> stop triggers.
 */
export function neutralizeTemplateMarkers(text: string): {
  text: string;
  neutralized: boolean;
} {
  let neutralized = false;
  const out = text.replace(MARKER_RE, (_m, inner: string) => {
    neutralized = true;
    return `<|\u200B${inner}|>`;
  });
  return { text: out, neutralized };
}

/**
 * Exact ChatML serialization matching tokenizer_config.json:
 * {% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] | trim }}<|im_end|>\n{% endfor %}
 * {% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}
 */
export function serializeChatML(
  messages: ChatTurnMessage[],
  addGenerationPrompt = true
): string {
  let out = '';
  for (const m of messages) {
    out += `<|im_start|>${m.role}\n${m.content.trim()}<|im_end|>\n`;
  }
  if (addGenerationPrompt) {
    out += '<|im_start|>assistant\n';
  }
  return out;
}

export function buildPrompt(opts: BuildPromptOptions): BuiltPromptResult {
  const ctxLen = opts.contextLength ?? BORIS2_THINK_MANIFEST.contextLength;
  const requestedMaxNew = Math.max(1, Math.floor(opts.maxNewTokens));
  let templateMarkersNeutralized = false;

  const cleanSystem = opts.systemPrompt?.trim() ?? '';
  let sysMsg: ChatTurnMessage | null = cleanSystem
    ? (() => {
        const res = neutralizeTemplateMarkers(cleanSystem);
        if (res.neutralized) templateMarkersNeutralized = true;
        return { role: 'system', content: res.text };
      })()
    : null;

  const userNeutral = neutralizeTemplateMarkers(opts.currentUserMessage.trim());
  if (userNeutral.neutralized) templateMarkersNeutralized = true;
  let currentMsg: ChatTurnMessage = { role: 'user', content: userNeutral.text };

  const hardPromptLimit = Math.max(16, ctxLen - 16);
  if (sysMsg) {
    const sysReserveLimit = Math.max(16, Math.floor(hardPromptLimit * 0.5));
    const sysOnlyTokens = opts.countTokens(
      serializeChatML([sysMsg, { role: 'user', content: '' }], true)
    );
    if (sysOnlyTokens > sysReserveLimit) {
      if (opts.encode && opts.decode) {
        const overhead = opts.countTokens(
          serializeChatML([{ role: 'system', content: '' }, { role: 'user', content: '' }], true)
        );
        const allowedSys = Math.max(1, sysReserveLimit - overhead - 2);
        const sysIds = opts.encode(sysMsg.content);
        let loTok = 0;
        let hiTok = Math.min(sysIds.length, allowedSys);
        let bestSys = `${opts.decode(sysIds.slice(0, Math.min(8, hiTok))).trimEnd()}…`;
        while (loTok <= hiTok) {
          const midTok = (loTok + hiTok) >>> 1;
          const candText = `${opts.decode(sysIds.slice(0, midTok)).trimEnd()}…`;
          const t = opts.countTokens(
            serializeChatML([{ role: 'system', content: candText }, { role: 'user', content: '' }], true)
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
        let hi = sysMsg.content.length;
        let best = sysMsg.content.slice(0, 32);
        while (lo <= hi) {
          const mid = (lo + hi) >>> 1;
          const candidateSys = {
            role: 'system' as const,
            content: `${sysMsg.content.slice(0, mid)}…`,
          };
          const t = opts.countTokens(
            serializeChatML([candidateSys, { role: 'user', content: '' }], true)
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

  // Experimental multi-turn: disabled state ignores stored count
  const prevLimit = opts.multiTurnEnabled ? Math.max(0, Math.floor(opts.multiTurnCount)) : 0;
  const selectedRaw =
    prevLimit > 0 ? opts.historyOnActiveBranch.slice(-prevLimit) : [];

  const historyMsgs: ChatTurnMessage[] = selectedRaw.map((h) => {
    if (h.role === 'assistant') {
      const n = neutralizeTemplateMarkers(h.text.trim());
      if (n.neutralized) templateMarkersNeutralized = true;
      return {
        role: 'assistant',
        content: BORIS2_THINK_MANIFEST.promptFormat.priorAssistantTemplate(n.text),
      };
    }
    const n = neutralizeTemplateMarkers(h.text.trim());
    if (n.neutralized) templateMarkersNeutralized = true;
    return { role: 'user', content: n.text };
  });

  // Budget = contextLength - requestedMaxNew; drop oldest whole previous messages first
  const targetMaxPromptTokens = Math.max(1, ctxLen - requestedMaxNew);
  let droppedHistoryMessages = 0;

  while (historyMsgs.length > 0) {
    const candidate = [
      ...(sysMsg ? [sysMsg] : []),
      ...historyMsgs,
      currentMsg,
    ];
    const ser = serializeChatML(candidate, true);
    if (opts.countTokens(ser) <= targetMaxPromptTokens) {
      break;
    }
    historyMsgs.shift();
    droppedHistoryMessages++;
  }

  let currentMessageTruncated = false;
  let messages = [...(sysMsg ? [sysMsg] : []), ...historyMsgs, currentMsg];
  let serialized = serializeChatML(messages, true);
  let promptTokens = opts.countTokens(serialized);

  // If current question alone exceeds hardPromptLimit (even after dropping all history), truncate it
  if (promptTokens > hardPromptLimit) {
    currentMessageTruncated = true;
    if (opts.encode && opts.decode) {
      const overheadMsgs = [...(sysMsg ? [sysMsg] : []), { role: 'user' as const, content: '' }];
      const overheadTokens = opts.countTokens(serializeChatML(overheadMsgs, true));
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
          serializeChatML([...(sysMsg ? [sysMsg] : []), candMsg], true)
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
      // Character binary search fallback if encode/decode not supplied
      let lo = 1;
      let hi = currentMsg.content.length;
      let best = currentMsg.content.slice(0, 32);
      while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const candidateMsg = { role: 'user' as const, content: `${currentMsg.content.slice(0, mid)}…` };
        const t = opts.countTokens(serializeChatML([...(sysMsg ? [sysMsg] : []), candidateMsg], true));
        if (t <= hardPromptLimit) {
          best = candidateMsg.content;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
      currentMsg = { role: 'user', content: best };
    }
    messages = [...(sysMsg ? [sysMsg] : []), currentMsg];
    serialized = serializeChatML(messages, true);
    promptTokens = opts.countTokens(serialized);
  }

  const effectiveMaxNewTokens = Math.max(1, Math.min(requestedMaxNew, ctxLen - promptTokens));

  return {
    messages,
    serialized,
    promptTokens,
    effectiveMaxNewTokens,
    droppedHistoryMessages,
    currentMessageTruncated,
    templateMarkersNeutralized,
  };
}
