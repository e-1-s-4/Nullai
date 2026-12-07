/**
 * Tolerant streaming parser for thinking & tool-call outputs across all Null AI models:
 *   <think>\n...\n</think>\n\nFinal answer: ...
 *
 * Also suppresses raw <tool_call>...</tool_call> markup from visible streaming answers
 * (porting KLM-1.6-Chat's live tag holdback & pending tool detection) and keeps
 * chunk-boundary invariance (splitting at any byte/char index gives identical final output).
 */

import { detectPendingToolCallHint, type PendingToolHint } from '../tools/tool-parser';

export type { PendingToolHint };

export type StreamPhase = 'waiting' | 'thinking' | 'answer' | 'done';

export interface ParsedThinkOutput {
  phase: StreamPhase;
  thinking: string;
  answer: string;
  raw: string;
  hasThinkingBlock: boolean;
  isEmptyThinking: boolean;
  usedFallbackRaw: boolean;
  pendingToolCall?: PendingToolHint | null;
}

const OPEN_TAG = '<think>';
const CLOSE_TAG = '</think>';
const TOOL_OPEN_TAG = '<tool_call>';
const FINAL_PREFIX_RE = /^\s*(?:Final\s+answer\s*:\s*)/i;

/**
 * Strip raw <tool_call> markup from visible answer text, holding back partial
 * `<tool_call>` prefixes while actively streaming so raw tags never flash.
 */
function sanitizeVisibleToolMarkup(
  text: string,
  finalized: boolean
): { visible: string; pendingToolCall: PendingToolHint | null } {
  const callIdx = text.indexOf(TOOL_OPEN_TAG);
  if (callIdx !== -1) {
    const visible = text.slice(0, callIdx).trimEnd();
    const pendingToolCall = !finalized ? detectPendingToolCallHint(text.slice(callIdx)) : null;
    return { visible, pendingToolCall };
  }

  if (!finalized) {
    const lt = text.lastIndexOf('<');
    if (lt !== -1 && TOOL_OPEN_TAG.startsWith(text.slice(lt))) {
      return { visible: text.slice(0, lt).trimEnd(), pendingToolCall: null };
    }
  }
  return { visible: text, pendingToolCall: null };
}

/**
 * Compute what history/persistence should keep if a reply was stopped/aborted:
 * empty string if stopped inside unclosed `<think>`, otherwise everything up to `<tool_call>`.
 */
export function keptPartial(raw: string): string {
  const openIdx = raw.indexOf(OPEN_TAG);
  if (openIdx !== -1 && raw.indexOf(CLOSE_TAG, openIdx + OPEN_TAG.length) === -1) {
    return '';
  }
  const callIdx = raw.indexOf(TOOL_OPEN_TAG);
  return callIdx === -1 ? raw : raw.slice(0, callIdx);
}

export function parseThinkOutput(raw: string, finalized: boolean): ParsedThinkOutput {
  const cleaned = raw;
  const openIdx = cleaned.indexOf(OPEN_TAG);

  if (openIdx === -1) {
    // Wait briefly for "<think>" prefix if still streaming and prefix could match
    const trimmedStart = cleaned.trimStart();
    if (!finalized && trimmedStart.length < OPEN_TAG.length && OPEN_TAG.startsWith(trimmedStart)) {
      return {
        phase: 'waiting',
        thinking: '',
        answer: '',
        raw: cleaned,
        hasThinkingBlock: false,
        isEmptyThinking: false,
        usedFallbackRaw: false,
        pendingToolCall: null,
      };
    }

    // No <think> tag at all
    const trimmedLeading = cleaned.trimStart();
    if (FINAL_PREFIX_RE.test(trimmedLeading)) {
      const strippedPrefix = trimmedLeading.replace(FINAL_PREFIX_RE, '');
      const sanitized = sanitizeVisibleToolMarkup(strippedPrefix, finalized);
      return {
        phase: finalized ? 'done' : 'answer',
        thinking: '',
        answer: sanitized.visible,
        raw: cleaned,
        hasThinkingBlock: false,
        isEmptyThinking: true,
        usedFallbackRaw: false,
        pendingToolCall: sanitized.pendingToolCall,
      };
    }

    // Check if still forming "Final answer:" while streaming
    if (!finalized && 'Final answer:'.toLowerCase().startsWith(trimmedLeading.toLowerCase())) {
      return {
        phase: 'waiting',
        thinking: '',
        answer: '',
        raw: cleaned,
        hasThinkingBlock: false,
        isEmptyThinking: false,
        usedFallbackRaw: false,
        pendingToolCall: null,
      };
    }

    // Fallback: display raw text cleanly as answer (without exposing raw <tool_call>)
    const sanitized = sanitizeVisibleToolMarkup(cleaned.trim(), finalized);
    return {
      phase: finalized ? 'done' : cleaned.length > 0 ? 'answer' : 'waiting',
      thinking: '',
      answer: sanitized.visible,
      raw: cleaned,
      hasThinkingBlock: false,
      isEmptyThinking: true,
      usedFallbackRaw: sanitized.visible.trim().length > 0,
      pendingToolCall: sanitized.pendingToolCall,
    };
  }

  // Found <think>
  const afterOpenStart = openIdx + OPEN_TAG.length;
  const closeIdx = cleaned.indexOf(CLOSE_TAG, afterOpenStart);

  if (closeIdx === -1) {
    // Still inside <think> ... (or interrupted before </think>)
    // Hold back any partial trailing prefix of "</think>" while streaming
    let rawThinking = cleaned.slice(afterOpenStart);
    if (!finalized) {
      for (let len = Math.min(rawThinking.length, CLOSE_TAG.length - 1); len >= 1; len--) {
        if (CLOSE_TAG.startsWith(rawThinking.slice(rawThinking.length - len))) {
          rawThinking = rawThinking.slice(0, rawThinking.length - len);
          break;
        }
      }
    }
    const thinking = rawThinking.replace(/^\n/, '').trimEnd();
    return {
      phase: finalized ? 'done' : 'thinking',
      thinking,
      answer: '',
      raw: cleaned,
      hasThinkingBlock: true,
      isEmptyThinking: thinking.trim().length === 0,
      usedFallbackRaw: false,
      pendingToolCall: null,
    };
  }

  // Found both <think> and </think>
  const thinkingBody = cleaned.slice(afterOpenStart, closeIdx).replace(/^\n/, '').replace(/\n$/, '').trim();
  const isEmptyThinking = thinkingBody.length === 0;
  const afterClose = cleaned.slice(closeIdx + CLOSE_TAG.length);

  // Strip leading whitespace/newlines and optional "Final answer:"
  const afterCloseTrimmed = afterClose.replace(/^\s+/, '');
  let rawAnswer = '';
  const usedFallbackRaw = false;

  if (afterCloseTrimmed.length === 0) {
    rawAnswer = '';
  } else if (FINAL_PREFIX_RE.test(afterCloseTrimmed)) {
    rawAnswer = afterCloseTrimmed.replace(FINAL_PREFIX_RE, '');
  } else if (
    !finalized &&
    afterCloseTrimmed.length < 'Final answer:'.length &&
    'final answer:'.startsWith(afterCloseTrimmed.toLowerCase())
  ) {
    // Hold partial "Final answer:" while streaming
    rawAnswer = '';
  } else {
    rawAnswer = afterCloseTrimmed;
  }

  const sanitized = sanitizeVisibleToolMarkup(rawAnswer, finalized);

  return {
    phase: finalized
      ? 'done'
      : sanitized.visible.length > 0 || afterCloseTrimmed.length > 0
        ? 'answer'
        : 'thinking',
    thinking: thinkingBody,
    answer: sanitized.visible,
    raw: cleaned,
    hasThinkingBlock: true,
    isEmptyThinking,
    usedFallbackRaw,
    pendingToolCall: sanitized.pendingToolCall,
  };
}

export class ThinkingStreamParser {
  private buffer = '';
  private finalized = false;

  public push(chunk: string): ParsedThinkOutput {
    this.buffer += chunk;
    return parseThinkOutput(this.buffer, this.finalized);
  }

  public finalize(): ParsedThinkOutput {
    this.finalized = true;
    return parseThinkOutput(this.buffer, true);
  }

  public current(): ParsedThinkOutput {
    return parseThinkOutput(this.buffer, this.finalized);
  }
}

/**
 * Live & finalized parser for non-reasoning (plain / `/no_think` / continuation) streams:
 * strips any `<think>...</think>` prefix, holds back partial `<think>`, `Final answer:`,
 * and `<tool_call>` tags during streaming, and detects all pending tool hints.
 */
export function parsePlainStreamState(
  raw: string,
  finalized: boolean
): { visible: string; pendingToolCall: PendingToolHint | null } {
  const parsed = parseThinkOutput(raw, finalized);
  const candidate = parsed.answer || (parsed.usedFallbackRaw ? parsed.raw : '');
  const trimmed = finalized ? candidate.trim() : candidate;
  return {
    visible: trimmed,
    pendingToolCall: parsed.pendingToolCall ?? null,
  };
}

/**
 * Cleanly extract visible answer text when running with reasoning disabled
 * (or on non-reasoning models), removing any `<think>...</think>` prefix,
 * optional `Final answer:` lead-in, and trailing `<tool_call>` markup.
 */
export function finalizePlainAnswer(fullRoundRaw: string): string {
  return parsePlainStreamState(fullRoundRaw, true).visible;
}

