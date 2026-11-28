/**
 * Tolerant streaming parser for Boris-2-Think output:
 *   <think>\n...\n</think>\n\nFinal answer: ...
 *
 * Designed so splitting the exact same raw output across ANY arbitrary chunk
 * boundaries produces identical final parsed state (verified by property tests).
 */

export type StreamPhase = 'waiting' | 'thinking' | 'answer' | 'done';

export interface ParsedThinkOutput {
  phase: StreamPhase;
  thinking: string;
  answer: string;
  raw: string;
  hasThinkingBlock: boolean;
  isEmptyThinking: boolean;
  usedFallbackRaw: boolean;
}

const OPEN_TAG = '<think>';
const CLOSE_TAG = '</think>';
const FINAL_PREFIX_RE = /^\s*(?:Final\s+answer\s*:\s*)/i;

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
      };
    }

    // No <think> tag at all
    const trimmedLeading = cleaned.trimStart();
    if (FINAL_PREFIX_RE.test(trimmedLeading)) {
      const answer = trimmedLeading.replace(FINAL_PREFIX_RE, '');
      return {
        phase: finalized ? 'done' : 'answer',
        thinking: '',
        answer,
        raw: cleaned,
        hasThinkingBlock: false,
        isEmptyThinking: true,
        usedFallbackRaw: false,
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
      };
    }

    // Fallback: display raw text cleanly as answer
    return {
      phase: finalized ? 'done' : cleaned.length > 0 ? 'answer' : 'waiting',
      thinking: '',
      answer: cleaned.trim(),
      raw: cleaned,
      hasThinkingBlock: false,
      isEmptyThinking: true,
      usedFallbackRaw: cleaned.trim().length > 0,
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
    };
  }

  // Found both <think> and </think>
  const thinkingBody = cleaned.slice(afterOpenStart, closeIdx).replace(/^\n/, '').replace(/\n$/, '').trim();
  const isEmptyThinking = thinkingBody.length === 0;
  const afterClose = cleaned.slice(closeIdx + CLOSE_TAG.length);

  // Strip leading whitespace/newlines and optional "Final answer:"
  const afterCloseTrimmed = afterClose.replace(/^\s+/, '');
  let answer = '';
  let usedFallbackRaw = false;

  if (afterCloseTrimmed.length === 0) {
    answer = '';
  } else if (FINAL_PREFIX_RE.test(afterCloseTrimmed)) {
    answer = afterCloseTrimmed.replace(FINAL_PREFIX_RE, '');
  } else if (
    !finalized &&
    afterCloseTrimmed.length < 'Final answer:'.length &&
    'final answer:'.startsWith(afterCloseTrimmed.toLowerCase())
  ) {
    // Hold partial "Final answer:" while streaming
    answer = '';
  } else {
    // Model omitted "Final answer:" after </think> — show remaining text gracefully
    answer = afterCloseTrimmed;
    usedFallbackRaw = false;
  }

  return {
    phase: finalized ? 'done' : answer.length > 0 || afterCloseTrimmed.length > 0 ? 'answer' : 'thinking',
    thinking: thinkingBody,
    answer,
    raw: cleaned,
    hasThinkingBlock: true,
    isEmptyThinking,
    usedFallbackRaw,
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
