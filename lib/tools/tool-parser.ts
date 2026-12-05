import { CALC_TOOL_DEF, calculate } from './calculator';

export interface ToolDefinition {
  name: string;
  description: string;
  parameters: Record<string, string>;
}

export interface SearchResultItem {
  title: string;
  url: string;
  snippet: string;
}

export interface ToolStep {
  tool: string;
  status: 'pending' | 'done' | 'error';
  think?: string;
  query?: string;
  results?: SearchResultItem[] | null;
  expression?: string;
  arguments?: Record<string, unknown>;
  result?: string | null;
}

export interface ParsedToolCall {
  name: string;
  arguments: Record<string, unknown>;
}

export const SEARCH_TOOL_DEF: ToolDefinition = {
  name: 'web_search',
  description:
    'Search the web. Returns up to 3 results, each with a title, a URL and a short snippet.',
  parameters: { query: 'what to search for' },
};

export const FETCH_PAGE_TOOL_DEF: ToolDefinition = {
  name: 'read_web_page',
  description:
    'Read the text of a web page by URL. Long pages are split into numbered parts of about 1500 words.',
  parameters: {
    url: 'http:// or https:// address to read',
    page: 'optional 1-based page number; omit or use 1 first',
  },
};

export const CLOCK_TOOL_DEF: ToolDefinition = {
  name: 'current_time',
  description: 'Return the current date, time and day of the week.',
  parameters: {
    timezone: 'optional IANA time zone like Europe/Paris or America/New_York; defaults to UTC',
  },
};

export const WEATHER_TOOL_DEF: ToolDefinition = {
  name: 'get_weather',
  description: 'Look up the current weather and short forecast for a city or place.',
  parameters: { location: 'city name, e.g. London or Tokyo, Japan' },
};

export interface EnabledToolsFlags {
  search: boolean;
  calculator: boolean;
  webPage: boolean;
  clock: boolean;
  weather: boolean;
}

export function getEnabledToolDefs(flags: EnabledToolsFlags): ToolDefinition[] {
  const defs: ToolDefinition[] = [];
  if (flags.search) defs.push(SEARCH_TOOL_DEF);
  if (flags.calculator) defs.push({ ...CALC_TOOL_DEF, parameters: { ...CALC_TOOL_DEF.parameters } });
  if (flags.webPage) defs.push(FETCH_PAGE_TOOL_DEF);
  if (flags.clock) defs.push(CLOCK_TOOL_DEF);
  if (flags.weather) defs.push(WEATHER_TOOL_DEF);
  return defs;
}

export function buildToolsSystemPrompt(tools: ToolDefinition[]): string {
  if (tools.length === 0) return '';
  const lines = [
    'You can use these tools:',
    ...tools.map((t) => JSON.stringify(t)),
    '',
    'To use one, write <tool_call>{"name": "<tool name>", "arguments": {...}}</tool_call> and stop. The result comes back in a tool message.',
  ];
  return lines.join('\n');
}

const FULL_CALL_RE = /<tool_call>\s*(\{[\s\S]*?\})\s*<\/tool_call>/g;
const OPEN_ONLY_CALL_RE = /<tool_call>\s*(\{[\s\S]*\})\s*$/;

export function withoutExtraThinking(text: string): string {
  const idx = text.indexOf('</think>');
  if (idx !== -1) return text.slice(idx + '</think>'.length).trimStart();
  return text;
}

export function extractThinkingBody(text: string): string {
  const start = text.indexOf('<think>');
  if (start === -1) return '';
  const after = text.slice(start + '<think>'.length);
  const end = after.indexOf('</think>');
  return (end === -1 ? after : after.slice(0, end)).trim();
}

/**
 * Parse <tool_call>...</tool_call> invocations outside <think>...</think>
 * (or tolerant trailing <tool_call>{...} when generation stopped on </tool_call>).
 */
export function parseToolCalls(rawReply: string): ParsedToolCall[] {
  const visible = rawReply.includes('<think>')
    ? rawReply.includes('</think>')
      ? rawReply.split('</think>').slice(1).join('</think>')
      : ''
    : rawReply;

  if (!visible.includes('<tool_call>')) return [];

  const calls: ParsedToolCall[] = [];
  FULL_CALL_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = FULL_CALL_RE.exec(visible)) !== null) {
    try {
      const obj = JSON.parse(match[1]) as { name?: unknown; arguments?: unknown };
      if (
        obj &&
        typeof obj === 'object' &&
        typeof obj.name === 'string' &&
        obj.arguments &&
        typeof obj.arguments === 'object' &&
        !Array.isArray(obj.arguments)
      ) {
        calls.push({
          name: obj.name,
          arguments: obj.arguments as Record<string, unknown>,
        });
      }
    } catch {
      // ignore malformed JSON call
    }
  }

  // Handle case where stop string '</tool_call>' truncated closing tag
  if (calls.length === 0) {
    const openMatch = OPEN_ONLY_CALL_RE.exec(visible);
    if (openMatch) {
      try {
        const obj = JSON.parse(openMatch[1]) as { name?: unknown; arguments?: unknown };
        if (
          obj &&
          typeof obj === 'object' &&
          typeof obj.name === 'string' &&
          obj.arguments &&
          typeof obj.arguments === 'object' &&
          !Array.isArray(obj.arguments)
        ) {
          calls.push({
            name: obj.name,
            arguments: obj.arguments as Record<string, unknown>,
          });
        }
      } catch {
        // ignore
      }
    }
  }

  return calls;
}

export function runCurrentTimeTool(timezone = 'UTC'): string {
  const tz = (timezone || 'UTC').trim() || 'UTC';
  try {
    const now = new Date();
    const fmt = new Intl.DateTimeFormat('en-CA', {
      timeZone: tz,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false,
    });
    const parts = Object.fromEntries(fmt.formatToParts(now).map((p) => [p.type, p.value]));
    const isoLocal = `${parts.year}-${parts.month}-${parts.day}T${parts.hour}:${parts.minute}:${parts.second}`;
    const weekday = new Intl.DateTimeFormat('en-US', { timeZone: tz, weekday: 'long' }).format(
      now
    );
    return JSON.stringify({ timezone: tz, datetime: isoLocal, weekday });
  } catch {
    return `Error: unknown time zone '${tz}'`;
  }
}

export function formatSearchResultsText(results: SearchResultItem[], maxResults = 3): string {
  if (!results || results.length === 0) return 'No results found.';
  return results
    .slice(0, maxResults)
    .map((r, i) => `[${i + 1}] ${r.title.trim()}\n${r.url.trim()}\n${r.snippet.trim()}`)
    .join('\n\n');
}

export function runLocalCalculatorTool(expression: string): string {
  return calculate(expression);
}
