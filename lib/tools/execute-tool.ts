import {
  formatSearchResultsText,
  runCurrentTimeTool,
  runLocalCalculatorTool,
  type SearchResultItem,
  type ToolDefinition,
  type ToolStep,
} from './tool-parser';

export const EMPTY_THINK_PREFIX = '<think>\n\n</think>\n\n';
export const MAX_TOOL_SEARCHES = 10;
export const MAX_TOOL_CALCS = 6;
export const MAX_OTHER_TOOL_CALLS = 10;

export interface ToolExecutionOutcome {
  modelText: string;
  step: ToolStep;
}

export async function executeToolCall(
  name: string,
  args: Record<string, unknown>,
  enabledTools: ToolDefinition[],
  thinkBody = '',
  signal?: AbortSignal
): Promise<ToolExecutionOutcome> {
  const isEnabled = enabledTools.some((t) => t.name === name);

  if (!isEnabled) {
    const names = enabledTools.map((t) => t.name).join(', ') || 'none';
    const result = `Error: no tool named "${name}". Available tools: ${names}.`;
    return {
      modelText: result,
      step: {
        tool: name,
        status: 'error',
        think: thinkBody,
        arguments: args,
        result,
      },
    };
  }

  if (name === 'calculator') {
    const expression = String(args.expression ?? '');
    const result = runLocalCalculatorTool(expression);
    return {
      modelText: result,
      step: {
        tool: 'calculator',
        status: result.startsWith('Error:') ? 'error' : 'done',
        think: thinkBody,
        expression,
        result,
      },
    };
  }

  if (name === 'current_time') {
    const timezone = typeof args.timezone === 'string' ? args.timezone : 'UTC';
    const result = runCurrentTimeTool(timezone);
    return {
      modelText: result,
      step: {
        tool: 'current_time',
        status: result.startsWith('Error:') ? 'error' : 'done',
        think: thinkBody,
        arguments: args,
        result,
      },
    };
  }

  if (name === 'web_search') {
    const query = String(args.query ?? '').trim();
    if (!query) {
      return {
        modelText: 'Error: missing search query',
        step: {
          tool: 'search',
          status: 'error',
          think: thinkBody,
          query: '',
          results: [],
        },
      };
    }
    if (signal?.aborted) {
      return {
        modelText: 'Cancelled.',
        step: {
          tool: 'search',
          status: 'error',
          think: thinkBody,
          query,
          results: [],
          result: 'Cancelled',
        },
      };
    }
    try {
      const resp = await fetch('/api/tools/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, maxResults: 3 }),
        signal,
      });
      if (!resp.ok) {
        return {
          modelText: `Error: search failed (HTTP ${resp.status})`,
          step: {
            tool: 'search',
            status: 'error',
            think: thinkBody,
            query,
            results: [],
          },
        };
      }
      const data = (await resp.json()) as { results?: SearchResultItem[]; error?: string };
      const results = Array.isArray(data.results) ? data.results : [];
      return {
        modelText: formatSearchResultsText(results, 3),
        step: {
          tool: 'search',
          status: 'done',
          think: thinkBody,
          query,
          results,
        },
      };
    } catch (err) {
      const aborted = signal?.aborted || (err instanceof Error && err.name === 'AbortError');
      return {
        modelText: aborted ? 'Cancelled.' : 'No results found.',
        step: {
          tool: 'search',
          status: 'error',
          think: thinkBody,
          query,
          results: [],
          ...(aborted ? { result: 'Cancelled' } : {}),
        },
      };
    }
  }

  if (name === 'read_web_page') {
    const url = String(args.url ?? '').trim();
    const page = String(args.page ?? '1');
    if (signal?.aborted) {
      return {
        modelText: 'Cancelled.',
        step: {
          tool: 'read_web_page',
          status: 'error',
          think: thinkBody,
          arguments: { url, page },
          result: 'Cancelled',
        },
      };
    }
    try {
      const resp = await fetch('/api/tools/fetch-page', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, page }),
        signal,
      });
      if (!resp.ok) {
        const result = `Error: could not read the page (HTTP ${resp.status})`;
        return {
          modelText: result,
          step: {
            tool: 'read_web_page',
            status: 'error',
            think: thinkBody,
            arguments: { url, page },
            result,
          },
        };
      }
      const data = (await resp.json()) as { result?: string };
      const result = data.result ?? 'Error: could not read the page';
      return {
        modelText: result,
        step: {
          tool: 'read_web_page',
          status: result.startsWith('Error:') ? 'error' : 'done',
          think: thinkBody,
          arguments: { url, page },
          result,
        },
      };
    } catch (err) {
      const aborted = signal?.aborted || (err instanceof Error && err.name === 'AbortError');
      const result = aborted
        ? 'Cancelled.'
        : `Error: could not read the page (${err instanceof Error ? err.message : 'NetworkError'})`;
      return {
        modelText: result,
        step: {
          tool: 'read_web_page',
          status: 'error',
          think: thinkBody,
          arguments: { url, page },
          result,
        },
      };
    }
  }

  if (name === 'get_weather') {
    const location = String(args.location ?? '').trim();
    if (signal?.aborted) {
      return {
        modelText: 'Cancelled.',
        step: {
          tool: 'get_weather',
          status: 'error',
          think: thinkBody,
          arguments: { location },
          result: 'Cancelled',
        },
      };
    }
    try {
      const resp = await fetch('/api/tools/weather', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ location }),
        signal,
      });
      if (!resp.ok) {
        const result = `Error: no weather for '${location}' (HTTP ${resp.status})`;
        return {
          modelText: result,
          step: {
            tool: 'get_weather',
            status: 'error',
            think: thinkBody,
            arguments: { location },
            result,
          },
        };
      }
      const data = (await resp.json()) as { result?: string };
      const result = data.result ?? `Error: no weather for '${location}'`;
      return {
        modelText: result,
        step: {
          tool: 'get_weather',
          status: result.startsWith('Error:') ? 'error' : 'done',
          think: thinkBody,
          arguments: { location },
          result,
        },
      };
    } catch (err) {
      const aborted = signal?.aborted || (err instanceof Error && err.name === 'AbortError');
      const result = aborted
        ? 'Cancelled.'
        : `Error: no weather for '${location}' (${err instanceof Error ? err.message : 'NetworkError'})`;
      return {
        modelText: result,
        step: {
          tool: 'get_weather',
          status: 'error',
          think: thinkBody,
          arguments: { location },
          result,
        },
      };
    }
  }

  const fallback = `Error: unsupported tool "${name}".`;
  return {
    modelText: fallback,
    step: {
      tool: name,
      status: 'error',
      think: thinkBody,
      arguments: args,
      result: fallback,
    },
  };
}
