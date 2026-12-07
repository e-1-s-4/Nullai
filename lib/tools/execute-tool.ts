import { isDisallowedHost, isReadableContentType } from './ssrf-guard';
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

const MAX_PAGE_BYTES = 2 * 1024 * 1024;
const PAGE_WORDS = 1500;

const WMO_CODES: Record<number, string> = {
  0: 'Clear sky',
  1: 'Mainly clear',
  2: 'Partly cloudy',
  3: 'Overcast',
  45: 'Fog',
  48: 'Depositing rime fog',
  51: 'Light drizzle',
  53: 'Moderate drizzle',
  55: 'Dense drizzle',
  56: 'Light freezing drizzle',
  57: 'Dense freezing drizzle',
  61: 'Slight rain',
  63: 'Moderate rain',
  65: 'Heavy rain',
  66: 'Light freezing rain',
  67: 'Heavy freezing rain',
  71: 'Slight snow',
  73: 'Moderate snow',
  75: 'Heavy snow',
  77: 'Snow grains',
  80: 'Slight rain showers',
  81: 'Moderate rain showers',
  82: 'Violent rain showers',
  85: 'Slight snow showers',
  86: 'Heavy snow showers',
  95: 'Thunderstorm',
  96: 'Thunderstorm with slight hail',
  99: 'Thunderstorm with heavy hail',
};

export interface ToolExecutionOutcome {
  modelText: string;
  step: ToolStep;
}

function withTimeoutSignal(signal: AbortSignal | undefined, ms: number): {
  signal: AbortSignal;
  cleanup: () => void;
} {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(new Error('Timeout')), ms);
  const onAbort = () => controller.abort(signal?.reason);
  if (signal) {
    if (signal.aborted) {
      controller.abort(signal.reason);
    } else {
      signal.addEventListener('abort', onAbort, { once: true });
    }
  }
  return {
    signal: controller.signal,
    cleanup: () => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
    },
  };
}

function decodeHtml(str: string): string {
  return str
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&nbsp;/g, ' ')
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => String.fromCodePoint(parseInt(hex, 16)))
    .replace(/&#(\d+);/g, (_, dec) => String.fromCodePoint(parseInt(dec, 10)))
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function clipWords(text: string, maxWords: number): string {
  const words = text.replace(/\s+/g, ' ').trim().split(' ').filter(Boolean);
  if (words.length <= maxWords) return words.join(' ');
  return `${words.slice(0, maxWords).join(' ')} ...`;
}

function paginateWords(words: string[], rawPage: string, url: string, title: string): string {
  const pages = Math.max(1, Math.ceil(words.length / PAGE_WORDS));
  const parsedPage = Number.parseInt(rawPage || '1', 10);
  if (!Number.isFinite(parsedPage) || parsedPage < 1 || parsedPage > pages) {
    return `Error: page must be a number from 1 to ${pages}`;
  }
  const start = (parsedPage - 1) * PAGE_WORDS;
  const text =
    words.slice(start, start + PAGE_WORDS).join(' ') + (parsedPage < pages ? ' ...' : '');
  return JSON.stringify({
    url,
    title,
    ...(pages > 1 ? { page: parsedPage, pages } : {}),
    text,
  });
}

async function searchStaticBrowser(query: string, signal: AbortSignal): Promise<SearchResultItem[]> {
  const wikiUrl = `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(
    query
  )}&srlimit=3&format=json&origin=*`;
  const ddgUrl = `https://api.duckduckgo.com/?q=${encodeURIComponent(
    query
  )}&format=json&no_html=1&skip_disambig=1`;

  const [ddgRes, wikiRes] = await Promise.allSettled([
    fetch(ddgUrl, { signal }).then(async (r) => (r.ok ? r.json() : null)),
    fetch(wikiUrl, { signal }).then(async (r) => (r.ok ? r.json() : null)),
  ]);

  const items: SearchResultItem[] = [];
  const seenUrls = new Set<string>();

  if (ddgRes.status === 'fulfilled' && ddgRes.value) {
    const ddg = ddgRes.value as {
      Heading?: string;
      AbstractText?: string;
      AbstractURL?: string;
      RelatedTopics?: Array<{ Text?: string; FirstURL?: string }>;
    };
    if (ddg.AbstractText && ddg.AbstractURL && /^https?:\/\//i.test(ddg.AbstractURL)) {
      seenUrls.add(ddg.AbstractURL);
      items.push({
        title: clipWords(ddg.Heading || query, 12),
        url: ddg.AbstractURL,
        snippet: clipWords(ddg.AbstractText, 120),
      });
    }
    for (const topic of ddg.RelatedTopics ?? []) {
      if (items.length >= 3) break;
      if (
        topic.FirstURL &&
        topic.Text &&
        /^https?:\/\//i.test(topic.FirstURL) &&
        !seenUrls.has(topic.FirstURL)
      ) {
        seenUrls.add(topic.FirstURL);
        items.push({
          title: clipWords(topic.Text.split(' - ')[0] || 'Result', 12),
          url: topic.FirstURL,
          snippet: clipWords(topic.Text, 120),
        });
      }
    }
  }

  if (wikiRes.status === 'fulfilled' && wikiRes.value) {
    const wiki = wikiRes.value as {
      query?: { search?: Array<{ title: string; snippet: string }> };
    };
    for (const row of wiki.query?.search ?? []) {
      if (items.length >= 3) break;
      const url = `https://en.wikipedia.org/wiki/${encodeURIComponent(row.title.replace(/\s+/g, '_'))}`;
      if (seenUrls.has(url)) continue;
      seenUrls.add(url);
      items.push({
        title: clipWords(row.title, 12),
        url,
        snippet: clipWords(decodeHtml(row.snippet || row.title), 120),
      });
    }
  }

  return items.slice(0, 3);
}

async function readPageStaticBrowser(
  rawUrl: string,
  rawPage: string,
  signal: AbortSignal
): Promise<string> {
  if (!/^https?:\/\//i.test(rawUrl)) {
    return 'Error: the URL must start with http:// or https://';
  }
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return 'Error: invalid URL';
  }
  if (isDisallowedHost(parsed.hostname)) {
    return 'Error: private or local network URLs are blocked';
  }

  // Wikipedia articles have a CORS-enabled plaintext extract API
  if (/^(?:[a-z]+\.)?wikipedia\.org$/i.test(parsed.hostname) && parsed.pathname.startsWith('/wiki/')) {
    const lang = parsed.hostname.split('.')[0] || 'en';
    const pageTitle = decodeURIComponent(parsed.pathname.slice('/wiki/'.length)).replace(/_/g, ' ');
    if (pageTitle) {
      const apiUrl = `https://${lang}.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&titles=${encodeURIComponent(
        pageTitle
      )}&format=json&origin=*`;
      const resp = await fetch(apiUrl, { signal });
      if (resp.ok) {
        const json = (await resp.json()) as {
          query?: { pages?: Record<string, { title?: string; extract?: string }> };
        };
        const firstPage = Object.values(json.query?.pages ?? {})[0];
        if (firstPage?.extract && firstPage.extract.trim().length > 0) {
          const words = firstPage.extract.split(/\s+/).filter(Boolean);
          return paginateWords(words, rawPage, parsed.toString(), firstPage.title || pageTitle);
        }
      }
    }
  }

  const resp = await fetch(parsed.toString(), {
    headers: {
      Accept: 'text/html, text/plain, application/json;q=0.8',
    },
    signal,
  });

  if (!resp.ok) {
    return `Error: could not read the page (HTTP ${resp.status})`;
  }

  if (resp.url) {
    try {
      const finalUrl = new URL(resp.url);
      if (isDisallowedHost(finalUrl.hostname)) {
        return 'Error: private or local network URLs are blocked';
      }
      parsed = finalUrl;
    } catch {
      // ignore invalid response URL metadata
    }
  }

  const contentType = resp.headers.get('content-type');
  if (!isReadableContentType(contentType)) {
    await resp.body?.cancel().catch(() => {});
    return `Error: unsupported content type (${contentType?.split(';')[0] ?? 'binary'})`;
  }

  const reader = resp.body?.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  if (reader) {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        const take = Math.min(value.byteLength, MAX_PAGE_BYTES - total);
        if (take > 0) {
          chunks.push(value.subarray(0, take));
          total += take;
        }
        if (total >= MAX_PAGE_BYTES) {
          await reader.cancel().catch(() => {});
          break;
        }
      }
    }
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  const raw = new TextDecoder('utf-8', { fatal: false }).decode(merged);
  const titleMatch = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(raw);
  const title = titleMatch ? decodeHtml(titleMatch[1].trim()) : '';
  const stripped = raw
    .replace(/<(script|style|noscript|svg|head)\b[^>]*>[\s\S]*?<\/\1>/gi, ' ')
    .replace(/<[^>]+>/g, ' ');
  const words = decodeHtml(stripped).split(/\s+/).filter(Boolean);
  return paginateWords(words, rawPage, parsed.toString(), title);
}

interface GeoResultHit {
  name: string;
  country?: string;
  admin1?: string;
  latitude: number;
  longitude: number;
}

async function queryGeocoding(query: string, signal: AbortSignal): Promise<{ ok: boolean; status: number; hit?: GeoResultHit }> {
  const resp = await fetch(
    `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(
      query
    )}&count=1&language=en&format=json`,
    { signal }
  );
  if (!resp.ok) {
    return { ok: false, status: resp.status };
  }
  const geo = (await resp.json()) as { results?: GeoResultHit[] };
  return { ok: true, status: resp.status, hit: geo.results?.[0] };
}

async function fetchWeatherStaticBrowser(location: string, signal: AbortSignal): Promise<string> {
  let geoLookup = await queryGeocoding(location, signal);
  if (!geoLookup.ok) {
    return `Error: no weather for '${location}' (HTTP ${geoLookup.status})`;
  }
  if (!geoLookup.hit && location.includes(',')) {
    const cityOnly = location.split(',')[0].trim();
    if (cityOnly && cityOnly !== location) {
      const fallback = await queryGeocoding(cityOnly, signal);
      if (fallback.ok && fallback.hit) {
        geoLookup = fallback;
      }
    }
  }
  const hit = geoLookup.hit;
  if (!hit) {
    return `Error: no weather for '${location}'`;
  }
  const fcResp = await fetch(
    `https://api.open-meteo.com/v1/forecast?latitude=${hit.latitude}&longitude=${hit.longitude}&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code&daily=temperature_2m_min,temperature_2m_max,weather_code&timezone=auto&forecast_days=3`,
    { signal }
  );
  if (!fcResp.ok) {
    return `Error: no weather for '${location}' (HTTP ${fcResp.status})`;
  }
  const fc = (await fcResp.json()) as {
    current?: {
      temperature_2m: number;
      apparent_temperature: number;
      relative_humidity_2m: number;
      wind_speed_10m: number;
      weather_code: number;
    };
    daily?: {
      time: string[];
      temperature_2m_min: number[];
      temperature_2m_max: number[];
      weather_code: number[];
    };
  };
  const cur = fc.current;
  if (!cur) {
    return `Error: no weather for '${location}'`;
  }
  const place = [hit.name, hit.admin1, hit.country].filter(Boolean).join(', ');
  const days = (fc.daily?.time ?? []).slice(0, 3).map((d, i) => ({
    date: d,
    min_c: String(Math.round(fc.daily?.temperature_2m_min[i] ?? 0)),
    max_c: String(Math.round(fc.daily?.temperature_2m_max[i] ?? 0)),
    conditions: WMO_CODES[fc.daily?.weather_code[i] ?? 0] ?? 'Unknown',
  }));
  return JSON.stringify({
    location: place || location,
    temperature_c: String(Math.round(cur.temperature_2m)),
    feels_like_c: String(Math.round(cur.apparent_temperature)),
    conditions: WMO_CODES[cur.weather_code] ?? 'Unknown',
    humidity: String(Math.round(cur.relative_humidity_2m)),
    wind_kmph: String(Math.round(cur.wind_speed_10m)),
    forecast: days,
  });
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
    const { signal: combinedSignal, cleanup } = withTimeoutSignal(signal, 10_000);
    try {
      const results = await searchStaticBrowser(query, combinedSignal);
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
    } finally {
      cleanup();
    }
  }

  if (name === 'read_web_page') {
    const url = String(args.url ?? '').trim();
    const page = String(args.page ?? '1').trim() || '1';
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
    const { signal: combinedSignal, cleanup } = withTimeoutSignal(signal, 12_000);
    try {
      const result = await readPageStaticBrowser(url, page, combinedSignal);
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
        : err instanceof TypeError
          ? 'Error: could not read the page directly in browser (remote site blocked cross-origin requests)'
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
    } finally {
      cleanup();
    }
  }

  if (name === 'get_weather') {
    const location = String(args.location ?? '').trim();
    if (!location) {
      const result = 'Error: missing location';
      return {
        modelText: result,
        step: {
          tool: 'get_weather',
          status: 'error',
          think: thinkBody,
          arguments: { location: '' },
          result,
        },
      };
    }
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
    const { signal: combinedSignal, cleanup } = withTimeoutSignal(signal, 10_000);
    try {
      const result = await fetchWeatherStaticBrowser(location, combinedSignal);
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
    } finally {
      cleanup();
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
