import { NextResponse } from 'next/server';

interface SearchResult {
  title: string;
  url: string;
  snippet: string;
}

const WORD_RE = /[A-Za-z0-9]+/g;

function clip(text: string, maxWords: number): string {
  const words = text.replace(/\s+/g, ' ').trim().split(' ').filter(Boolean);
  if (words.length <= maxWords) return words.join(' ');
  return `${words.slice(0, maxWords).join(' ')} ...`;
}

function focusSnippet(body: string, query: string, maxWords = 120): string {
  const words = body.replace(/\s+/g, ' ').trim().split(' ').filter(Boolean);
  if (words.length <= maxWords) return words.join(' ');
  const stems = new Set(
    (query.match(WORD_RE) ?? []).map((t) => t.toLowerCase().slice(0, 5))
  );
  const hits = words.map((w) =>
    (w.match(WORD_RE) ?? []).some((part) => stems.has(part.toLowerCase().slice(0, 5)))
  );
  let bestIdx = 0;
  let bestScore = -1;
  let winScore = 0;
  for (let i = 0; i < words.length; i++) {
    if (hits[i]) winScore++;
    if (i >= maxWords && hits[i - maxWords]) winScore--;
    const start = i - maxWords + 1;
    if (start >= 0 && winScore > bestScore) {
      bestScore = winScore;
      bestIdx = start;
    }
  }
  const prefix = bestIdx > 0 ? '... ' : '';
  const suffix = bestIdx + maxWords < words.length ? ' ...' : '';
  return `${prefix}${words.slice(bestIdx, bestIdx + maxWords).join(' ')}${suffix}`;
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

function normalizeDdgUrl(rawHref: string): string {
  try {
    if (rawHref.startsWith('//')) rawHref = `https:${rawHref}`;
    const u = new URL(rawHref, 'https://html.duckduckgo.com');
    const uddg = u.searchParams.get('uddg');
    if (uddg && /^https?:\/\//i.test(uddg)) return uddg;
    return u.toString();
  } catch {
    return rawHref;
  }
}

async function searchDuckDuckGoHtml(query: string, limit: number): Promise<SearchResult[]> {
  const resp = await fetch(`https://html.duckduckgo.com/html/?q=${encodeURIComponent(query)}`, {
    headers: {
      'User-Agent': 'Mozilla/5.0 (compatible; NullAI/1.0)',
      'Accept-Language': 'en-US,en;q=0.9',
    },
    signal: AbortSignal.timeout(10_000),
  });
  if (!resp.ok) throw new Error(`DDG HTML status ${resp.status}`);
  const html = await resp.text();
  const blocks = html.split(/class="result\s+results_links/g).slice(1);
  const results: SearchResult[] = [];
  for (const blk of blocks) {
    if (results.length >= limit) break;
    const titleMatch = /class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i.exec(blk);
    if (!titleMatch) continue;
    const url = normalizeDdgUrl(decodeHtml(titleMatch[1]));
    const title = decodeHtml(titleMatch[2]);
    const snipMatch =
      /class="result__snippet"[^>]*>([\s\S]*?)<\/(?:a|div|span)>/i.exec(blk) ||
      /class="result__snippet"[^>]*>([\s\S]*)/i.exec(blk);
    const snippet = snipMatch ? decodeHtml(snipMatch[1]) : '';
    if (title && url && /^https?:\/\//i.test(url)) {
      results.push({
        title: clip(title, 12),
        url,
        snippet: focusSnippet(snippet || title, query, 120),
      });
    }
  }
  return results;
}

async function searchDuckDuckGoLite(query: string, limit: number): Promise<SearchResult[]> {
  const resp = await fetch(`https://lite.duckduckgo.com/lite/?q=${encodeURIComponent(query)}`, {
    headers: {
      'User-Agent': 'Mozilla/5.0 (compatible; NullAI/1.0)',
      'Accept-Language': 'en-US,en;q=0.9',
    },
    signal: AbortSignal.timeout(10_000),
  });
  if (!resp.ok) throw new Error(`DDG Lite status ${resp.status}`);
  const html = await resp.text();
  const linkRe = /class=['"]result-link['"][^>]*href=['"]([^'"]+)['"][^>]*>([\s\S]*?)<\/a>/gi;
  const snipRe = /class=['"]result-snippet['"][^>]*>([\s\S]*?)<\/td>/gi;
  const links: Array<{ url: string; title: string }> = [];
  let lm: RegExpExecArray | null;
  while ((lm = linkRe.exec(html)) !== null && links.length < limit) {
    const url = normalizeDdgUrl(decodeHtml(lm[1]));
    const title = decodeHtml(lm[2]);
    if (title && /^https?:\/\//i.test(url)) {
      links.push({ url, title });
    }
  }
  const snippets: string[] = [];
  let sm: RegExpExecArray | null;
  while ((sm = snipRe.exec(html)) !== null && snippets.length < limit) {
    snippets.push(decodeHtml(sm[1]));
  }
  return links.map((l, idx) => ({
    title: clip(l.title, 12),
    url: l.url,
    snippet: focusSnippet(snippets[idx] || l.title, query, 120),
  }));
}

async function searchWikipediaFallback(query: string, limit: number): Promise<SearchResult[]> {
  const url = `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(
    query
  )}&srlimit=${limit}&format=json`;
  const resp = await fetch(url, {
    headers: { 'User-Agent': 'NullAI/1.0' },
    signal: AbortSignal.timeout(8_000),
  });
  if (!resp.ok) return [];
  const data = (await resp.json()) as {
    query?: { search?: Array<{ title: string; pageid: number; snippet: string }> };
  };
  const rows = data.query?.search ?? [];
  return rows.slice(0, limit).map((r) => ({
    title: clip(r.title, 12),
    url: `https://en.wikipedia.org/wiki/${encodeURIComponent(r.title.replace(/\s+/g, '_'))}`,
    snippet: focusSnippet(decodeHtml(r.snippet), query, 120),
  }));
}

export async function POST(req: Request) {
  try {
    const body = (await req.json()) as { query?: unknown; maxResults?: unknown };
    const query = typeof body.query === 'string' ? body.query.replace(/\s+/g, ' ').trim().slice(0, 400) : '';
    if (!query) {
      return NextResponse.json({ results: [], error: 'Missing query' }, { status: 400 });
    }
    const maxResults = Math.max(1, Math.min(5, Number(body.maxResults ?? 3) || 3));
    const backend = (process.env.KLM_SEARCH_BACKEND || 'ddg').toLowerCase();

    let results: SearchResult[] = [];

    if (backend === 'searxng' && process.env.SEARXNG_URL) {
      const base = process.env.SEARXNG_URL.replace(/\/+$/, '');
      const resp = await fetch(`${base}/search?q=${encodeURIComponent(query)}&format=json`, {
        signal: AbortSignal.timeout(12_000),
      });
      if (!resp.ok) throw new Error(`SearXNG status ${resp.status}`);
      const json = (await resp.json()) as {
        results?: Array<{ title?: string; url?: string; content?: string }>;
      };
      results = (json.results ?? [])
        .filter((r) => typeof r.url === 'string' && /^https?:\/\//i.test(r.url))
        .slice(0, maxResults)
        .map((r) => ({
          title: clip(r.title || 'Result', 12),
          url: r.url!,
          snippet: focusSnippet(r.content || '', query, 120),
        }));
    } else if (backend === 'brave' && process.env.BRAVE_API_KEY) {
      const resp = await fetch(
        `https://api.search.brave.com/res/v1/web/search?q=${encodeURIComponent(
          query
        )}&count=${maxResults}`,
        {
          headers: { 'X-Subscription-Token': process.env.BRAVE_API_KEY },
          signal: AbortSignal.timeout(12_000),
        }
      );
      if (!resp.ok) throw new Error(`Brave Search status ${resp.status}`);
      const json = (await resp.json()) as {
        web?: { results?: Array<{ title?: string; url?: string; description?: string }> };
      };
      results = (json.web?.results ?? [])
        .filter((r) => typeof r.url === 'string' && /^https?:\/\//i.test(r.url))
        .slice(0, maxResults)
        .map((r) => ({
          title: clip(r.title || 'Result', 12),
          url: r.url!,
          snippet: focusSnippet(r.description || '', query, 120),
        }));
    } else if (backend === 'tavily' && process.env.TAVILY_API_KEY) {
      const resp = await fetch('https://api.tavily.com/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          api_key: process.env.TAVILY_API_KEY,
          query,
          max_results: maxResults,
        }),
        signal: AbortSignal.timeout(15_000),
      });
      if (!resp.ok) throw new Error(`Tavily Search status ${resp.status}`);
      const json = (await resp.json()) as {
        results?: Array<{ title?: string; url?: string; content?: string }>;
      };
      results = (json.results ?? [])
        .filter((r) => typeof r.url === 'string' && /^https?:\/\//i.test(r.url))
        .slice(0, maxResults)
        .map((r) => ({
          title: clip(r.title || 'Result', 12),
          url: r.url!,
          snippet: focusSnippet(r.content || '', query, 120),
        }));
    } else {
      try {
        results = await searchDuckDuckGoHtml(query, maxResults);
      } catch {
        results = [];
      }
      if (results.length === 0) {
        results = await searchDuckDuckGoLite(query, maxResults).catch(() => []);
      }
      if (results.length === 0) {
        results = await searchWikipediaFallback(query, maxResults).catch(() => []);
      }
    }

    return NextResponse.json({ results });
  } catch (err) {
    return NextResponse.json(
      { results: [], error: err instanceof Error ? err.message : 'Search failed' },
      { status: 500 }
    );
  }
}
