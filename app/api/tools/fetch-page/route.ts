import { NextResponse } from 'next/server';
import { isDisallowedHost, isReadableContentType } from '../../../../lib/tools/ssrf-guard';

const MAX_BYTES = 2 * 1024 * 1024;
const PAGE_WORDS = 1500;
const MAX_REDIRECTS = 5;

function decodeHtml(str: string): string {
  return str
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&nbsp;/g, ' ')
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => String.fromCodePoint(parseInt(hex, 16)))
    .replace(/&#(\d+);/g, (_, dec) => String.fromCodePoint(parseInt(dec, 10)));
}

export async function POST(req: Request) {
  try {
    const body = (await req.json()) as { url?: unknown; page?: unknown };
    const rawUrl = typeof body.url === 'string' ? body.url.trim() : '';
    if (!/^https?:\/\//i.test(rawUrl)) {
      return NextResponse.json({
        result: 'Error: the URL must start with http:// or https://',
      });
    }

    let currentUrl: URL;
    try {
      currentUrl = new URL(rawUrl);
    } catch {
      return NextResponse.json({ result: 'Error: invalid URL' });
    }

    let resp: Response | null = null;
    for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
      if (isDisallowedHost(currentUrl.hostname)) {
        return NextResponse.json({ result: 'Error: private or local network URLs are blocked' });
      }
      resp = await fetch(currentUrl.toString(), {
        headers: {
          'User-Agent': 'Mozilla/5.0 (compatible; NullAI/1.0)',
          Accept: 'text/html, text/plain, application/json;q=0.8',
        },
        redirect: 'manual',
        signal: AbortSignal.timeout(12_000),
      });

      if (resp.status >= 300 && resp.status < 400) {
        const location = resp.headers.get('location');
        await resp.body?.cancel().catch(() => {});
        if (!location || hop === MAX_REDIRECTS) {
          return NextResponse.json({
            result: 'Error: could not read the page (too many or invalid redirects)',
          });
        }
        let nextUrl: URL;
        try {
          nextUrl = new URL(location, currentUrl);
        } catch {
          return NextResponse.json({ result: 'Error: invalid redirect URL' });
        }
        if (nextUrl.protocol !== 'http:' && nextUrl.protocol !== 'https:') {
          return NextResponse.json({ result: 'Error: unsupported redirect protocol' });
        }
        currentUrl = nextUrl;
        continue;
      }
      break;
    }

    if (!resp) {
      return NextResponse.json({ result: 'Error: could not read the page' });
    }

    if (!resp.ok) {
      return NextResponse.json({
        result: `Error: could not read the page (HTTP ${resp.status})`,
      });
    }

    const contentType = resp.headers.get('content-type');
    if (!isReadableContentType(contentType)) {
      await resp.body?.cancel().catch(() => {});
      return NextResponse.json({
        result: `Error: unsupported content type (${contentType?.split(';')[0] ?? 'binary'})`,
      });
    }

    const reader = resp.body?.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    if (reader) {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          const take = Math.min(value.byteLength, MAX_BYTES - total);
          if (take > 0) {
            chunks.push(value.subarray(0, take));
            total += take;
          }
          if (total >= MAX_BYTES) {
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

    const pages = Math.max(1, Math.ceil(words.length / PAGE_WORDS));
    const parsedPage = Number.parseInt(String(body.page ?? '1'), 10);
    if (!Number.isFinite(parsedPage) || parsedPage < 1 || parsedPage > pages) {
      return NextResponse.json({
        result: `Error: page must be a number from 1 to ${pages}`,
      });
    }
    const start = (parsedPage - 1) * PAGE_WORDS;
    const text =
      words.slice(start, start + PAGE_WORDS).join(' ') + (parsedPage < pages ? ' ...' : '');
    const payload = {
      url: currentUrl.toString(),
      title,
      ...(pages > 1 ? { page: parsedPage, pages } : {}),
      text,
    };
    return NextResponse.json({ result: JSON.stringify(payload) });
  } catch (err) {
    return NextResponse.json({
      result: `Error: could not read the page (${err instanceof Error ? err.name : 'Error'})`,
    });
  }
}
