import { NextResponse } from 'next/server';

const MAX_BYTES = 2 * 1024 * 1024;
const PAGE_WORDS = 1500;

function isDisallowedHost(hostname: string): boolean {
  const lower = hostname.toLowerCase().replace(/^\[|\]$/g, '');
  if (
    lower === 'localhost' ||
    lower.endsWith('.local') ||
    lower.endsWith('.internal') ||
    lower === '::1' ||
    lower === '::' ||
    lower === '0.0.0.0' ||
    lower.startsWith('fe80:') ||
    lower.startsWith('fc') ||
    lower.startsWith('fd') ||
    lower.startsWith('::ffff:127.') ||
    lower.startsWith('::ffff:10.') ||
    lower.startsWith('::ffff:192.168.') ||
    lower.startsWith('::ffff:169.254.')
  ) {
    return true;
  }
  const ipv4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(lower);
  if (ipv4) {
    const [a, b] = [Number(ipv4[1]), Number(ipv4[2])];
    if (
      a === 10 ||
      a === 127 ||
      a === 0 ||
      (a === 100 && b >= 64 && b <= 127) ||
      (a === 169 && b === 254) ||
      (a === 172 && b >= 16 && b <= 31) ||
      (a === 192 && b === 168)
    ) {
      return true;
    }
  }
  // Reject raw integer IP tricks (e.g. http://2130706433)
  if (/^\d+$/.test(lower) || /^0x[0-9a-f]+$/i.test(lower)) {
    return true;
  }
  return false;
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

    let parsed: URL;
    try {
      parsed = new URL(rawUrl);
    } catch {
      return NextResponse.json({ result: 'Error: invalid URL' });
    }

    if (isDisallowedHost(parsed.hostname)) {
      return NextResponse.json({ result: 'Error: private or local network URLs are blocked' });
    }

    const resp = await fetch(parsed.toString(), {
      headers: {
        'User-Agent': 'Mozilla/5.0 (compatible; NullAI/1.0)',
        Accept: 'text/html, text/plain, application/json;q=0.8',
      },
      redirect: 'follow',
      signal: AbortSignal.timeout(12_000),
    });

    if (resp.url) {
      try {
        const finalUrl = new URL(resp.url);
        if (isDisallowedHost(finalUrl.hostname)) {
          return NextResponse.json({
            result: 'Error: private or local network URLs are blocked',
          });
        }
      } catch {
        // ignore invalid resp.url
      }
    }

    if (!resp.ok) {
      return NextResponse.json({
        result: `Error: could not read the page (HTTP ${resp.status})`,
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
      url: rawUrl,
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
