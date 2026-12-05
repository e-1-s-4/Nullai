import MiniSearch from 'minisearch';
import type { ChatNode, Conversation } from './tree';

export interface SearchDocument {
  id: string;
  conversationId: string;
  conversationTitle: string;
  kind: 'title' | 'user' | 'assistant';
  text: string;
  updatedAt: number;
}

export interface SearchHit {
  id: string;
  conversationId: string;
  conversationTitle: string;
  kind: 'title' | 'user' | 'assistant';
  snippet: string;
  terms: string[];
  score: number;
}

export function buildSearchIndex(
  conversations: Conversation[],
  nodesById: Record<string, ChatNode>
): MiniSearch<SearchDocument> {
  const mini = new MiniSearch<SearchDocument>({
    fields: ['text'],
    storeFields: ['conversationId', 'conversationTitle', 'kind', 'text', 'updatedAt'],
    searchOptions: {
      prefix: true,
      fuzzy: 0.15,
    },
  });

  const convMap = new Map(conversations.map((c) => [c.id, c]));
  const docs: SearchDocument[] = [];

  for (const c of conversations) {
    docs.push({
      id: `title:${c.id}`,
      conversationId: c.id,
      conversationTitle: c.title,
      kind: 'title',
      text: c.title,
      updatedAt: c.updatedAt,
    });
  }

  for (const n of Object.values(nodesById)) {
    const conv = convMap.get(n.conversationId);
    if (!conv) continue;
    const primaryText = n.role === 'user' ? n.rawContent : n.answer || n.rawContent;
    const text =
      n.compareResult?.answer
        ? [primaryText, n.compareResult.answer].filter(Boolean).join('\n\n')
        : primaryText;
    if (!text.trim()) continue;
    docs.push({
      id: `node:${n.id}`,
      conversationId: conv.id,
      conversationTitle: conv.title,
      kind: n.role,
      text,
      updatedAt: conv.updatedAt,
    });
  }

  mini.addAll(docs);
  return mini;
}

export function makeSnippet(text: string, terms: string[], maxLen = 140): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (clean.length <= maxLen) return clean;
  const lower = clean.toLowerCase();
  let matchIdx = -1;
  for (const t of terms) {
    const idx = lower.indexOf(t.toLowerCase());
    if (idx !== -1 && (matchIdx === -1 || idx < matchIdx)) {
      matchIdx = idx;
    }
  }
  if (matchIdx === -1) return `${clean.slice(0, maxLen - 1)}…`;
  const start = Math.max(0, matchIdx - 36);
  const end = Math.min(clean.length, start + maxLen);
  const prefix = start > 0 ? '…' : '';
  const suffix = end < clean.length ? '…' : '';
  return `${prefix}${clean.slice(start, end)}${suffix}`;
}

export function runSearch(
  index: MiniSearch<SearchDocument>,
  query: string,
  limit = 25
): SearchHit[] {
  const trimmed = query.trim();
  if (!trimmed) return [];
  const results = index.search(trimmed);
  return results.slice(0, limit).map((r) => ({
    id: String(r.id),
    conversationId: String(r.conversationId),
    conversationTitle: String(r.conversationTitle),
    kind: r.kind as SearchHit['kind'],
    snippet: makeSnippet(String(r.text), r.terms),
    terms: r.terms,
    score: r.score,
  }));
}

export function splitHighlightSegments(
  text: string,
  terms: string[]
): Array<{ text: string; highlight: boolean }> {
  if (!terms.length || !text) return [{ text, highlight: false }];
  const uniqueSorted = Array.from(
    new Set(terms.map((t) => t.trim()).filter(Boolean))
  ).sort((a, b) => b.length - a.length);
  const escaped = uniqueSorted.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  if (!escaped.length) return [{ text, highlight: false }];
  const re = new RegExp(`(${escaped.join('|')})`, 'gi');
  const parts = text.split(re);
  return parts
    .filter((p) => p.length > 0)
    .map((p) => ({
      text: p,
      highlight: uniqueSorted.some((t) => t.toLowerCase() === p.toLowerCase()),
    }));
}
