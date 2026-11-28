'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Search, X } from 'lucide-react';
import { useAppStore } from '../lib/store/app-store';
import { buildSearchIndex, runSearch, splitHighlightSegments } from '../lib/chat/search';

export function SearchModal() {
  const {
    searchOpen,
    setSearchOpen,
    conversations,
    nodesById,
    selectConversation,
  } = useAppStore();

  const [query, setQuery] = useState('');
  const [selectedIdx, setSelectedIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);

  const closeSearch = React.useCallback(() => {
    setQuery('');
    setSelectedIdx(0);
    setSearchOpen(false);
  }, [setSearchOpen]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        if (searchOpen) {
          closeSearch();
        } else {
          setSearchOpen(true);
        }
      } else if (e.key === 'Escape' && searchOpen) {
        e.preventDefault();
        closeSearch();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [searchOpen, setSearchOpen, closeSearch]);

  useEffect(() => {
    if (searchOpen) {
      prevFocusRef.current = document.activeElement as HTMLElement | null;
      const t = setTimeout(() => inputRef.current?.focus(), 20);
      return () => clearTimeout(t);
    }
    if (prevFocusRef.current) {
      prevFocusRef.current.focus();
      prevFocusRef.current = null;
    }
  }, [searchOpen]);

  const index = useMemo(
    () => (searchOpen ? buildSearchIndex(conversations, nodesById) : null),
    [searchOpen, conversations, nodesById]
  );

  const hits = useMemo(() => {
    if (!index || !query.trim()) return [];
    return runSearch(index, query);
  }, [index, query]);

  const activeIdx = hits.length > 0 ? Math.min(selectedIdx, hits.length - 1) : 0;

  if (!searchOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/50 p-4 pt-16"
      role="dialog"
      aria-modal="true"
      aria-label="Search conversations"
      onClick={(e) => {
        if (e.target === e.currentTarget) closeSearch();
      }}
    >
      <div className="w-full max-w-xl overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
        <div className="flex items-center gap-2.5 border-b border-[var(--border-subtle)] px-4 py-3">
          <Search className="h-4 w-4 text-[var(--text-muted)]" />
          <input
            ref={inputRef}
            type="search"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedIdx(0);
            }}
            onKeyDown={(e) => {
              if (hits.length === 0) return;
              if (e.key === 'ArrowDown') {
                e.preventDefault();
                setSelectedIdx((i) => (i + 1) % hits.length);
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setSelectedIdx((i) => (i - 1 + hits.length) % hits.length);
              } else if (e.key === 'Enter') {
                e.preventDefault();
                const hit = hits[activeIdx];
                if (hit) {
                  selectConversation(hit.conversationId);
                  closeSearch();
                }
              }
            }}
            placeholder="Search titles, prompts, and answers…"
            aria-label="Search query"
            className="flex-1 bg-transparent text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
          />
          <button
            type="button"
            onClick={closeSearch}
            aria-label="Close search"
            className="rounded p-1 text-[var(--text-muted)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="max-h-[60vh] overflow-y-auto p-2">
          {!query.trim() ? (
            <p className="px-3 py-6 text-center text-xs text-[var(--text-muted)]">
              Type to search locally across all stored conversations.
            </p>
          ) : hits.length === 0 ? (
            <p className="px-3 py-6 text-center text-xs text-[var(--text-muted)]">
              No matches found for &ldquo;{query}&rdquo;.
            </p>
          ) : (
            <ul role="listbox" aria-label="Search results" className="space-y-1">
              {hits.map((hit, idx) => {
                const segs = splitHighlightSegments(hit.snippet, hit.terms);
                const selected = idx === activeIdx;
                return (
                  <li key={hit.id}>
                    <button
                      type="button"
                      onMouseEnter={() => setSelectedIdx(idx)}
                      onClick={() => {
                        selectConversation(hit.conversationId);
                        closeSearch();
                      }}
                      className={`w-full rounded-lg px-3 py-2.5 text-left transition-colors ${
                        selected ? 'bg-[var(--bg-muted)]' : 'hover:bg-[var(--bg-muted)]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className="truncate font-medium text-[var(--text-primary)]">
                          {hit.conversationTitle}
                        </span>
                        <span className="shrink-0 capitalize text-[var(--text-muted)]">
                          {hit.kind}
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-[var(--text-secondary)]">
                        {segs.map((seg, segIdx) =>
                          seg.highlight ? (
                            <mark
                              key={segIdx}
                              className="rounded bg-amber-200/70 px-0.5 text-[var(--text-primary)] dark:bg-amber-500/30"
                            >
                              {seg.text}
                            </mark>
                          ) : (
                            <React.Fragment key={segIdx}>{seg.text}</React.Fragment>
                          )
                        )}
                      </p>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}
