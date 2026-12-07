'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Search, X } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useAppStore } from '../lib/store/app-store';
import { buildSearchIndex, runSearch, splitHighlightSegments } from '../lib/chat/search';

export function SearchModal() {
  const {
    searchOpen,
    setSearchOpen,
    conversations,
    nodesById,
    selectConversation,
  } = useAppStore(
    useShallow((s) => ({
      searchOpen: s.searchOpen,
      setSearchOpen: s.setSearchOpen,
      conversations: s.conversations,
      nodesById: s.nodesById,
      selectConversation: s.selectConversation,
    }))
  );

  const [query, setQuery] = useState('');
  const [selectedIdx, setSelectedIdx] = useState(0);
  const dialogRef = useRef<HTMLDivElement>(null);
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
      } else if (e.key === 'Tab' && searchOpen && dialogRef.current) {
        const focusable = Array.from(
          dialogRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])'
          )
        );
        if (focusable.length === 0) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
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
    if (prevFocusRef.current && document.contains(prevFocusRef.current)) {
      prevFocusRef.current.focus();
    }
    prevFocusRef.current = null;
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
  const activeHitId = hits.length > 0 ? `search-hit-${hits[activeIdx]?.id}` : undefined;

  return (
    <AnimatePresence>
      {searchOpen && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.14 }}
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 p-3 pt-6 backdrop-blur-[1px] sm:p-4 sm:pt-16"
          role="dialog"
          aria-modal="true"
          aria-label="Search conversations"
          onClick={(e) => {
            if (e.target === e.currentTarget) closeSearch();
          }}
        >
          <motion.div
            ref={dialogRef}
            initial={{ opacity: 0, scale: 0.98, y: -6 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.98, y: -6 }}
            transition={{ duration: 0.14 }}
            className="w-full max-w-xl overflow-hidden rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-2xl"
          >
            <div className="flex items-center gap-2 border-b border-[var(--border-subtle)] px-4 py-2">
              <Search className="h-4 w-4 shrink-0 text-[var(--text-muted)]" />
              <input
                ref={inputRef}
                type="text"
                role="combobox"
                aria-autocomplete="list"
                aria-expanded={hits.length > 0}
                aria-controls="search-results-listbox"
                aria-activedescendant={activeHitId}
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
                className="min-h-10 flex-1 bg-transparent text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
              />
              <button
                type="button"
                onClick={closeSearch}
                aria-label="Close search"
                className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-md text-[var(--text-muted)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="max-h-[65dvh] overflow-y-auto p-2 sm:max-h-[60vh]">
              {!query.trim() ? (
                <p className="px-3 py-6 text-center text-xs text-[var(--text-muted)]">
                  Type to search locally across all stored conversations.
                </p>
              ) : hits.length === 0 ? (
                <p className="px-3 py-6 text-center text-xs text-[var(--text-muted)]">
                  No matches found for &ldquo;{query}&rdquo;.
                </p>
              ) : (
                <ul
                  id="search-results-listbox"
                  role="listbox"
                  aria-label="Search results"
                  className="space-y-1"
                >
                  {hits.map((hit, idx) => {
                    const segs = splitHighlightSegments(hit.snippet, hit.terms);
                    const selected = idx === activeIdx;
                    return (
                      <li key={hit.id} role="presentation">
                        <button
                          id={`search-hit-${hit.id}`}
                          type="button"
                          role="option"
                          aria-selected={selected}
                          onMouseEnter={() => setSelectedIdx(idx)}
                          onClick={() => {
                            selectConversation(hit.conversationId);
                            closeSearch();
                          }}
                          className={`w-full rounded-lg px-3 py-2.5 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[var(--accent)] ${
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
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
