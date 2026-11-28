'use client';

import React, { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import { AnimatePresence, motion } from 'motion/react';
import {
  Activity,
  Download,
  Info,
  Pencil,
  Pin,
  PinOff,
  Plus,
  Search,
  Settings,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { useAppStore } from '../lib/store/app-store';
import { usePWAInstall } from '../hooks/use-pwa-install';
import { NullMark } from './NullMark';

export function Sidebar() {
  const {
    conversations,
    activeConversationId,
    sidebarOpen,
    setSidebarOpen,
    createNewChat,
    selectConversation,
    renameConversation,
    deleteConversation,
    togglePinConversation,
    setSearchOpen,
    setSettingsOpen,
    exportAllJson,
    importJsonFile,
    importMarkdownFile,
  } = useAppStore();

  const { isInstallable, isInstalled, isIOS, install } = usePWAInstall();
  const [showIosGuide, setShowIosGuide] = useState(false);
  const [importStatus, setImportStatus] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState('');
  const fileInputRef = useRef<HTMLInputElement>(null);
  const renameInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!renamingId) return;
    const t = setTimeout(() => {
      renameInputRef.current?.focus();
      renameInputRef.current?.select();
    }, 10);
    return () => clearTimeout(t);
  }, [renamingId]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (renamingId) {
        setRenamingId(null);
        return;
      }
      if (showIosGuide) {
        setShowIosGuide(false);
        return;
      }
      if (sidebarOpen && window.innerWidth < 768) {
        setSidebarOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [renamingId, showIosGuide, sidebarOpen, setSidebarOpen]);

  const commitRename = () => {
    if (!renamingId) return;
    const id = renamingId;
    const val = renameDraft.trim();
    setRenamingId(null);
    if (val) {
      void renameConversation(id, val);
    }
  };

  const handleExportAll = () => {
    const json = exportAllJson();
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `null-ai-chats-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      if (file.name.endsWith('.md') || file.name.endsWith('.markdown')) {
        await importMarkdownFile(text);
        setImportStatus('Imported Markdown chat.');
      } else {
        const res = await importJsonFile(text);
        setImportStatus(`Imported ${res.conversationsAdded} conversation(s).`);
      }
      setTimeout(() => setImportStatus(null), 3000);
    } catch (err) {
      setImportStatus(err instanceof Error ? err.message : 'Import failed');
    }
  };

  return (
    <>
      <AnimatePresence>
        {sidebarOpen && (
          <motion.div
            key="sidebar-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.15 }}
            className="fixed inset-0 z-30 bg-black/40 md:hidden"
            onClick={() => setSidebarOpen(false)}
            aria-hidden="true"
          />
        )}
      </AnimatePresence>

      {sidebarOpen && (
        <aside
          aria-label="Conversations sidebar"
          className="fixed inset-y-0 left-0 z-40 flex w-[272px] shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] md:static md:w-[264px]"
        >
          <div className="flex h-14 items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4">
            <Link
              href="/"
              className="flex items-center gap-2 text-base font-semibold tracking-tight text-[var(--text-primary)] whitespace-nowrap"
            >
              <NullMark className="h-4.5 w-4.5" />
              <span>Null AI</span>
            </Link>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => setSearchOpen(true)}
                aria-label="Search conversations (Ctrl+K)"
                title="Search (Ctrl+K)"
                className="flex h-10 w-10 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
              >
                <Search className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setSidebarOpen(false)}
                aria-label="Close sidebar"
                className="flex h-10 w-10 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] md:hidden"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>

          <div className="p-3">
            <button
              type="button"
              onClick={() => {
                createNewChat();
                if (window.innerWidth < 768) setSidebarOpen(false);
              }}
              className="flex min-h-10 w-full items-center justify-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-sm font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-muted)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
            >
              <Plus className="h-4 w-4" />
              <span>New chat</span>
            </button>
          </div>

          <nav aria-label="Conversation history" className="flex-1 overflow-y-auto px-2 pb-3">
            {conversations.length === 0 ? (
              <p className="px-3 py-6 text-center text-xs text-[var(--text-muted)]">
                No saved conversations yet. Everything stays on your device.
              </p>
            ) : (
              <ul className="space-y-0.5">
                {conversations.map((conv) => {
                  const active = conv.id === activeConversationId;
                  const isRenaming = renamingId === conv.id;
                  return (
                    <li key={conv.id} className="group relative flex items-center">
                      {isRenaming ? (
                        <input
                          ref={renameInputRef}
                          type="text"
                          value={renameDraft}
                          maxLength={300}
                          aria-label={`Rename ${conv.title}`}
                          onChange={(e) => setRenameDraft(e.target.value)}
                          onBlur={commitRename}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') {
                              e.preventDefault();
                              commitRename();
                            } else if (e.key === 'Escape') {
                              e.preventDefault();
                              setRenamingId(null);
                            }
                          }}
                          className="min-h-10 w-full rounded-lg border border-[var(--accent)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-sm text-[var(--text-primary)] focus:outline-none"
                        />
                      ) : (
                        <>
                          <button
                            type="button"
                            aria-current={active ? 'true' : undefined}
                            onClick={() => {
                              selectConversation(conv.id);
                              if (window.innerWidth < 768) setSidebarOpen(false);
                            }}
                            className={`flex min-h-10 min-w-0 flex-1 items-center gap-2 rounded-lg px-2.5 py-2 pr-20 text-left text-sm transition-colors focus-visible:outline-2 focus-visible:outline-[var(--accent)] ${
                              active
                                ? 'bg-[var(--bg-muted)] font-medium text-[var(--text-primary)]'
                                : 'text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)]'
                            }`}
                          >
                            {conv.pinned && (
                              <Pin className="h-3 w-3 shrink-0 text-[var(--text-muted)]" />
                            )}
                            <span className="truncate">{conv.title}</span>
                          </button>
                          <div className="absolute right-1 flex items-center gap-0.5 opacity-100 transition-opacity md:opacity-0 md:group-hover:opacity-100 md:focus-within:opacity-100">
                            <button
                              type="button"
                              onClick={() => {
                                setRenameDraft(conv.title);
                                setRenamingId(conv.id);
                              }}
                              aria-label={`Rename ${conv.title}`}
                              className="flex h-7 w-7 items-center justify-center rounded text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
                            >
                              <Pencil className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => void togglePinConversation(conv.id)}
                              aria-label={conv.pinned ? `Unpin ${conv.title}` : `Pin ${conv.title}`}
                              className="flex h-7 w-7 items-center justify-center rounded text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
                            >
                              {conv.pinned ? (
                                <PinOff className="h-3.5 w-3.5" />
                              ) : (
                                <Pin className="h-3.5 w-3.5" />
                              )}
                            </button>
                            <button
                              type="button"
                              onClick={() => void deleteConversation(conv.id)}
                              aria-label={`Delete ${conv.title}`}
                              className="flex h-7 w-7 items-center justify-center rounded text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-red-600 focus-visible:outline-2 focus-visible:outline-[var(--accent)] dark:hover:text-red-400"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </nav>

          {importStatus && (
            <div
              role="status"
              className="mx-3 mb-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-muted)] px-2.5 py-1.5 text-xs text-[var(--text-secondary)]"
            >
              {importStatus}
            </div>
          )}

          <div className="border-t border-[var(--border-subtle)] p-2.5 text-xs">
            <div className="mb-1.5 flex items-center gap-1">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex min-h-9 flex-1 items-center justify-center gap-1.5 rounded-md px-2 py-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
              >
                <Upload className="h-3.5 w-3.5" />
                <span>Import</span>
              </button>
              <button
                type="button"
                onClick={handleExportAll}
                disabled={conversations.length === 0}
                className="flex min-h-9 flex-1 items-center justify-center gap-1.5 rounded-md px-2 py-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-[var(--accent)] whitespace-nowrap"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Export</span>
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".json,.md,.markdown"
                onChange={handleImportFile}
                className="hidden"
                aria-label="Import conversation file"
              />
            </div>

            <div className="flex flex-col gap-0.5">
              {!isInstalled && isInstallable && (
                <button
                  type="button"
                  onClick={() => void install()}
                  className="flex min-h-9 items-center gap-2 rounded-md px-2.5 py-1.5 text-left font-medium text-[var(--text-primary)] hover:bg-[var(--bg-muted)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Install Null AI app</span>
                </button>
              )}
              {!isInstalled && !isInstallable && isIOS && (
                <button
                  type="button"
                  onClick={() => setShowIosGuide(true)}
                  className="flex min-h-9 items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Install on iOS</span>
                </button>
              )}
              <Link
                href="/diagnostics"
                className="flex min-h-9 items-center gap-2 rounded-md px-2.5 py-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
              >
                <Activity className="h-3.5 w-3.5" />
                <span>Diagnostics</span>
              </Link>
              <Link
                href="/about"
                className="flex min-h-9 items-center gap-2 rounded-md px-2.5 py-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
              >
                <Info className="h-3.5 w-3.5" />
                <span>About &amp; Privacy</span>
              </Link>
              <button
                type="button"
                onClick={() => setSettingsOpen(true)}
                className="flex min-h-9 items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
              >
                <Settings className="h-3.5 w-3.5" />
                <span>Settings</span>
              </button>
            </div>
          </div>
        </aside>
      )}

      <AnimatePresence>
        {showIosGuide && (
          <motion.div
            key="ios-guide-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.14 }}
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
            role="dialog"
            aria-modal="true"
            aria-labelledby="ios-guide-title"
            onClick={(e) => {
              if (e.target === e.currentTarget) setShowIosGuide(false);
            }}
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.97 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.97 }}
              transition={{ duration: 0.15, ease: [0.16, 1, 0.3, 1] }}
              className="w-full max-w-sm rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5"
            >
              <h3 id="ios-guide-title" className="text-base font-semibold text-[var(--text-primary)]">
                Install on iOS
              </h3>
              <p className="mt-2 text-sm text-[var(--text-secondary)]">
                Tap the Safari Share button, then choose <strong>Add to Home Screen</strong>.
              </p>
              <button
                type="button"
                onClick={() => setShowIosGuide(false)}
                className="mt-4 min-h-10 w-full rounded-lg bg-[var(--accent)] py-2 text-sm font-medium text-[var(--accent-fg)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
              >
                Close
              </button>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}
