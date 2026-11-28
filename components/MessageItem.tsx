'use client';

import React, { useEffect, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Copy,
  Pencil,
  RotateCcw,
} from 'lucide-react';
import { getBranchInfo, type ChatNode } from '../lib/chat/tree';
import { useAppStore } from '../lib/store/app-store';
import { MarkdownContent } from './MarkdownContent';

function BranchSwitcher({
  siblingsCount,
  index,
  onPrev,
  onNext,
  disabled,
}: {
  siblingsCount: number;
  index: number;
  onPrev: () => void;
  onNext: () => void;
  disabled?: boolean;
}) {
  if (siblingsCount <= 1) return null;
  return (
    <div className="inline-flex items-center gap-0.5 text-xs tabular-nums text-[var(--text-muted)]">
      <button
        type="button"
        onClick={onPrev}
        disabled={disabled}
        aria-label="Previous branch"
        className="rounded p-1 hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] disabled:opacity-40"
      >
        <ChevronLeft className="h-3.5 w-3.5" />
      </button>
      <span className="px-1">
        {index + 1}/{siblingsCount}
      </span>
      <button
        type="button"
        onClick={onNext}
        disabled={disabled}
        aria-label="Next branch"
        className="rounded p-1 hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] disabled:opacity-40"
      >
        <ChevronRight className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}

export function MessageItem({
  node,
  conversationId,
}: {
  node: ChatNode;
  conversationId: string;
}) {
  const {
    conversations,
    nodesById,
    settings,
    isGenerating,
    activeStreamingNodeId,
    thinkingStartTimeMs,
    editUserNode,
    regenerateAssistantNode,
    switchBranch,
  } = useAppStore();

  const conv = conversations.find((c) => c.id === conversationId);
  const branchInfo = conv
    ? getBranchInfo(conv, nodesById, node.id)
    : { siblings: [node.id], index: 0, parentKey: '__root__' };

  const [isEditing, setIsEditing] = useState(false);
  const [editDraft, setEditDraft] = useState(node.rawContent);
  const [copied, setCopied] = useState(false);
  const isThisStreaming = isGenerating && activeStreamingNodeId === node.id;
  const hasThinking = node.thinking.trim().length > 0;
  const hasAnswer = node.answer.trim().length > 0;
  const defaultThinkingOpen =
    isThisStreaming ||
    settings.expandThinkingByDefault ||
    (node.status !== 'streaming' && hasThinking && !hasAnswer);

  const [thinkingOverride, setThinkingOverride] = useState<{
    forStreaming: boolean;
    open: boolean;
  } | null>(null);
  const thinkingOpen =
    thinkingOverride && thinkingOverride.forStreaming === isThisStreaming
      ? thinkingOverride.open
      : defaultThinkingOpen;
  const [elapsedSec, setElapsedSec] = useState<number>(0);

  useEffect(() => {
    if (!isThisStreaming || !thinkingStartTimeMs) return;
    const tick = () => {
      setElapsedSec(Math.max(1, Math.round((Date.now() - thinkingStartTimeMs) / 1000)));
    };
    tick();
    const id = setInterval(tick, 500);
    return () => clearInterval(id);
  }, [isThisStreaming, thinkingStartTimeMs]);

  const handleCopy = async () => {
    const text =
      node.role === 'user' ? node.rawContent : node.answer || node.rawContent;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // ignore
    }
  };

  if (node.role === 'user') {
    return (
      <article
        aria-label="User message"
        className="group flex flex-col items-end"
      >
        {isEditing ? (
          <div className="w-full max-w-[85%] rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-3">
            <label htmlFor={`edit-${node.id}`} className="sr-only">
              Edit message
            </label>
            <textarea
              id={`edit-${node.id}`}
              value={editDraft}
              onChange={(e) => setEditDraft(e.target.value)}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && editDraft.trim() && !isGenerating) {
                  e.preventDefault();
                  setIsEditing(false);
                  void editUserNode(node.id, editDraft);
                } else if (e.key === 'Escape') {
                  e.preventDefault();
                  setIsEditing(false);
                  setEditDraft(node.rawContent);
                }
              }}
              rows={3}
              className="w-full resize-y bg-transparent text-sm text-[var(--text-primary)] focus:outline-none"
            />
            <div className="mt-2 flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  setIsEditing(false);
                  setEditDraft(node.rawContent);
                }}
                className="rounded-md px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)]"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={!editDraft.trim() || isGenerating}
                onClick={() => {
                  setIsEditing(false);
                  void editUserNode(node.id, editDraft);
                }}
                className="rounded-md bg-[var(--accent)] px-3 py-1.5 text-xs font-medium text-[var(--accent-fg)] hover:bg-[var(--accent-hover)] disabled:opacity-50"
              >
                Save &amp; submit
              </button>
            </div>
          </div>
        ) : (
          <div className="max-w-[85%] rounded-2xl bg-[var(--bg-user-bubble)] px-4 py-2.5 text-[var(--text-primary)]">
            <p className="whitespace-pre-wrap text-[length:var(--chat-font-size,15px)] leading-relaxed">
              {node.rawContent}
            </p>
          </div>
        )}

        <div className="mt-1 flex items-center gap-2 text-xs text-[var(--text-muted)]">
          <BranchSwitcher
            siblingsCount={branchInfo.siblings.length}
            index={branchInfo.index}
            disabled={isGenerating}
            onPrev={() => void switchBranch(node.id, -1)}
            onNext={() => void switchBranch(node.id, 1)}
          />
          {!isEditing && (
            <>
              <button
                type="button"
                onClick={handleCopy}
                aria-label="Copy message"
                className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 opacity-100 transition-opacity hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] md:opacity-0 md:group-hover:opacity-100 md:focus-visible:opacity-100"
              >
                {copied ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
              <button
                type="button"
                disabled={isGenerating}
                onClick={() => {
                  setEditDraft(node.rawContent);
                  setIsEditing(true);
                }}
                aria-label="Edit message"
                className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 opacity-100 transition-opacity hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] disabled:opacity-30 md:opacity-0 md:group-hover:opacity-100 md:focus-visible:opacity-100"
              >
                <Pencil className="h-3 w-3" />
                <span>Edit</span>
              </button>
            </>
          )}
        </div>
      </article>
    );
  }

  // Assistant message (unboxed)
  const recordedThinkMs = node.metadata?.thinkingDurationMs ?? node.metadata?.totalMs;
  const durationLabel = isThisStreaming
    ? elapsedSec > 0
      ? `Thinking · ${elapsedSec}s`
      : 'Thinking…'
    : recordedThinkMs
      ? `Thought for ${Math.max(1, Math.round(recordedThinkMs / 1000))}s`
      : 'Reasoning';

  return (
    <article
      aria-label="Assistant response"
      aria-live={isThisStreaming ? 'polite' : 'off'}
      className="group flex flex-col items-start"
    >
      {/* Thinking block */}
      {isThisStreaming || hasThinking ? (
        <div className="mb-3 w-full">
          <button
            type="button"
            aria-expanded={thinkingOpen}
            onClick={() =>
              setThinkingOverride({ forStreaming: isThisStreaming, open: !thinkingOpen })
            }
            className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--text-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
          >
            <ChevronDown
              className={`h-3.5 w-3.5 transition-transform ${
                thinkingOpen ? 'rotate-0' : '-rotate-90'
              }`}
            />
            <span className="tabular-nums">{durationLabel}</span>
          </button>

          {thinkingOpen && (
            <div className="mt-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--text-secondary)]">
              {hasThinking ? (
                <p className="whitespace-pre-wrap">{node.thinking}</p>
              ) : (
                <p className="italic text-[var(--text-muted)]">
                  {isThisStreaming ? 'Generating reasoning trace…' : 'No reasoning for this answer.'}
                </p>
              )}
            </div>
          )}
        </div>
      ) : node.status === 'complete' ? (
        <p className="mb-2 text-xs text-[var(--text-muted)]">No reasoning for this answer</p>
      ) : null}

      {/* Main Answer */}
      <div className="w-full min-w-0">
        {hasAnswer ? (
          <MarkdownContent content={node.answer} />
        ) : node.status === 'streaming' ? (
          <span className="text-sm text-[var(--text-muted)]">Generating…</span>
        ) : hasThinking ? (
          <p className="text-xs italic text-[var(--text-muted)]">
            {node.status === 'interrupted'
              ? 'Stopped during reasoning before a final answer.'
              : 'Model ended during reasoning without a final answer.'}
          </p>
        ) : node.rawContent.trim().length > 0 && !node.rawContent.includes('<think>') ? (
          <MarkdownContent content={node.rawContent} />
        ) : null}
      </div>

      {/* Status notices */}
      {node.status === 'interrupted' && (
        <p className="mt-2 text-xs text-amber-700 dark:text-amber-400">
          Interrupted — partial output saved.
        </p>
      )}
      {node.metadata?.finishReason === 'length' && (
        <p className="mt-2 text-xs text-amber-700 dark:text-amber-400">
          Reached length limit ({node.metadata.maxNewTokens} tokens).
        </p>
      )}
      {node.status === 'error' && (
        <div role="alert" className="mt-2 flex flex-wrap items-center gap-2 text-xs text-red-600 dark:text-red-400">
          <span>Error: {node.errorMessage || 'Generation failed.'}</span>
          <button
            type="button"
            disabled={isGenerating}
            onClick={() => void regenerateAssistantNode(node.id)}
            className="inline-flex items-center gap-1 rounded border border-red-300 px-2 py-0.5 font-medium text-red-700 hover:bg-red-50 disabled:opacity-40 dark:border-red-900/60 dark:text-red-300 dark:hover:bg-red-950/40"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Retry</span>
          </button>
        </div>
      )}

      {/* Action & metadata bar */}
      <div className="mt-2 flex flex-wrap items-center gap-3 text-xs text-[var(--text-muted)]">
        <BranchSwitcher
          siblingsCount={branchInfo.siblings.length}
          index={branchInfo.index}
          disabled={isGenerating}
          onPrev={() => void switchBranch(node.id, -1)}
          onNext={() => void switchBranch(node.id, 1)}
        />

        <button
          type="button"
          onClick={handleCopy}
          aria-label="Copy response"
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)]"
        >
          {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>

        <button
          type="button"
          disabled={isGenerating}
          onClick={() => void regenerateAssistantNode(node.id)}
          aria-label="Regenerate response"
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] disabled:opacity-40"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          <span>Regenerate</span>
        </button>

        {node.metadata && (
          <span className="font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
            {node.metadata.tokensPerSec.toFixed(1)} tok/s ·{' '}
            {node.metadata.backend === 'webgpu' ? 'WebGPU' : 'CPU/WASM'} ·{' '}
            {node.metadata.generatedTokens} tok
          </span>
        )}
      </div>
    </article>
  );
}
