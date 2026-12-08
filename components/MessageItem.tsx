'use client';

import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  ArrowRight,
  Calculator,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Clock,
  CloudSun,
  Copy,
  ExternalLink,
  FileText,
  GitBranch,
  Globe,
  Loader2,
  Pencil,
  RotateCcw,
} from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import type { AgentSwarmMeta } from '../lib/inference/agent-swarm';
import type { ToolStep } from '../lib/tools/tool-parser';
import {
  getBranchInfo,
  type AssistantMetadata,
  type ChatNode,
  type NodeStatus,
} from '../lib/chat/tree';
import { getModelManifest } from '../lib/model/manifest';
import { useAppStore } from '../lib/store/app-store';
import { copyToClipboard } from '../lib/utils';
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
        className="inline-flex h-8 w-8 items-center justify-center rounded-md hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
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
        className="inline-flex h-8 w-8 items-center justify-center rounded-md hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
      >
        <ChevronRight className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}

function getHostname(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, '');
  } catch {
    return url.slice(0, 24);
  }
}

function ToolStepCard({ step }: { step: ToolStep }) {
  const [open, setOpen] = useState(false);

  if (step.status === 'pending') {
    const label =
      step.tool === 'search'
        ? `Searching web: "${step.query || ''}"`
        : step.tool === 'calculator'
          ? `Computing: ${step.expression || ''}`
          : step.tool === 'read_web_page'
            ? 'Reading web page…'
            : step.tool === 'current_time'
              ? 'Checking current time…'
              : step.tool === 'get_weather'
                ? 'Fetching weather forecast…'
                : `Running ${step.tool}…`;
    return (
      <div className="flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-secondary)]">
        <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--accent)]" />
        <span className="truncate font-mono">{label}</span>
      </div>
    );
  }

  if (step.tool === 'calculator') {
    return (
      <div
        className={`flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs ${
          step.status === 'error'
            ? 'border-red-300 bg-red-50/70 text-red-800 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300'
            : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-primary)]'
        }`}
      >
        <div className="flex min-w-0 items-center gap-2 font-mono">
          <Calculator className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
          <span className="truncate text-[var(--text-secondary)]">{step.expression}</span>
          <span className="text-[var(--text-muted)]">=</span>
          <span className="font-semibold text-[var(--text-primary)]">{step.result ?? ''}</span>
        </div>
        <span className="shrink-0 font-mono text-[10px] text-[var(--text-muted)]">
          App tool · Local
        </span>
      </div>
    );
  }

  if (step.tool === 'search') {
    const results = step.results ?? [];
    const isErr = step.status === 'error';
    return (
      <div
        className={`rounded-lg border text-xs ${
          isErr
            ? 'border-red-300 bg-red-50/70 dark:border-red-900/50 dark:bg-red-950/30'
            : 'border-[var(--border-subtle)] bg-[var(--bg-surface)]'
        }`}
      >
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          aria-expanded={open}
          className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left hover:bg-[var(--bg-muted)]/60 focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
        >
          <div className="flex min-w-0 items-center gap-2">
            <Globe className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
            <span className="truncate font-medium text-[var(--text-primary)]">
              App tool · Search:{' '}
              <span className="font-normal text-[var(--text-secondary)]">{step.query}</span>
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-1.5 text-[var(--text-muted)]">
            <span className="tabular-nums">{results.length} sources</span>
            <ChevronDown
              className={`h-3.5 w-3.5 transition-transform ${open ? 'rotate-0' : '-rotate-90'}`}
            />
          </div>
        </button>

        {results.length > 0 && !open && (
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 border-t border-[var(--border-subtle)] px-3 py-1.5">
            {results.map((r, idx) => (
              <React.Fragment key={`${r.url}_${idx}`}>
                {idx > 0 && (
                  <span aria-hidden="true" className="text-[var(--border-strong)]">
                    ·
                  </span>
                )}
                <a
                  href={r.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex max-w-[180px] items-center gap-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:underline"
                >
                  <Globe className="h-2.5 w-2.5 shrink-0 text-[var(--text-muted)]" />
                  <span className="truncate">{getHostname(r.url)}</span>
                </a>
              </React.Fragment>
            ))}
          </div>
        )}

        {open && (
          <div className="divide-y divide-[var(--border-subtle)] border-t border-[var(--border-subtle)] px-3 py-1">
            {results.length === 0 ? (
              <p className="py-2 text-[var(--text-muted)]">
                {step.result || 'No results returned.'}
              </p>
            ) : (
              results.map((r, idx) => (
                <div key={`${r.url}_${idx}`} className="py-2">
                  <a
                    href={r.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 font-medium text-[var(--text-primary)] hover:underline"
                  >
                    <span>{r.title || getHostname(r.url)}</span>
                    <ExternalLink className="h-3 w-3 shrink-0 opacity-70" />
                  </a>
                  <div className="truncate font-mono text-[10px] text-[var(--text-muted)]">
                    {r.url}
                  </div>
                  {r.snippet && (
                    <p className="mt-1 leading-relaxed text-[var(--text-secondary)]">{r.snippet}</p>
                  )}
                </div>
              ))
            )}
          </div>
        )}
      </div>
    );
  }

  const icon =
    step.tool === 'current_time' ? (
      <Clock className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
    ) : step.tool === 'get_weather' ? (
      <CloudSun className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
    ) : (
      <FileText className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
    );

  const summary =
    step.tool === 'read_web_page'
      ? `App tool · Read page: ${String(step.arguments?.url ?? '')}`
      : step.tool === 'get_weather'
        ? `App tool · Weather: ${String(step.arguments?.location ?? '')}`
        : step.tool === 'current_time'
          ? `App tool · Local time (${String(step.arguments?.timezone ?? 'UTC')})`
          : `App tool · ${step.tool}`;

  const isErr = step.status === 'error';
  return (
    <div
      className={`rounded-lg border text-xs ${
        isErr
          ? 'border-red-300 bg-red-50/70 text-red-900 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-200'
          : 'border-[var(--border-subtle)] bg-[var(--bg-surface)]'
      }`}
    >
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left hover:bg-[var(--bg-muted)]/60"
      >
        <div className="flex min-w-0 items-center gap-2">
          {icon}
          <span className="truncate font-medium text-[var(--text-primary)]">{summary}</span>
        </div>
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 text-[var(--text-muted)] transition-transform ${
            open ? 'rotate-0' : '-rotate-90'
          }`}
        />
      </button>
      {open && (
        <pre className="max-h-48 overflow-auto border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 font-mono text-[11px] whitespace-pre-wrap text-[var(--text-secondary)]">
          {step.result || 'No output'}
        </pre>
      )}
    </div>
  );
}

function AgentSwarmCard({ agent }: { agent: AgentSwarmMeta }) {
  const [open, setOpen] = useState(false);
  const [traceOpen, setTraceOpen] = useState(false);
  const confPct = Math.round(agent.confidence * 100);

  return (
    <div className="mb-3 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-xs">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full flex-wrap items-center justify-between gap-2 px-3 py-2 text-left hover:bg-[var(--bg-muted)]/60 focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
      >
        <div className="flex items-center gap-2">
          <GitBranch className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
          <span className="font-medium text-[var(--text-primary)]">
            Agent Swarm ({agent.instances} agents)
          </span>
          <span className="font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
            · {confPct}% conf
          </span>
        </div>
        <div className="flex items-center gap-2 text-[11px] font-mono text-[var(--text-muted)]">
          <span>
            {agent.votes} votes · {agent.unique} unique · tools:{agent.toolMode}
            {agent.totalToolCalls ? ` (${agent.totalToolCalls})` : ''}
          </span>
          <ChevronDown
            className={`h-3.5 w-3.5 transition-transform ${open ? 'rotate-0' : '-rotate-90'}`}
          />
        </div>
      </button>

      {open && (
        <div className="space-y-2 border-t border-[var(--border-subtle)] px-3 py-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[var(--text-muted)]">
            <span>Decider: {agent.decider}</span>
            <span>
              route {agent.routeMs}ms · gen {agent.genMs}ms · judge {agent.judgeMs}ms
            </span>
          </div>

          <div className="divide-y divide-[var(--border-subtle)] border-t border-[var(--border-subtle)]">
            {agent.candidates.map((cand) => {
              const barPct = Math.max(2, Math.min(100, Math.round(cand.prob * 100)));
              return (
                <div
                  key={cand.index}
                  className={`rounded-md px-2.5 py-2 ${
                    cand.selected
                      ? 'border border-[var(--accent)]/45 bg-[var(--accent-soft)]/50'
                      : 'border border-transparent'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 font-mono text-[11px]">
                      <span className="font-semibold text-[var(--text-primary)]">
                        #{cand.index + 1}
                      </span>
                      {cand.selected && (
                        <span className="inline-flex items-center gap-0.5 font-sans text-[11px] font-semibold text-[var(--accent)]">
                          <Check className="h-3 w-3" />
                          Selected
                        </span>
                      )}
                      <span className="text-[var(--text-muted)]">
                        {cand.votes}v{cand.usedTools ? ' · tools' : ''}
                      </span>
                    </div>
                    <div className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                      {Math.round(cand.prob * 100)}%
                      {cand.probFwd !== undefined && cand.probRev !== undefined
                        ? ` (fwd ${Math.round(cand.probFwd * 100)}% / rev ${Math.round(cand.probRev * 100)}%)`
                        : ''}
                    </div>
                  </div>
                  <div className="mt-1 h-1 w-full overflow-hidden rounded-sm bg-[var(--border-subtle)]">
                    <div
                      className="h-full bg-[var(--accent)]"
                      style={{ width: `${barPct}%` }}
                    />
                  </div>
                  <p className="mt-1.5 line-clamp-2 text-[11px] text-[var(--text-secondary)]">
                    {cand.preview || '(empty)'}
                  </p>
                </div>
              );
            })}
          </div>

          {agent.trace && agent.trace.length > 0 && (
            <div className="border-t border-[var(--border-subtle)] pt-2">
              <button
                type="button"
                aria-expanded={traceOpen}
                onClick={() => setTraceOpen((v) => !v)}
                className="flex w-full items-center justify-between rounded px-1 py-1 text-left font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)]/60 hover:text-[var(--text-primary)]"
              >
                <span>Swarm Trace ({agent.trace.length} trajectories)</span>
                <ChevronDown
                  className={`h-3.5 w-3.5 transition-transform ${
                    traceOpen ? 'rotate-0' : '-rotate-90'
                  }`}
                />
              </button>
              {traceOpen && (
                <div className="mt-1.5 max-h-64 divide-y divide-[var(--border-subtle)] overflow-y-auto border-t border-[var(--border-subtle)] pr-0.5">
                  {agent.trace.map((entry) => (
                    <div
                      key={entry.id}
                      className="py-1.5 font-mono text-[11px]"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[var(--text-muted)]">
                        <span className="font-semibold text-[var(--text-primary)]">
                          Trajectory #{entry.id + 1}
                          {entry.group !== undefined && entry.group !== null
                            ? ` · group ${entry.group + 1}`
                            : ''}
                        </span>
                        <span>
                          {entry.valid ? 'valid' : entry.looped ? 'looped' : 'invalid'}
                          {entry.steps.length > 0 ? ` · ${entry.steps.length} tools` : ''} ·{' '}
                          {entry.tokens} tok
                        </span>
                      </div>
                      <p className="mt-1 line-clamp-3 font-sans text-[11px] text-[var(--text-secondary)]">
                        {entry.visible || entry.output || '(empty)'}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function AssistantColumn({
  modelLabel,
  rawContent,
  thinking,
  answer,
  status,
  errorMessage,
  steps,
  agent,
  metadata,
  isThisStreaming,
  thinkingStartTimeMs,
  thinkingAccumMs,
  expandThinkingByDefault,
  isGenerating,
  onRetry,
}: {
  modelLabel?: string;
  rawContent: string;
  thinking: string;
  answer: string;
  status: NodeStatus;
  errorMessage?: string;
  steps?: ToolStep[];
  agent?: AgentSwarmMeta;
  metadata?: AssistantMetadata;
  isThisStreaming: boolean;
  thinkingStartTimeMs: number | null;
  thinkingAccumMs: number;
  expandThinkingByDefault: boolean;
  isGenerating: boolean;
  onRetry?: () => void;
}) {
  const hasThinking = thinking.trim().length > 0;
  const hasAnswer = answer.trim().length > 0;
  const defaultThinkingOpen =
    isThisStreaming ||
    expandThinkingByDefault ||
    (status !== 'streaming' && hasThinking && !hasAnswer);

  const [thinkingOverride, setThinkingOverride] = useState<{
    forStreaming: boolean;
    open: boolean;
  } | null>(null);
  const thinkingOpen =
    thinkingOverride && thinkingOverride.forStreaming === isThisStreaming
      ? thinkingOverride.open
      : defaultThinkingOpen;
  const [liveThinkSample, setLiveThinkSample] = useState<{
    startMs: number;
    elapsedMs: number;
  } | null>(null);
  const [thinkingCopied, setThinkingCopied] = useState(false);
  const thinkCopyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (thinkCopyTimerRef.current) clearTimeout(thinkCopyTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (!isThisStreaming || thinkingStartTimeMs === null) return;
    const startMs = thinkingStartTimeMs;
    const tick = () => {
      setLiveThinkSample({
        startMs,
        elapsedMs: Math.max(0, Date.now() - startMs),
      });
    };
    const initTimer = setTimeout(tick, 0);
    const id = setInterval(tick, 250);
    return () => {
      clearTimeout(initTimer);
      clearInterval(id);
    };
  }, [isThisStreaming, thinkingStartTimeMs]);

  const liveThinkMs =
    isThisStreaming && thinkingStartTimeMs !== null
      ? thinkingAccumMs +
        (liveThinkSample && liveThinkSample.startMs === thinkingStartTimeMs
          ? liveThinkSample.elapsedMs
          : 0)
      : thinkingAccumMs;

  const recordedThinkMs = metadata?.thinkingDurationMs;
  const durationLabel = isThisStreaming
    ? thinkingStartTimeMs !== null
      ? liveThinkMs >= 500
        ? `Thinking · ${Math.max(1, Math.round(liveThinkMs / 1000))}s`
        : 'Thinking…'
      : thinkingAccumMs > 0
        ? `Thought for ${Math.max(1, Math.round(thinkingAccumMs / 1000))}s`
        : 'Thinking…'
    : recordedThinkMs && recordedThinkMs > 0
      ? `Thought for ${Math.max(1, Math.round(recordedThinkMs / 1000))}s`
      : 'Reasoning';

  return (
    <div className="flex min-w-0 flex-col">
      {modelLabel && (
        <div className="mb-2.5 flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-2">
          <span className="truncate font-mono text-xs font-semibold text-[var(--text-primary)]">
            {modelLabel}
          </span>
          {status === 'streaming' && (
            <span className="shrink-0 text-[11px] font-mono text-[var(--accent)]">Running…</span>
          )}
        </div>
      )}

      {/* Thinking block */}
      {isThisStreaming || hasThinking ? (
        <div className="mb-3 w-full">
          <div className="flex items-center justify-between gap-2">
            <button
              type="button"
              aria-expanded={thinkingOpen}
              onClick={() =>
                setThinkingOverride({ forStreaming: isThisStreaming, open: !thinkingOpen })
              }
              className="inline-flex min-h-8 items-center gap-1.5 rounded-md px-1 text-xs font-medium text-[var(--text-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
            >
              <ChevronDown
                className={`h-3.5 w-3.5 transition-transform duration-150 ${
                  thinkingOpen ? 'rotate-0' : '-rotate-90'
                }`}
              />
              <span className="tabular-nums">{durationLabel}</span>
            </button>
            {hasThinking && (
              <button
                type="button"
                onClick={async () => {
                  if (await copyToClipboard(thinking)) {
                    setThinkingCopied(true);
                    if (thinkCopyTimerRef.current) clearTimeout(thinkCopyTimerRef.current);
                    thinkCopyTimerRef.current = setTimeout(() => setThinkingCopied(false), 1600);
                  }
                }}
                aria-label="Copy thinking trace"
                className="inline-flex min-h-7 items-center gap-1 rounded px-1.5 text-[11px] text-[var(--text-muted)] hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)]"
              >
                {thinkingCopied ? (
                  <Check className="h-3 w-3" />
                ) : (
                  <Copy className="h-3 w-3" />
                )}
                <span>{thinkingCopied ? 'Copied' : 'Copy'}</span>
              </button>
            )}
          </div>

          <AnimatePresence initial={false}>
            {thinkingOpen && (
              <motion.div
                initial={{ opacity: 0, y: -4 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={{ duration: 0.16, ease: [0.16, 1, 0.3, 1] }}
                className="mt-2 max-h-72 overflow-y-auto rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--text-secondary)]"
              >
                {hasThinking ? (
                  <p className="whitespace-pre-wrap">{thinking}</p>
                ) : (
                  <p className="italic text-[var(--text-muted)]">
                    {isThisStreaming ? 'Generating reasoning trace…' : 'No reasoning for this answer.'}
                  </p>
                )}
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      ) : null}

      {/* Tool execution trace */}
      {steps && steps.length > 0 && (
        <div className="mb-3 w-full space-y-2">
          {steps.map((step, i) => (
            <ToolStepCard key={`${step.tool}_${i}`} step={step} />
          ))}
        </div>
      )}

      {/* Agent Swarm summary */}
      {agent && <AgentSwarmCard agent={agent} />}

      {/* Main Answer */}
      <div className="w-full min-w-0">
        {hasAnswer ? (
          <MarkdownContent content={answer} />
        ) : status === 'streaming' ? (
          <span className="text-sm text-[var(--text-muted)]">
            {hasThinking ? 'Reasoning…' : 'Generating…'}
          </span>
        ) : hasThinking ? (
          <p className="text-xs italic text-[var(--text-muted)]">
            {status === 'interrupted'
              ? 'Stopped during reasoning before a final answer.'
              : 'Model ended during reasoning without a final answer.'}
          </p>
        ) : rawContent.trim().length > 0 && !rawContent.includes('<think>') ? (
          <MarkdownContent content={rawContent} />
        ) : null}
      </div>

      {/* Status notices */}
      {status === 'interrupted' && (
        <p className="mt-2 text-xs text-amber-700 dark:text-amber-400">
          Interrupted — partial output saved.
        </p>
      )}
      {metadata?.finishReason === 'length' && (
        <p className="mt-2 text-xs text-amber-700 dark:text-amber-400">
          Reached length limit ({metadata.maxNewTokens} tokens).
        </p>
      )}
      {metadata?.stopReasonDetail && (
        <p className="mt-2 text-xs text-amber-700 dark:text-amber-400">
          {metadata.stopReasonDetail}
        </p>
      )}
      {status === 'error' && (
        <div role="alert" className="mt-2 flex flex-wrap items-center gap-2 text-xs text-red-600 dark:text-red-400">
          <span>Error: {errorMessage || 'Generation failed.'}</span>
          {onRetry && (
            <button
              type="button"
              disabled={isGenerating}
              onClick={onRetry}
              className="inline-flex items-center gap-1 rounded border border-red-300 px-2 py-0.5 font-medium text-red-700 hover:bg-red-50 disabled:opacity-40 dark:border-red-900/60 dark:text-red-300 dark:hover:bg-red-950/40"
            >
              <RotateCcw className="h-3 w-3" />
              <span>Retry</span>
            </button>
          )}
        </div>
      )}

      {metadata && (
        <div
          title={`Prompt: ${metadata.promptTokens} tok · TTFT: ${Math.round(metadata.ttftMs)} ms · Total: ${(metadata.totalMs / 1000).toFixed(2)}s`}
          className="mt-2 flex flex-wrap items-center gap-1.5 font-mono text-[11px] tabular-nums text-[var(--text-muted)]"
        >
          <span>{metadata.modelName || 'Boris-2-Think'}</span>
          <span>·</span>
          <span>{metadata.tokensPerSec.toFixed(1)} tok/s</span>
          <span>·</span>
          <span>{metadata.backend === 'webgpu' ? 'WebGPU' : 'CPU/WASM'}</span>
          <span>·</span>
          <span>{metadata.generatedTokens} tok</span>
          {metadata.promptMode && (
            <>
              <span>·</span>
              <span>{metadata.promptMode}</span>
            </>
          )}
        </div>
      )}
    </div>
  );
}

export const MessageItem = React.memo(function MessageItem({
  node,
  conversationId,
}: {
  node: ChatNode;
  conversationId: string;
}) {
  const {
    expandThinkingByDefault,
    isGenerating,
    isPrimaryStreaming,
    isCompareStreaming,
    primaryThinkStartMs,
    primaryThinkAccumMs,
    compareThinkStartMs,
    compareThinkAccumMs,
    branchSiblingsCount,
    branchIndex,
  } = useAppStore(
    useShallow((s) => {
      const conv = s.conversations.find((c) => c.id === conversationId);
      const bi = conv
        ? getBranchInfo(conv, s.nodesById, node.id)
        : { siblings: [node.id], index: 0 };
      const primaryStreaming =
        s.isGenerating &&
        s.activeStreamingNodeId === node.id &&
        s.activeCompareStreamingNodeId !== node.id;
      const compareStreaming =
        s.isGenerating && s.activeCompareStreamingNodeId === node.id;
      return {
        expandThinkingByDefault: s.settings.expandThinkingByDefault,
        isGenerating: s.isGenerating,
        isPrimaryStreaming: primaryStreaming,
        isCompareStreaming: compareStreaming,
        primaryThinkStartMs: primaryStreaming ? s.primaryThinkStartMs : null,
        primaryThinkAccumMs: primaryStreaming ? s.primaryThinkAccumMs : 0,
        compareThinkStartMs: compareStreaming ? s.compareThinkStartMs : null,
        compareThinkAccumMs: compareStreaming ? s.compareThinkAccumMs : 0,
        branchSiblingsCount: bi.siblings.length,
        branchIndex: bi.index,
      };
    })
  );

  const {
    editUserNode,
    regenerateAssistantNode,
    continueAssistantNode,
    retryCompareSlot,
    switchBranch,
  } = useAppStore(
    useShallow((s) => ({
      editUserNode: s.editUserNode,
      regenerateAssistantNode: s.regenerateAssistantNode,
      continueAssistantNode: s.continueAssistantNode,
      retryCompareSlot: s.retryCompareSlot,
      switchBranch: s.switchBranch,
    }))
  );

  const [isEditing, setIsEditing] = useState(false);
  const [editDraft, setEditDraft] = useState(node.rawContent);
  const [copied, setCopied] = useState(false);
  const editTextareaRef = useRef<HTMLTextAreaElement>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (!isEditing) return;
    const t = setTimeout(() => {
      const el = editTextareaRef.current;
      if (el) {
        el.focus();
        el.setSelectionRange(el.value.length, el.value.length);
      }
    }, 10);
    return () => clearTimeout(t);
  }, [isEditing]);

  const handleCopy = async () => {
    const text =
      node.role === 'user' ? node.rawContent : node.answer || node.rawContent;
    if (await copyToClipboard(text)) {
      setCopied(true);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopied(false), 1600);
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
              ref={editTextareaRef}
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
                className="min-h-9 rounded-md px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-muted)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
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
                className="min-h-9 rounded-md bg-[var(--accent)] px-3 py-1.5 text-xs font-medium text-[var(--accent-fg)] hover:bg-[var(--accent-hover)] disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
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
            siblingsCount={branchSiblingsCount}
            index={branchIndex}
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
                className="inline-flex min-h-9 items-center gap-1 rounded-md px-2 py-1 hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
              >
                {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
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
                className="inline-flex min-h-9 items-center gap-1 rounded-md px-2 py-1 hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] disabled:opacity-30 focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
              >
                <Pencil className="h-3.5 w-3.5" />
                <span>Edit</span>
              </button>
            </>
          )}
        </div>
      </article>
    );
  }

  const hasCompare = Boolean(node.compareResult);

  return (
    <article
      aria-label="Assistant response"
      aria-live="off"
      className="group flex flex-col items-start"
    >
      <span className="sr-only" aria-live="polite">
        {isPrimaryStreaming || isCompareStreaming
          ? 'Generating local response'
          : node.status === 'complete'
            ? 'Response complete'
            : node.status === 'interrupted'
              ? 'Response interrupted'
              : ''}
      </span>

      {hasCompare && node.compareResult ? (
        <div className="grid w-full grid-cols-1 items-stretch gap-3 sm:gap-4 lg:grid-cols-2">
          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5 sm:p-4">
            <AssistantColumn
              modelLabel={`${node.metadata?.modelName || 'Primary'} · ${getModelManifest(node.metadata?.modelId).paramLabel}`}
              rawContent={node.rawContent}
              thinking={node.thinking}
              answer={node.answer}
              status={node.status}
              errorMessage={node.errorMessage}
              steps={node.steps}
              agent={node.agent}
              metadata={node.metadata}
              isThisStreaming={isPrimaryStreaming}
              thinkingStartTimeMs={primaryThinkStartMs}
              thinkingAccumMs={primaryThinkAccumMs}
              expandThinkingByDefault={expandThinkingByDefault}
              isGenerating={isGenerating}
              onRetry={() => void regenerateAssistantNode(node.id)}
            />
          </div>
          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5 sm:p-4">
            <AssistantColumn
              modelLabel={`${node.compareResult.modelName} · ${getModelManifest(node.compareResult.modelId).paramLabel}`}
              rawContent={node.compareResult.rawContent}
              thinking={node.compareResult.thinking}
              answer={node.compareResult.answer}
              status={node.compareResult.status}
              errorMessage={node.compareResult.errorMessage}
              steps={node.compareResult.steps}
              agent={node.compareResult.agent}
              metadata={node.compareResult.metadata}
              isThisStreaming={isCompareStreaming}
              thinkingStartTimeMs={compareThinkStartMs}
              thinkingAccumMs={compareThinkAccumMs}
              expandThinkingByDefault={expandThinkingByDefault}
              isGenerating={isGenerating}
              onRetry={() => void retryCompareSlot(node.id)}
            />
          </div>
        </div>
      ) : (
        <div className="w-full">
          <AssistantColumn
            rawContent={node.rawContent}
            thinking={node.thinking}
            answer={node.answer}
            status={node.status}
            errorMessage={node.errorMessage}
            steps={node.steps}
            agent={node.agent}
            metadata={node.metadata}
            isThisStreaming={isPrimaryStreaming}
            thinkingStartTimeMs={primaryThinkStartMs}
            thinkingAccumMs={primaryThinkAccumMs}
            expandThinkingByDefault={expandThinkingByDefault}
            isGenerating={isGenerating}
            onRetry={() => void regenerateAssistantNode(node.id)}
          />
        </div>
      )}

      {/* Action & branch bar */}
      <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)]">
        <BranchSwitcher
          siblingsCount={branchSiblingsCount}
          index={branchIndex}
          disabled={isGenerating}
          onPrev={() => void switchBranch(node.id, -1)}
          onNext={() => void switchBranch(node.id, 1)}
        />

        <button
          type="button"
          onClick={handleCopy}
          aria-label="Copy response"
          className="inline-flex min-h-9 items-center gap-1 rounded-md px-2 py-1 hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
        >
          {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>

        {!isPrimaryStreaming &&
          !isCompareStreaming &&
          node.status !== 'error' &&
          (node.rawContent.trim().length > 0 || node.answer.trim().length > 0) &&
          (node.status === 'interrupted' ||
            node.metadata?.finishReason === 'length' ||
            node.metadata?.promptMode === 'completion') && (
            <button
              type="button"
              disabled={isGenerating}
              onClick={() => void continueAssistantNode(node.id)}
              aria-label="Continue generating response"
              className="inline-flex min-h-9 items-center gap-1 rounded-md px-2 py-1 hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
            >
              <ArrowRight className="h-3.5 w-3.5" />
              <span>Continue</span>
            </button>
          )}

        <button
          type="button"
          disabled={isGenerating}
          onClick={() => void regenerateAssistantNode(node.id)}
          aria-label="Regenerate response"
          className="inline-flex min-h-9 items-center gap-1 rounded-md px-2 py-1 hover:bg-[var(--bg-muted)] hover:text-[var(--text-primary)] disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          <span>Regenerate</span>
        </button>
      </div>
    </article>
  );
});
