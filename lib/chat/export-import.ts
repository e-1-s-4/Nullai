import { z } from 'zod';
import {
  appendNodeToTree,
  createConversationRecord,
  deriveLocalTitle,
  getActiveBranchNodes,
  ROOT_KEY,
  type ChatNode,
  type Conversation,
} from './tree';

export const MAX_IMPORT_BYTES = 20 * 1024 * 1024; // 20 MB
export const MAX_IMPORT_NODES = 50_000;

const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

export function assertNoPrototypePollution(rawJson: string): unknown {
  const parsed = JSON.parse(rawJson, (key, value) => {
    if (FORBIDDEN_KEYS.has(key)) {
      throw new Error(`Forbidden prototype-pollution key detected: ${key}`);
    }
    return value;
  });
  return parsed;
}

const SearchResultSchema = z
  .object({
    title: z.string(),
    url: z.string(),
    snippet: z.string(),
  })
  .strict();

const ToolStepSchema = z
  .object({
    tool: z.string(),
    status: z.enum(['pending', 'done', 'error']),
    think: z.string().optional(),
    query: z.string().optional(),
    results: z.array(SearchResultSchema).nullable().optional(),
    expression: z.string().optional(),
    arguments: z.record(z.string(), z.unknown()).optional(),
    result: z.string().nullable().optional(),
  })
  .strict();

const SwarmCandidateSchema = z
  .object({
    index: z.number(),
    preview: z.string(),
    answer: z.string(),
    prob: z.number(),
    probFwd: z.number().optional(),
    probRev: z.number().optional(),
    votes: z.number(),
    usedTools: z.boolean(),
    hadTools: z.boolean(),
    selected: z.boolean(),
  })
  .strict();

const SwarmTraceEntrySchema = z
  .object({
    id: z.number(),
    output: z.string(),
    visible: z.string(),
    steps: z.array(ToolStepSchema),
    looped: z.boolean(),
    valid: z.boolean(),
    hasTools: z.boolean(),
    tokens: z.number(),
    group: z.number().nullable().optional(),
  })
  .strict();

const AgentSwarmSchema = z
  .object({
    instances: z.number(),
    valid: z.number(),
    unique: z.number(),
    confidence: z.number(),
    votes: z.number(),
    toolMode: z.enum(['on', 'off', 'hybrid', 'disabled']),
    toolProb: z.number().nullable(),
    winnerUsedTools: z.boolean(),
    winnerHadTools: z.boolean(),
    totalToolCalls: z.number().optional(),
    decider: z.string(),
    routeMs: z.number(),
    genMs: z.number(),
    judgeMs: z.number(),
    candidates: z.array(SwarmCandidateSchema),
    trace: z.array(SwarmTraceEntrySchema).optional(),
  })
  .strict();

const MetadataSchema = z
  .object({
    modelId: z.enum(['boris-2-think', 'boris-2', 'klm-1.6', 'klm-1.6-chat']).optional(),
    modelName: z.string().optional(),
    modelRepo: z.string(),
    modelRevision: z.string(),
    backend: z.enum(['webgpu', 'wasm-cpu']),
    precision: z.literal('float32'),
    doSample: z.boolean().optional(),
    temperature: z.number(),
    topP: z.number(),
    topK: z.number().optional(),
    seed: z.number().nullable().optional(),
    repetitionPenalty: z.number().optional(),
    maxNewTokens: z.number(),
    promptTokens: z.number(),
    generatedTokens: z.number(),
    tokensPerSec: z.number(),
    ttftMs: z.number(),
    totalMs: z.number(),
    thinkingDurationMs: z.number().optional(),
    finishReason: z.enum(['stop', 'length', 'abort', 'error']).optional(),
    stopReasonDetail: z.string().optional(),
    multiTurnUsed: z.boolean().optional(),
    previousMessagesIncluded: z.number().optional(),
    reasoningEnabled: z.boolean().optional(),
    promptMode: z.enum(['qa', 'completion']).optional(),
  })
  .strict();

const CompareResultSchema = z
  .object({
    modelId: z.enum(['boris-2-think', 'boris-2', 'klm-1.6', 'klm-1.6-chat']),
    modelName: z.string(),
    rawContent: z.string(),
    thinking: z.string(),
    answer: z.string(),
    status: z.enum(['complete', 'streaming', 'interrupted', 'error']),
    errorMessage: z.string().optional(),
    steps: z.array(ToolStepSchema).optional(),
    agent: AgentSwarmSchema.optional(),
    metadata: MetadataSchema.optional(),
  })
  .strict();

const NodeSchema = z
  .object({
    id: z.string().min(1).max(128),
    conversationId: z.string().min(1).max(128),
    parentId: z.string().min(1).max(128).nullable(),
    childIds: z.array(z.string().min(1).max(128)),
    role: z.enum(['user', 'assistant']),
    rawContent: z.string(),
    thinking: z.string(),
    answer: z.string(),
    status: z.enum(['complete', 'streaming', 'interrupted', 'error']),
    createdAt: z.number(),
    errorMessage: z.string().optional(),
    steps: z.array(ToolStepSchema).optional(),
    agent: AgentSwarmSchema.optional(),
    compareResult: CompareResultSchema.optional(),
    metadata: MetadataSchema.optional(),
  })
  .strict();

const ConversationSchema = z
  .object({
    id: z.string().min(1).max(128),
    title: z.string().max(300),
    createdAt: z.number(),
    updatedAt: z.number(),
    pinned: z.boolean(),
    rootNodeIds: z.array(z.string().min(1).max(128)),
    activeLeafId: z.string().min(1).max(128).nullable(),
    selectedChildByParent: z.record(z.string(), z.string()),
  })
  .strict();

const ExportBundleSchema = z
  .object({
    version: z.literal(1),
    exportedAt: z.string(),
    app: z.literal('Null AI'),
    conversations: z.array(ConversationSchema).max(5000),
    nodes: z.array(NodeSchema).max(MAX_IMPORT_NODES),
  })
  .strict();

export type ExportBundle = z.infer<typeof ExportBundleSchema>;

export function exportConversationsJson(
  conversations: Conversation[],
  nodesById: Record<string, ChatNode>
): string {
  const convIds = new Set(conversations.map((c) => c.id));
  const nodes = Object.values(nodesById).filter((n) => convIds.has(n.conversationId));
  const bundle: ExportBundle = {
    version: 1,
    exportedAt: new Date().toISOString(),
    app: 'Null AI',
    conversations,
    nodes,
  };
  return JSON.stringify(bundle, null, 2);
}

function makeFreshId(prefix: string, used: Set<string>): string {
  let id: string;
  do {
    const rand =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID().replace(/-/g, '').slice(0, 12)
        : `${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`;
    id = `${prefix}_${rand}`;
  } while (used.has(id));
  used.add(id);
  return id;
}

/**
 * Validate and import a JSON export bundle:
 * - Rejects oversized payloads, prototype pollution, missing references, orphans, and cycles.
 * - Regenerates IDs on collision with existing IDs in `existingConvIds` / `existingNodeIds`.
 */
export function parseAndValidateJsonImport(
  rawJson: string,
  existingConvIds: Set<string> = new Set(),
  existingNodeIds: Set<string> = new Set()
): { conversations: Conversation[]; nodes: ChatNode[] } {
  if (rawJson.length > MAX_IMPORT_BYTES) {
    throw new Error(`Import exceeds maximum allowed size (${MAX_IMPORT_BYTES} bytes).`);
  }

  const parsed = assertNoPrototypePollution(rawJson);
  const bundle = ExportBundleSchema.parse(parsed);

  const convMap = new Map<string, Conversation>();
  for (const c of bundle.conversations) {
    if (convMap.has(c.id)) {
      throw new Error(`Duplicate conversation ID in import: ${c.id}`);
    }
    convMap.set(c.id, c);
  }

  const nodeMap = new Map<string, ChatNode>();
  for (const n of bundle.nodes) {
    if (nodeMap.has(n.id)) {
      throw new Error(`Duplicate node ID in import: ${n.id}`);
    }
    if (!convMap.has(n.conversationId)) {
      throw new Error(`Orphan node ${n.id} references missing conversation ${n.conversationId}`);
    }
    nodeMap.set(n.id, n);
  }

  // Validate tree integrity (parent/child symmetry, no cycles, valid roots/activeLeafId)
  for (const n of bundle.nodes) {
    if (n.parentId !== null) {
      const parent = nodeMap.get(n.parentId);
      if (!parent) {
        throw new Error(`Broken parentId reference on node ${n.id} -> ${n.parentId}`);
      }
      if (parent.conversationId !== n.conversationId) {
        throw new Error(`Cross-conversation parentId on node ${n.id}`);
      }
      if (!parent.childIds.includes(n.id)) {
        throw new Error(`Parent ${parent.id} is missing child reference to ${n.id}`);
      }
    }
    for (const cid of n.childIds) {
      const child = nodeMap.get(cid);
      if (!child) {
        throw new Error(`Broken childIds reference on node ${n.id} -> ${cid}`);
      }
      if (child.parentId !== n.id) {
        throw new Error(`Child ${cid} parentId mismatch (expected ${n.id})`);
      }
    }
  }

  // Cycle detection via 3-color DFS
  const color = new Map<string, 0 | 1 | 2>();
  const visit = (id: string) => {
    const c = color.get(id) ?? 0;
    if (c === 1) throw new Error(`Cycle detected in conversation tree at node ${id}`);
    if (c === 2) return;
    color.set(id, 1);
    const node = nodeMap.get(id)!;
    for (const cid of node.childIds) visit(cid);
    color.set(id, 2);
  };
  for (const n of bundle.nodes) visit(n.id);

  for (const conv of bundle.conversations) {
    const rootSet = new Set<string>();
    for (const rid of conv.rootNodeIds) {
      const rn = nodeMap.get(rid);
      if (!rn || rn.conversationId !== conv.id || rn.parentId !== null) {
        throw new Error(`Invalid rootNodeId ${rid} in conversation ${conv.id}`);
      }
      if (rootSet.has(rid)) {
        throw new Error(`Duplicate rootNodeId ${rid} in conversation ${conv.id}`);
      }
      rootSet.add(rid);
    }
    for (const n of bundle.nodes) {
      if (n.conversationId === conv.id && n.parentId === null && !rootSet.has(n.id)) {
        throw new Error(`Orphan root node ${n.id} is not listed in conversation ${conv.id} rootNodeIds`);
      }
    }
    if (conv.activeLeafId !== null) {
      const leaf = nodeMap.get(conv.activeLeafId);
      if (!leaf || leaf.conversationId !== conv.id) {
        throw new Error(`Invalid activeLeafId ${conv.activeLeafId} in conversation ${conv.id}`);
      }
    }
    for (const [pk, ck] of Object.entries(conv.selectedChildByParent)) {
      if (FORBIDDEN_KEYS.has(pk) || FORBIDDEN_KEYS.has(ck)) {
        throw new Error(`Forbidden key in selectedChildByParent for conversation ${conv.id}`);
      }
      const child = nodeMap.get(ck);
      if (!child || child.conversationId !== conv.id) {
        throw new Error(`Invalid selectedChildByParent target ${ck} in conversation ${conv.id}`);
      }
      if (pk === ROOT_KEY) {
        if (child.parentId !== null || !conv.rootNodeIds.includes(ck)) {
          throw new Error(`Invalid root selection ${ck} in conversation ${conv.id}`);
        }
      } else {
        const parent = nodeMap.get(pk);
        if (!parent || parent.conversationId !== conv.id || child.parentId !== pk) {
          throw new Error(`Invalid parent/child selection ${pk} -> ${ck} in conversation ${conv.id}`);
        }
      }
    }
  }

  // Collision-safe ID remapping
  const usedConvIds = new Set(existingConvIds);
  const usedNodeIds = new Set(existingNodeIds);
  const convIdMap = new Map<string, string>();
  const nodeIdMap = new Map<string, string>();

  for (const c of bundle.conversations) {
    const nextId = usedConvIds.has(c.id) ? makeFreshId('conv', usedConvIds) : c.id;
    usedConvIds.add(nextId);
    convIdMap.set(c.id, nextId);
  }
  for (const n of bundle.nodes) {
    const nextId = usedNodeIds.has(n.id) ? makeFreshId('node', usedNodeIds) : n.id;
    usedNodeIds.add(nextId);
    nodeIdMap.set(n.id, nextId);
  }

  const outConvs: Conversation[] = bundle.conversations.map((c) => {
    const selected: Record<string, string> = {};
    for (const [pk, ck] of Object.entries(c.selectedChildByParent)) {
      const mappedPk = pk === ROOT_KEY ? ROOT_KEY : nodeIdMap.get(pk)!;
      const mappedCk = nodeIdMap.get(ck)!;
      selected[mappedPk] = mappedCk;
    }
    return {
      ...c,
      id: convIdMap.get(c.id)!,
      rootNodeIds: c.rootNodeIds.map((id) => nodeIdMap.get(id)!),
      activeLeafId: c.activeLeafId ? nodeIdMap.get(c.activeLeafId)! : null,
      selectedChildByParent: selected,
    };
  });

  const outNodes: ChatNode[] = bundle.nodes.map((n) => ({
    ...n,
    id: nodeIdMap.get(n.id)!,
    conversationId: convIdMap.get(n.conversationId)!,
    parentId: n.parentId ? nodeIdMap.get(n.parentId)! : null,
    childIds: n.childIds.map((id) => nodeIdMap.get(id)!),
    status: n.status === 'streaming' ? 'interrupted' : n.status,
  }));

  return { conversations: outConvs, nodes: outNodes };
}

export function exportActiveBranchMarkdown(
  conv: Conversation,
  nodesById: Record<string, ChatNode>
): string {
  const branch = getActiveBranchNodes(conv, nodesById);
  const lines: string[] = [`# ${conv.title}`, ''];
  for (const node of branch) {
    if (node.role === 'user') {
      lines.push('## User', '', node.rawContent, '');
    } else {
      lines.push('## Assistant', '');
      if (node.thinking.trim()) {
        lines.push('### Thinking', '', node.thinking.trim(), '');
      }
      lines.push('### Answer', '', node.answer || node.rawContent, '');
    }
  }
  return lines.join('\n');
}

/**
 * Import a Markdown transcript as a linear conversation.
 * Recognizes `## User` / `## Assistant` (and optional `### Thinking` / `### Answer`).
 */
export function importMarkdownAsLinearConversation(
  markdown: string,
  existingConvIds: Set<string> = new Set(),
  existingNodeIds: Set<string> = new Set()
): { conversation: Conversation; nodes: ChatNode[] } {
  if (markdown.length > MAX_IMPORT_BYTES) {
    throw new Error('Markdown import exceeds maximum size.');
  }

  const lines = markdown.replace(/\r\n/g, '\n').split('\n');
  let title = 'Imported conversation';
  const turns: Array<{ role: 'user' | 'assistant'; thinking: string; answer: string }> = [];

  let currentRole: 'user' | 'assistant' | null = null;
  let currentSub: 'thinking' | 'answer' = 'answer';
  let userBuf: string[] = [];
  let thinkBuf: string[] = [];
  let ansBuf: string[] = [];

  const flushTurn = () => {
    if (!currentRole) return;
    if (currentRole === 'user') {
      const content = userBuf.join('\n').trim();
      if (content) turns.push({ role: 'user', thinking: '', answer: content });
    } else {
      const thinking = thinkBuf.join('\n').trim();
      const answer = ansBuf.join('\n').trim();
      if (thinking || answer) turns.push({ role: 'assistant', thinking, answer });
    }
    userBuf = [];
    thinkBuf = [];
    ansBuf = [];
  };

  for (const line of lines) {
    if (line.startsWith('# ') && turns.length === 0 && !currentRole) {
      title = line.slice(2).trim() || title;
      continue;
    }
    if (/^##\s+User\s*$/i.test(line)) {
      flushTurn();
      currentRole = 'user';
      currentSub = 'answer';
      continue;
    }
    if (/^##\s+Assistant\s*$/i.test(line)) {
      flushTurn();
      currentRole = 'assistant';
      currentSub = 'answer';
      continue;
    }
    if (currentRole === 'assistant' && /^###\s+Thinking\s*$/i.test(line)) {
      currentSub = 'thinking';
      continue;
    }
    if (currentRole === 'assistant' && /^###\s+Answer\s*$/i.test(line)) {
      currentSub = 'answer';
      continue;
    }

    if (currentRole === 'user') {
      userBuf.push(line);
    } else if (currentRole === 'assistant') {
      if (currentSub === 'thinking') thinkBuf.push(line);
      else ansBuf.push(line);
    }
  }
  flushTurn();

  if (turns.length === 0) {
    const trimmed = markdown.trim();
    if (!trimmed) throw new Error('Markdown file contains no conversation turns.');
    turns.push({ role: 'user', thinking: '', answer: trimmed });
  }

  const usedConvIds = new Set(existingConvIds);
  const usedNodeIds = new Set(existingNodeIds);
  const convId = makeFreshId('conv', usedConvIds);
  const now = Date.now();
  let conv = createConversationRecord(convId, now);
  conv.title = title !== 'Imported conversation' ? title : deriveLocalTitle(turns[0].answer);

  const nodesById: Record<string, ChatNode> = {};
  const outNodes: ChatNode[] = [];
  let parentId: string | null = null;

  turns.forEach((t, idx) => {
    const nid = makeFreshId('node', usedNodeIds);
    const rawContent =
      t.role === 'user'
        ? t.answer
        : t.thinking
          ? `<think>\n${t.thinking}\n</think>\n\nFinal answer: ${t.answer}`
          : t.answer;
    const node: ChatNode = {
      id: nid,
      conversationId: convId,
      parentId,
      childIds: [],
      role: t.role,
      rawContent,
      thinking: t.thinking,
      answer: t.answer,
      status: 'complete',
      createdAt: now + idx,
    };
    const res = appendNodeToTree(conv, nodesById, node);
    conv = res.conversation;
    for (const u of res.updatedNodes) {
      nodesById[u.id] = u;
    }
    outNodes.push(node);
    parentId = nid;
  });

  // Ensure every node reflects updated childIds and title stays within schema bounds (<= 300)
  const finalNodes = outNodes.map((n) => nodesById[n.id]);
  const resolvedTitle = (
    title !== 'Imported conversation' ? title : deriveLocalTitle(turns[0].answer)
  ).slice(0, 300);
  conv.title = resolvedTitle;

  return { conversation: conv, nodes: finalNodes };
}
