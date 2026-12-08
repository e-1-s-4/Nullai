import type { AgentSwarmMeta } from '../inference/agent-swarm';
import type { BackendKind, PrecisionKind } from '../inference/types';
import type { ModelId } from '../model/manifest';
import type { ToolStep } from '../tools/tool-parser';
import type { Boris2PromptMode } from './prompt';

export type NodeRole = 'user' | 'assistant';
export type NodeStatus = 'complete' | 'streaming' | 'interrupted' | 'error';

export interface AssistantMetadata {
  modelId?: ModelId;
  modelName?: string;
  modelRepo: string;
  modelRevision: string;
  backend: BackendKind;
  precision: PrecisionKind;
  doSample?: boolean;
  temperature: number;
  topP: number;
  topK?: number;
  seed?: number | null;
  repetitionPenalty?: number;
  maxNewTokens: number;
  promptTokens: number;
  generatedTokens: number;
  tokensPerSec: number;
  ttftMs: number;
  totalMs: number;
  thinkingDurationMs?: number;
  finishReason?: 'stop' | 'length' | 'abort' | 'error';
  stopReasonDetail?: string;
  multiTurnUsed?: boolean;
  previousMessagesIncluded?: number;
  reasoningEnabled?: boolean;
  promptMode?: Boris2PromptMode;
}

export interface CompareBranchResult {
  modelId: ModelId;
  modelName: string;
  rawContent: string;
  thinking: string;
  answer: string;
  status: NodeStatus;
  errorMessage?: string;
  steps?: ToolStep[];
  agent?: AgentSwarmMeta;
  metadata?: AssistantMetadata;
}

export interface ChatNode {
  id: string;
  conversationId: string;
  parentId: string | null;
  childIds: string[];
  role: NodeRole;
  rawContent: string;
  thinking: string;
  answer: string;
  status: NodeStatus;
  createdAt: number;
  errorMessage?: string;
  steps?: ToolStep[];
  agent?: AgentSwarmMeta;
  compareResult?: CompareBranchResult;
  metadata?: AssistantMetadata;
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  pinned: boolean;
  rootNodeIds: string[];
  activeLeafId: string | null;
  /** Key is parentId or '__root__' */
  selectedChildByParent: Record<string, string>;
}

export const ROOT_KEY = '__root__';

export function deriveLocalTitle(text: string): string {
  const collapsed = text.replace(/\s+/g, ' ').trim();
  if (!collapsed) return 'New conversation';
  const firstSentence = collapsed.split(/[.!?\n]/)[0]?.trim() || collapsed;
  const source = firstSentence.length >= 6 ? firstSentence : collapsed;
  if (source.length <= 48) return source;
  return `${source.slice(0, 45).trimEnd()}…`;
}

export function createConversationRecord(id: string, now = Date.now()): Conversation {
  return {
    id,
    title: 'New conversation',
    createdAt: now,
    updatedAt: now,
    pinned: false,
    rootNodeIds: [],
    activeLeafId: null,
    selectedChildByParent: {},
  };
}

export function getActiveBranchNodes(
  conv: Conversation,
  nodesById: Record<string, ChatNode>
): ChatNode[] {
  if (!conv.activeLeafId) return [];
  const path: ChatNode[] = [];
  const visited = new Set<string>();
  let curId: string | null = conv.activeLeafId;

  while (curId) {
    if (visited.has(curId)) break;
    visited.add(curId);
    const node: ChatNode | undefined = nodesById[curId];
    if (!node) break;
    path.push(node);
    curId = node.parentId;
  }
  path.reverse();
  return path;
}

export function descendToLeaf(
  conv: Conversation,
  nodesById: Record<string, ChatNode>,
  startNodeId: string
): string {
  let curId = startNodeId;
  const visited = new Set<string>();
  while (true) {
    if (visited.has(curId)) break;
    visited.add(curId);
    const node = nodesById[curId];
    if (!node || node.childIds.length === 0) break;
    const remembered = conv.selectedChildByParent[curId];
    if (remembered && node.childIds.includes(remembered) && nodesById[remembered]) {
      curId = remembered;
    } else {
      curId = node.childIds[node.childIds.length - 1];
    }
  }
  return curId;
}

export function appendNodeToTree(
  conv: Conversation,
  nodesById: Record<string, ChatNode>,
  newNode: ChatNode
): { conversation: Conversation; updatedNodes: ChatNode[] } {
  const nextConv: Conversation = {
    ...conv,
    updatedAt: Math.max(conv.updatedAt, newNode.createdAt),
    rootNodeIds: [...conv.rootNodeIds],
    selectedChildByParent: { ...conv.selectedChildByParent },
    activeLeafId: newNode.id,
  };

  const updatedNodes: ChatNode[] = [newNode];

  if (newNode.parentId === null) {
    if (!nextConv.rootNodeIds.includes(newNode.id)) {
      nextConv.rootNodeIds.push(newNode.id);
    }
    nextConv.selectedChildByParent[ROOT_KEY] = newNode.id;
    if (newNode.role === 'user' && nextConv.rootNodeIds.length === 1) {
      nextConv.title = deriveLocalTitle(newNode.rawContent);
    }
  } else {
    const parent = nodesById[newNode.parentId];
    if (!parent) {
      throw new Error(`Parent node not found: ${newNode.parentId}`);
    }
    const updatedParent: ChatNode = {
      ...parent,
      childIds: parent.childIds.includes(newNode.id)
        ? parent.childIds
        : [...parent.childIds, newNode.id],
    };
    updatedNodes.push(updatedParent);
    nextConv.selectedChildByParent[parent.id] = newNode.id;
  }

  return { conversation: nextConv, updatedNodes };
}

export function getBranchInfo(
  conv: Conversation,
  nodesById: Record<string, ChatNode>,
  nodeId: string
): { siblings: string[]; index: number; parentKey: string } {
  const node = nodesById[nodeId];
  if (!node) return { siblings: [], index: 0, parentKey: ROOT_KEY };
  const parentKey = node.parentId ?? ROOT_KEY;
  const siblings =
    node.parentId === null
      ? conv.rootNodeIds
      : nodesById[node.parentId]?.childIds ?? [nodeId];
  const index = Math.max(0, siblings.indexOf(nodeId));
  return { siblings, index, parentKey };
}

export function switchBranchAtNode(
  conv: Conversation,
  nodesById: Record<string, ChatNode>,
  nodeId: string,
  deltaOrTarget: -1 | 1 | string
): Conversation {
  const { siblings, index, parentKey } = getBranchInfo(conv, nodesById, nodeId);
  if (siblings.length <= 1) return conv;

  let targetId: string;
  if (typeof deltaOrTarget === 'string') {
    if (!siblings.includes(deltaOrTarget)) return conv;
    targetId = deltaOrTarget;
  } else {
    const nextIdx = (index + deltaOrTarget + siblings.length) % siblings.length;
    targetId = siblings[nextIdx];
  }

  const nextConv: Conversation = {
    ...conv,
    selectedChildByParent: {
      ...conv.selectedChildByParent,
      [parentKey]: targetId,
    },
    activeLeafId: conv.activeLeafId,
  };
  nextConv.activeLeafId = descendToLeaf(nextConv, nodesById, targetId);
  return nextConv;
}
