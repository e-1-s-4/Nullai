import test from 'node:test';
import assert from 'node:assert/strict';
import {
  appendNodeToTree,
  createConversationRecord,
  getActiveBranchNodes,
  getBranchInfo,
  switchBranchAtNode,
  type ChatNode,
} from '../lib/chat/tree';

function makeNode(
  id: string,
  convId: string,
  parentId: string | null,
  role: 'user' | 'assistant',
  text: string,
  createdAt: number
): ChatNode {
  return {
    id,
    conversationId: convId,
    parentId,
    childIds: [],
    role,
    rawContent: text,
    thinking: '',
    answer: text,
    status: 'complete',
    createdAt,
  };
}

test('Conversation tree: edit, regenerate, nested branching, and branch switching', () => {
  let conv = createConversationRecord('c1', 100);
  const nodes: Record<string, ChatNode> = {};

  const apply = (res: { conversation: typeof conv; updatedNodes: ChatNode[] }) => {
    conv = res.conversation;
    for (const n of res.updatedNodes) nodes[n.id] = n;
  };

  // Turn 1: u1 -> a1
  apply(appendNodeToTree(conv, nodes, makeNode('u1', 'c1', null, 'user', 'What is 2+2?', 101)));
  apply(appendNodeToTree(conv, nodes, makeNode('a1', 'c1', 'u1', 'assistant', '4', 102)));

  // Regenerate under u1 -> a2 (sibling assistant)
  apply(appendNodeToTree(conv, nodes, makeNode('a2', 'c1', 'u1', 'assistant', 'Four (4)', 103)));

  assert.equal(conv.activeLeafId, 'a2');
  assert.deepEqual(nodes['u1'].childIds, ['a1', 'a2']);
  assert.equal(getBranchInfo(conv, nodes, 'a2').index, 1);
  assert.equal(getBranchInfo(conv, nodes, 'a2').siblings.length, 2);

  // Follow-up under a2 -> u2 -> a3
  apply(appendNodeToTree(conv, nodes, makeNode('u2', 'c1', 'a2', 'user', 'And +1?', 104)));
  apply(appendNodeToTree(conv, nodes, makeNode('a3', 'c1', 'u2', 'assistant', '5', 105)));

  // Edit u1 -> creates root sibling u1_edit -> a1_edit (preserves u1->a2->u2->a3!)
  apply(appendNodeToTree(conv, nodes, makeNode('u1_edit', 'c1', null, 'user', 'What is 3+3?', 106)));
  apply(appendNodeToTree(conv, nodes, makeNode('a1_edit', 'c1', 'u1_edit', 'assistant', '6', 107)));

  assert.deepEqual(conv.rootNodeIds, ['u1', 'u1_edit']);
  assert.deepEqual(
    getActiveBranchNodes(conv, nodes).map((n) => n.id),
    ['u1_edit', 'a1_edit']
  );

  // Switch back to u1 -> remembers selectedChildByParent['u1'] === 'a2' -> descends to a3!
  conv = switchBranchAtNode(conv, nodes, 'u1_edit', -1);
  assert.deepEqual(
    getActiveBranchNodes(conv, nodes).map((n) => n.id),
    ['u1', 'a2', 'u2', 'a3']
  );

  // Switch a2 -> a1
  conv = switchBranchAtNode(conv, nodes, 'a2', -1);
  assert.deepEqual(
    getActiveBranchNodes(conv, nodes).map((n) => n.id),
    ['u1', 'a1']
  );
});
