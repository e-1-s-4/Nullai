import test from 'node:test';
import assert from 'node:assert/strict';
import {
  exportActiveBranchMarkdown,
  exportConversationsJson,
  importMarkdownAsLinearConversation,
  parseAndValidateJsonImport,
} from '../lib/chat/export-import';
import {
  appendNodeToTree,
  createConversationRecord,
  type ChatNode,
} from '../lib/chat/tree';
import { buildSearchIndex, runSearch, splitHighlightSegments } from '../lib/chat/search';

function sampleTree() {
  let conv = createConversationRecord('c_orig', 1000);
  const nodes: Record<string, ChatNode> = {};
  const apply = (r: { conversation: typeof conv; updatedNodes: ChatNode[] }) => {
    conv = r.conversation;
    for (const n of r.updatedNodes) nodes[n.id] = n;
  };
  apply(
    appendNodeToTree(conv, nodes, {
      id: 'n1',
      conversationId: 'c_orig',
      parentId: null,
      childIds: [],
      role: 'user',
      rawContent: 'Tom has 3 boxes with 6 pencils each.',
      thinking: '',
      answer: 'Tom has 3 boxes with 6 pencils each.',
      status: 'complete',
      createdAt: 1001,
    })
  );
  apply(
    appendNodeToTree(conv, nodes, {
      id: 'n2',
      conversationId: 'c_orig',
      parentId: 'n1',
      childIds: [],
      role: 'assistant',
      rawContent: '<think>\n3*6=18\n</think>\n\nFinal answer: 18',
      thinking: '3*6=18',
      answer: '18',
      status: 'complete',
      createdAt: 1002,
      metadata: {
        modelId: 'boris-2-think',
        modelName: 'Boris-2-Think',
        modelRepo: 'opencerebral/Boris-2-Think',
        modelRevision: '4342d623a1c00fa62fbe86ced96cf384c2b4c876',
        backend: 'wasm-cpu',
        precision: 'float32',
        doSample: true,
        temperature: 0.7,
        topP: 0.9,
        topK: 40,
        repetitionPenalty: 1.1,
        maxNewTokens: 512,
        promptTokens: 24,
        generatedTokens: 12,
        tokensPerSec: 18.5,
        ttftMs: 120,
        totalMs: 650,
        seed: 42,
      },
    })
  );
  return { conv, nodes };
}

test('JSON export/import round-trip and collision ID regeneration', () => {
  const { conv, nodes } = sampleTree();
  const json = exportConversationsJson([conv], nodes);

  // Import with colliding IDs -> regenerates fresh IDs cleanly
  const imported = parseAndValidateJsonImport(
    json,
    new Set(['c_orig']),
    new Set(['n1', 'n2'])
  );
  assert.equal(imported.conversations.length, 1);
  assert.equal(imported.nodes.length, 2);
  assert.notEqual(imported.conversations[0].id, 'c_orig');
  assert.notEqual(imported.nodes[0].id, 'n1');
  assert.equal(imported.nodes[1].parentId, imported.nodes[0].id);
  assert.equal(imported.conversations[0].activeLeafId, imported.nodes[1].id);
  assert.equal(imported.nodes[1].metadata?.doSample, true);
  assert.equal(imported.nodes[1].metadata?.topK, 40);
  assert.equal(imported.nodes[1].metadata?.seed, 42);
});

test('JSON import rejects prototype pollution, cycles, and broken references', () => {
  assert.throws(
    () => parseAndValidateJsonImport('{"__proto__": {"polluted": true}}'),
    /prototype-pollution/i
  );

  const { conv, nodes } = sampleTree();
  // Create a cycle: n1.parentId = n2, n2.childIds = [n1]
  const cyclicNodes = [
    { ...nodes.n1, parentId: 'n2' },
    { ...nodes.n2, childIds: ['n1'] },
  ];
  const cyclicBundle = JSON.stringify({
    version: 1,
    exportedAt: new Date().toISOString(),
    app: 'Null AI',
    conversations: [conv],
    nodes: cyclicNodes,
  });
  assert.throws(() => parseAndValidateJsonImport(cyclicBundle), /Cycle|rootNodeId/);

  // Broken reference
  const brokenBundle = JSON.stringify({
    version: 1,
    exportedAt: new Date().toISOString(),
    app: 'Null AI',
    conversations: [conv],
    nodes: [nodes.n1], // missing n2
  });
  assert.throws(() => parseAndValidateJsonImport(brokenBundle), /Broken|Invalid/);

  // Broken selectedChildByParent target
  const badSelectionConv = {
    ...conv,
    selectedChildByParent: { ...conv.selectedChildByParent, n1: 'missing_child' },
  };
  const badSelectionBundle = JSON.stringify({
    version: 1,
    exportedAt: new Date().toISOString(),
    app: 'Null AI',
    conversations: [badSelectionConv],
    nodes: [nodes.n1, nodes.n2],
  });
  assert.throws(() => parseAndValidateJsonImport(badSelectionBundle), /Invalid selectedChildByParent/);
});

test('Markdown export/import round-trip creates linear conversation', () => {
  const { conv, nodes } = sampleTree();
  const md = exportActiveBranchMarkdown(conv, nodes);
  assert.ok(md.includes('## User'));
  assert.ok(md.includes('### Thinking'));
  assert.ok(md.includes('### Answer'));

  const imported = importMarkdownAsLinearConversation(md);
  assert.equal(imported.nodes.length, 2);
  assert.equal(imported.nodes[0].role, 'user');
  assert.equal(imported.nodes[1].role, 'assistant');
  assert.equal(imported.nodes[1].thinking, '3*6=18');
  assert.equal(imported.nodes[1].answer, '18');
});

test('MiniSearch indexes titles, user prompts, and answers with highlights', () => {
  const { conv, nodes } = sampleTree();
  const index = buildSearchIndex([conv], nodes);
  const hits = runSearch(index, 'pencils');
  assert.ok(hits.length >= 1);
  const segs = splitHighlightSegments(hits[0].snippet, hits[0].terms);
  assert.ok(segs.some((s) => s.highlight));
});

test('JSON import rejects orphan root nodes and Markdown import clamps long titles for JSON round-trip', () => {
  const { conv, nodes } = sampleTree();
  const orphanRoot: ChatNode = {
    id: 'orphan_root',
    conversationId: conv.id,
    parentId: null,
    childIds: [],
    role: 'user',
    rawContent: 'Hidden orphan root',
    thinking: '',
    answer: 'Hidden orphan root',
    status: 'complete',
    createdAt: 1003,
  };
  const orphanBundle = JSON.stringify({
    version: 1,
    exportedAt: new Date().toISOString(),
    app: 'Null AI',
    conversations: [conv],
    nodes: [nodes.n1, nodes.n2, orphanRoot],
  });
  assert.throws(() => parseAndValidateJsonImport(orphanBundle), /Orphan root node/);

  const longTitle = 'A'.repeat(420);
  const longMd = `# ${longTitle}\n\n## User\n\nHi\n\n## Assistant\n\n### Answer\n\nHello`;
  const mdImported = importMarkdownAsLinearConversation(longMd);
  assert.equal(mdImported.conversation.title.length, 300);

  const reExported = exportConversationsJson([mdImported.conversation], {
    [mdImported.nodes[0].id]: mdImported.nodes[0],
    [mdImported.nodes[1].id]: mdImported.nodes[1],
  });
  const roundTripped = parseAndValidateJsonImport(reExported);
  assert.equal(roundTripped.conversations[0].title.length, 300);

  const segs = splitHighlightSegments('pencils and pen', ['pen', 'pencils']);
  const highlighted = segs.filter((s) => s.highlight).map((s) => s.text);
  assert.deepEqual(highlighted, ['pencils', 'pen']);
});
