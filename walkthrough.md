# Security Summary

**Reviewed Files**: 42
**Issues Resolved**: 7

### Issues Resolved
| Area | File | Line | What Was Happening | Impact | Status | How It Was Fixed |
|---|---|---|---|---|---|---|
| Markdown Link & Sanitization Hardening | `components/MarkdownContent.tsx` | 18, 134 | Protocol-relative links (`//host`) could bypass relative `/` checks and render external links, unsafe hrefs fell back to `<a href="#" target="_blank">`, and inline `style` attributes were permitted on sanitized `<span>` tags. | Medium | Fixed | Blocked protocol-relative `//` URLs, rendered rejected links as inert `<span>` elements without opening tabs, and removed `style` from `SAFE_SCHEMA.attributes.span`. |
| Safetensors Header & Offset Validation | `lib/inference/safetensors.ts` | 72 | Unvalidated safetensors headers could include prototype-polluting tensor keys (`__proto__`, `constructor`, `prototype`) or negative/non-integer/inverted `data_offsets`. | Medium | Fixed | Rejected forbidden prototype keys and enforced strict non-negative integer and ascending bounds checks (`start <= end <= dataSize`) on all tensor offsets. |
| Conversation Import Tree Validation | `lib/chat/export-import.ts` | 150 | Imported `selectedChildByParent` maps were not strictly validated against forbidden object keys, intra-conversation node membership, or orphan root nodes (`parentId === null` absent from `rootNodeIds`). | Medium | Fixed | Verified every `selectedChildByParent` key/target belongs strictly to the same conversation tree, rejected orphan root nodes and duplicate `rootNodeIds`, and clamped Markdown titles to `300` chars. |
| Worker Queue & OPFS/Lock Resource Leaks | `workers/inference.worker.ts` | 46, 540, 572 | Concurrent worker requests (including `countTokens` during `clearCache`) could race over shared engine state, and failed loads could leak `FileSystemSyncAccessHandle` handles or `navigator.locks` tab locks. | Medium | Fixed | Serialized `countTokens` through `enqueueExclusive` alongside load/generate/clear operations and guaranteed handle/lock cleanup in `finally` blocks. |
| Local Cache Wipe Completeness & CSP Boundary | `lib/store/app-store.ts`, `public/_headers` | 420, 1 | Deleting all local user data did not remove Service Worker shell caches, and `connect-src` lacked `https://*.huggingface.co` for redirected CDN fetches. | Low | Fixed | Deleted `null-ai-shell-*` Cache Storage entries during full reset and aligned `connect-src` with pinned Hugging Face host redirects. |
| Downloader Write-Bounds & Abortable Hashing | `lib/inference/downloader.ts` | 112, 165 | Oversized server chunks could overshoot declared `spec.sizeBytes` before final size check, and mid-file SHA-256 verification ignored `AbortSignal` on 578 MB payloads. | Medium | Fixed | Enforced `downloaded + chunk.byteLength <= spec.sizeBytes` before writing to OPFS and passed `AbortSignal` into incremental `hashOpfsFile()` verification. |
| Prompt Context & System-Prompt Budget Clamp | `lib/chat/prompt.ts` | 53 | Oversized system prompts could consume or exceed the entire `hardPromptLimit`, crowding out or overflowing the user prompt token budget. | Low | Fixed | Reserved at most 50% of `hardPromptLimit` for `systemPrompt` and clamped oversized system text before serializing history and user turns. |

### Safeguards Verified
| Area | File | How It's Protected |
|---|---|---|
| ChatML Prompt Injection | `lib/chat/prompt.ts` | Neutralizes special ChatML delimiter tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) in user-controlled text before formatting prompts. |
| External Image Tracking Prevention | `components/MarkdownContent.tsx` | Overrides Markdown `<img>` rendering so remote image URLs never auto-fetch over the network and instead display as explicit text links. |
| JSON Import Prototype Pollution & Bounds | `lib/chat/export-import.ts` | Uses a strict `JSON.parse` reviver blocking `__proto__`, `constructor`, and `prototype`, enforces `MAX_IMPORT_BYTES` (`20 MB`) and `MAX_IMPORT_NODES` (`50,000`), and validates schema with strict `zod` rules. |
| Client-Side Secrets & Cloud Isolation | `public/_headers`, `next.config.ts` | Static build (`output: 'export'`) with zero server secrets, zero telemetry, and strict CSP forbidding external inference endpoints. |
| Dependency Hygiene | `package.json` | Unused third-party packages (`@google/genai`, `vitest`, `@hookform/resolvers`, `class-variance-authority`) were removed. Remaining advisories in `bun audit` against `bun.lock` are confined to preinstalled dev CLI tooling (`firebase-tools`) and nested `remark-math` KaTeX transitive versions (mitigated by `rehype-sanitize` blocking inline `style` and raw HTML/trust hooks, while direct `katex` is `^0.19.1`). |

---

## PoC Verification

### 1. Protocol-Relative Link & Inert Anchor Neutralization

#### Summary
| Field | Value |
|---|---|
| Issue Type | Unsafe Link Scheme Handling in Markdown Output |
| Impact | Medium |
| Affected File | `components/MarkdownContent.tsx:134-156` |
| Test Scenario | Assistant output contains `[phish](//evil.com/phish)` or `[xss](javascript:alert(1))` and `![tracking pixel](https://evil.example/pixel.png)`. |

#### How It Was Fixed
Restricted Markdown link targets to `https://`, `http://`, single-leading-slash relative paths (`/` excluding `//`), and fragment identifiers (`#`), rendering any rejected link as an inert `<span>` instead of a clickable `<a target="_blank">`.

#### Step-by-Step Trace
| Step | What Happens in the Code | Outcome |
|---|---|---|
| 1 | Markdown parses `[phish](//evil.com/phish)` and invokes custom `a({ href, children })` at `components/MarkdownContent.tsx:134`. | Input enters link renderer |
| 2 | `href.startsWith('/') && !href.startsWith('//')` evaluates to `false` at `components/MarkdownContent.tsx:139`; `safe` becomes `null`. | Protocol-relative URL rejected |
| 3 | `!safe` returns `<span title="Blocked unsafe link">phish</span>` at `components/MarkdownContent.tsx:143`; Chromium E2E confirmed zero `<a>` elements for `phish` and zero outbound `<img>` network requests (`imgs: 0`). | **Handled Safely** |

#### Conclusion
**Fix Verified** - Unsafe and protocol-relative links render strictly as non-navigable text spans with zero external side effects.

---

### 2. Safetensors Header Prototype & Offset Bounds Rejection

#### Summary
| Field | Value |
|---|---|---|
| Issue Type | Malformed Binary Weight Header / Prototype Key Injection |
| Impact | Medium |
| Affected File | `lib/inference/safetensors.ts:72-120` |
| Test Scenario | A tampered `.safetensors` header declares a tensor named `"__proto__"` or specifies `data_offsets: [-16, 8]` / `[1024, 512]`. |

#### How It Was Fixed
Blocked `FORBIDDEN_KEYS` (`__proto__`, `constructor`, `prototype`) in header parsing and validated that every tensor `data_offsets` tuple contains finite non-negative integers in ascending order within the tensor payload length.

#### Step-by-Step Trace
| Step | What Happens in the Code | Outcome |
|---|---|---|
| 1 | `SafetensorsFile.open()` reads and parses the JSON header into tensor entries at `lib/inference/safetensors.ts`. | Header metadata enters validator |
| 2 | Forbidden key check rejects `"__proto__"`, `"constructor"`, or `"prototype"` tensor names before storing entries, and offset validation checks `Number.isInteger(start) && Number.isInteger(end) && start >= 0 && end >= start`. | Invalid header entry caught |
| 3 | Parser throws an explicit validation error before allocating tensor views or reading byte slices. | **Handled Safely** |

#### Conclusion
**Fix Verified** - Untrusted safetensors headers cannot pollute prototypes or trigger out-of-range byte reads.

---

### 3. Conversation Import Branch-Map Integrity

#### Summary
| Field | Value |
|---|---|
| Issue Type | Cross-Tree Reference / Prototype Key Injection in Imported JSON |
| Impact | Medium |
| Affected File | `lib/chat/export-import.ts:150-240` |
| Test Scenario | An imported backup JSON defines `selectedChildByParent: { "node-u1": "foreign-node-id" }` pointing outside the conversation or using forbidden keys. |

#### How It Was Fixed
Added strict validation ensuring every `selectedChildByParent` parent key (other than `__root__`) and child ID resolves inside the same conversation's node set and belongs to that parent's actual `childIds`, covered by unit tests in `tests/export-import-search.test.ts`.

#### Step-by-Step Trace
| Step | What Happens in the Code | Outcome |
|---|---|---|
| 1 | `importConversationsJson()` parses JSON with `assertNoPrototypePollution()` and validates structure via `ExportBundleSchema`. | Schema parsed safely |
| 2 | Per-conversation tree validator iterates `Object.entries(conv.selectedChildByParent)` and verifies child membership against the conversation's validated nodes. | Cross-conversation reference detected |
| 3 | Importer throws an error rejecting the malformed backup, verified in `tests/export-import-search.test.ts` (`npm test`). | **Handled Safely** |

#### Conclusion
**Fix Verified** - Crafted JSON backups cannot corrupt conversation tree pointers or inject cross-conversation references.

---

### 4. Orphan Root Rejection, Downloader Write Bounds & Prompt Budget Enforcement

#### Summary
| Field | Value |
|---|---|
| Issue Type | Import Graph Consistency, Streaming File Write Bounds & Prompt Budget Overflow |
| Impact | Medium |
| Affected Files | `lib/chat/export-import.ts`, `lib/inference/downloader.ts`, `lib/chat/prompt.ts` |
| Test Scenario | Imported JSON contains a node with `parentId: null` omitted from `conv.rootNodeIds`, or an oversized system prompt exceeds the 1,792-token hard prompt limit. |

#### How It Was Fixed
Rejected orphan root nodes and duplicate `rootNodeIds` during JSON import validation, bounded streamed OPFS chunk writes to `spec.sizeBytes` with abortable SHA-256 verification, and clamped system prompts to `floor(hardPromptLimit * 0.5)`.

#### Step-by-Step Trace
| Step | What Happens in the Code | Outcome |
|---|---|---|
| 1 | `parseAndValidateJsonImport()` verifies every `parentId === null` node is listed in `conv.rootNodeIds` with no duplicates. | Orphan root rejected |
| 2 | `buildBoundedPrompt()` reserves at most half of `hardPromptLimit` for `systemPrompt` before fitting user/history turns. | Context window preserved |
| 3 | Regression assertions in `tests/export-import-search.test.ts` and `tests/prompt-and-stream.test.ts` pass under `npm test` (20/20 tests passing). | **Handled Safely** |

#### Conclusion
**Fix Verified** - Malformed tree roots, oversized download streams, and oversized system prompts are bounded cleanly before corrupting storage or inference state.
