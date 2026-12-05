# Privacy & Security Architecture

> **Your AI. Your device. Your data.**

## 1. Zero Cloud Inference & Zero Telemetry
- Null AI is a 100% static web application (`output: 'export'`). There is no application backend, no database server, no analytics, no error reporting SDK, and no user account system.
- All tokenization, neural network forward passes (WebGPU WGSL or WebAssembly CPU fallback), KV caching, conversation branching, and full-text search execute locally inside your browser.
- Prompts, `<think>` traces, answers, system prompts, and settings never leave your device.

## 2. Honest Network Boundary Disclosure
Null AI does **not** claim invisible networking. The following ordinary HTTP metadata occurs outside Null AI's control:
1. **Static Host Access:** When you open the site for the first time (or check for app updates while online), your static web host (e.g., Cloudflare Pages, Netlify, GitHub Pages) observes standard HTTP request headers (IP address, user-agent, requested URL).
2. **Initial Model Download:** When you click **Download and start** on the first-run screen, the browser downloads the five pinned **Boris-2-Think** files (`580,996,179` bytes / `554.08 MiB`) directly from Hugging Face (`https://huggingface.co` and its redirect CDN `https://*.hf.co`). Hugging Face observes those file fetch requests.
3. **Browser-Managed Traffic:** Browser features (certificate OCSP/CRL checks, extension requests, OS DNS) operate independently of the web app.

Once the five model files are cached and SHA-256 verified in the browser's Origin Private File System (OPFS), Null AI makes **zero** network requests during chat, search, diagnostics, or offline sessions.

## 3. Content Security Policy (CSP)
Deployment headers are shipped in `public/_headers`:
```
Content-Security-Policy: default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co https://en.wikipedia.org https://*.wikipedia.org https://api.duckduckgo.com https://geocoding-api.open-meteo.com https://api.open-meteo.com; worker-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'; form-action 'self';
```
- **Why `'wasm-unsafe-eval'`?** Allows compiling the bundled WebAssembly F32 SIMD compute module (`lib/inference/wasm-gemv.ts`) without allowing JS `eval()`.
- **Why `'unsafe-inline'` in `script-src`?** Next.js static export (`output: 'export'`) emits inline React Server Component payload scripts (`self.__next_f.push(...)`) per route HTML file. All executable application modules are self-hosted from `'self'`.
- **Why no `COOP`/`COEP`?** Hugging Face CDN (`us.aws.cdn.hf.co`) does not emit `Cross-Origin-Resource-Policy: cross-origin` on `206 Partial Content` range responses. Requiring `COEP: require-corp` would block initial weight downloads in Chromium. Our WASM engine uses unshared linear memory (`shared=false`) and does not require `SharedArrayBuffer`.

## 4. Bundled Assets & Markdown Sanitization
- **Zero external CDNs:** Plus Jakarta Sans, JetBrains Mono, KaTeX CSS/fonts, highlight.js themes, and icons are bundled into the static output.
- **No external image leaks:** `components/MarkdownContent.tsx` uses `rehype-sanitize` (blocking scripts, iframes, forms, and event handlers) and overrides `<img>` rendering in model output so any external image URL renders as a harmless text link rather than automatically issuing an HTTP `GET` request.

## 5. Local Data Control
- **Model cache only (`Clear model cache`):** Removes OPFS weights (`null-ai/models/boris-2-think/<commit>/`) while keeping chats and settings intact.
- **Full wipe (`Delete all data`):** Deletes all IndexedDB conversations, nodes, and settings, clears OPFS model files, and removes runtime Cache Storage entries after explicit two-step confirmation.
