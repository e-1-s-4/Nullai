# Privacy & Security Architecture

> **Your AI. Your device. Your data.**

## 1. Zero Cloud Inference & Zero Telemetry
- Null AI is a 100% static web application (`output: 'export'`). There is no application backend, no server-side API route, no analytics, no error reporting SDK, and no account system.
- All tokenization, neural network forward passes (WebGPU WGSL or WebAssembly CPU fallback), KV caching, conversation branching, and full-text search execute locally inside your browser.
- Prompts, `<think>` traces, answers, system prompts, and settings never leave your device unless you explicitly opt in to an external Internet Tool.

## 2. Honest Network Boundary Disclosure
1. **Static Host Access:** When visiting the site online, your static host (e.g., GitHub Pages, Cloudflare Pages, Netlify) observes standard HTTP headers.
2. **User-Initiated Model Downloads:** Downloading any pinned model (`Boris-2-Think`, `Boris-2`, `KLM 1.6`, or `KLM 1.6 Chat`) fetches weights directly from Hugging Face (`https://huggingface.co`, `https://*.huggingface.co`, and `https://*.hf.co`) into OPFS and verifies SHA-256 checksums locally.
3. **Optional Internet Tools (OFF by default):**
   - `Calculator` and `Clock / timezone` run 100% locally with zero network requests.
   - `Web search` (`en.wikipedia.org`, `api.duckduckgo.com`), `Read web pages` (`en.wikipedia.org` / browser direct fetch validated by `lib/tools/ssrf-guard.ts`), and `Weather forecast` (`geocoding-api.open-meteo.com`, `api.open-meteo.com`) are **disabled by default**. When explicitly enabled in Settings, requests go directly from your browser to those APIs (subject to browser CORS).
4. **Browser-Managed Traffic:** Standard browser TLS/OCSP/DNS or extension traffic operates independently of Null AI.

Once a model is cached in OPFS and optional Internet Tools remain off, Null AI makes **zero** outbound network requests during inference, search, diagnostics, or offline sessions.

## 3. Content Security Policy (CSP)
Enforced via `<meta http-equiv="Content-Security-Policy">` in `app/layout.tsx` (active on all static hosts including GitHub Pages, which ignores `public/_headers`):
```
default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co https://en.wikipedia.org https://*.wikipedia.org https://api.duckduckgo.com https://geocoding-api.open-meteo.com https://api.open-meteo.com; worker-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self';
```
Additionally, `public/_headers` provides full HTTP response headers (for hosts that honor `_headers`, such as Cloudflare Pages and Netlify; ignored by GitHub Pages):
- Adding `frame-ancestors 'none'` (browsers ignore `frame-ancestors` in `<meta>` CSP), `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `X-Content-Type-Options: nosniff`, `Permissions-Policy`, `COOP/COEP`, and `Content-Type: application/wasm` for `/*.wasm`.
- `'wasm-unsafe-eval'` permits compiling the bundled WebAssembly SIMD kernel module without enabling `eval()`.
- Single-threaded WASM (`shared=false`) avoids requiring `COOP`/`COEP` headers, preserving Hugging Face CDN compatibility and static hosting across GitHub Pages, Cloudflare Pages, and Netlify.

## 4. Bundled Assets & Markdown Sanitization
- Fonts (`@fontsource/plus-jakarta-sans`, `@fontsource/jetbrains-mono`), KaTeX styles/fonts, `highlight.js`, and icons are bundled locally (zero external CDNs).
- `components/MarkdownContent.tsx` applies `rehype-sanitize`, blocks external `<img>` auto-fetches (rendering text links instead), rejects protocol-relative `//` and unsafe URI schemes (`javascript:`, `data:`) as inert `<span>` elements, and isolates `ssrf-guard.ts` checks on URL tool inputs.

## 5. Local Data Control
- **Per-model cache wipe:** Removes OPFS weights for individual or all models while keeping chat history intact.
- **Full wipe (`Delete all data`):** Clears IndexedDB stores, OPFS model files, `localStorage`, and `null-ai-shell-*` Cache Storage entries after explicit two-step confirmation.
