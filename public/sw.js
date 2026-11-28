/* Null AI Service Worker — caches app shell & static assets only.
   Model weights live in OPFS and are NEVER precached or intercepted here. */

const CACHE_NAME = 'null-ai-shell-v4';
const APP_SHELL_URLS = [
  '/',
  '/index.html',
  '/index.txt',
  '/diagnostics.html',
  '/diagnostics.txt',
  '/about.html',
  '/about.txt',
  '/404.html',
  '/manifest.json',
  '/icon.svg',
  '/pwa-192x192.png',
  '/pwa-512x512.png',
  '/pwa-maskable-512x512.png',
  '/apple-touch-icon.png',
  '/favicon-32x32.png',
  '/favicon.ico',
  '/fixtures/diagnostics-fixtures.json',
  '/fixtures/full-logits.bin',
];

function isNonHtmlAssetRequest(req, url) {
  const dest = req.destination;
  if (
    dest === 'script' ||
    dest === 'style' ||
    dest === 'worker' ||
    dest === 'font' ||
    dest === 'image'
  ) {
    return true;
  }
  return /\.(?:js|mjs|css|json|wasm|woff2?|ttf|png|svg|ico|bin|txt)$/i.test(url.pathname);
}

function isHtmlResponse(resp) {
  const ct = resp.headers.get('content-type') || '';
  return ct.toLowerCase().includes('text/html');
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    Promise.all([
      caches
        .open(CACHE_NAME)
        .then((cache) =>
          Promise.allSettled(
            APP_SHELL_URLS.map((url) =>
              fetch(url, { cache: 'reload' }).then((resp) => {
                if (resp.ok) return cache.put(url, resp);
              })
            )
          )
        ),
      caches.keys().then((keys) => keys.some((k) => k.startsWith('null-ai-shell-') && k !== CACHE_NAME)),
    ]).then(([, hadLegacyCache]) => {
      if (!self.registration.active || hadLegacyCache) {
        return self.skipWaiting();
      }
    })
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('message', (event) => {
  if (!event.data) return;
  if (event.data.type === 'SKIP_WAITING') {
    self.skipWaiting();
  } else if (event.data.type === 'CACHE_URLS' && Array.isArray(event.data.urls)) {
    const safeUrls = event.data.urls.filter(
      (u) => typeof u === 'string' && u.startsWith(self.location.origin)
    );
    if (safeUrls.length > 0) {
      event.waitUntil(
        caches.open(CACHE_NAME).then((cache) =>
          Promise.allSettled(
            safeUrls.map(async (u) => {
              const existing = await cache.match(u);
              if (existing) return;
              const resp = await fetch(u);
              if (resp.ok && resp.type === 'basic' && !isHtmlResponse(resp)) {
                await cache.put(u, resp);
              }
            })
          )
        )
      );
    }
  }
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  // Never intercept cross-origin model downloads (Hugging Face)
  if (url.origin !== self.location.origin) {
    return;
  }

  // Never intercept Next.js dev HMR endpoints or hot-update manifests
  if (url.pathname.startsWith('/_next/webpack-hmr') || url.pathname.includes('hot-update')) {
    return;
  }

  // Skip range requests
  if (req.headers.has('range')) return;

  // Navigation requests: network-first with offline cache fallback
  if (req.mode === 'navigate') {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp.ok && isHtmlResponse(resp)) {
            const copy = resp.clone();
            caches.open(CACHE_NAME).then((c) => c.put(req, copy));
          }
          return resp;
        })
        .catch(async () => {
          const cached = await caches.match(req, { ignoreSearch: true });
          if (cached) return cached;
          const cleanPath = url.pathname.replace(/\/$/, '');
          if (cleanPath && !cleanPath.endsWith('.html')) {
            const htmlMatch = await caches.match(`${cleanPath}.html`);
            if (htmlMatch) return htmlMatch;
          }
          const root = (await caches.match('/index.html')) || (await caches.match('/'));
          return root || new Response('Offline', { status: 503 });
        })
    );
    return;
  }

  // Static app assets: cache-first, rejecting mismatched HTML responses for JS/CSS/WASM/JSON
  const expectNonHtml = isNonHtmlAssetRequest(req, url);
  event.respondWith(
    caches.match(req, { ignoreSearch: false }).then(async (cached) => {
      if (cached && !(expectNonHtml && isHtmlResponse(cached))) {
        return cached;
      }
      try {
        const resp = await fetch(req);
        if (resp.ok && resp.type === 'basic' && !(expectNonHtml && isHtmlResponse(resp))) {
          const copy = resp.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, copy));
        }
        return resp;
      } catch {
        const ignoreSearchMatch = await caches.match(req, { ignoreSearch: true });
        if (ignoreSearchMatch && !(expectNonHtml && isHtmlResponse(ignoreSearchMatch))) {
          return ignoreSearchMatch;
        }
        return new Response('Offline', { status: 503 });
      }
    })
  );
});
