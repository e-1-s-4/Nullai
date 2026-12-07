/* Null AI Service Worker — caches app shell & static assets only.
   Model weights live in OPFS and are NEVER precached or intercepted here. */

const BASE_PATH = self.location.pathname.replace(/\/sw\.js$/, '');
const withBase = (p) => `${BASE_PATH}${p.startsWith('/') ? p : `/${p}`}`;

const CACHE_NAME = 'null-ai-shell-v10';
const APP_SHELL_URLS = [
  withBase('/'),
  withBase('/diagnostics/'),
  withBase('/about/'),
  withBase('/404.html'),
  withBase('/manifest.json'),
  withBase('/icon.svg'),
  withBase('/pwa-192x192.png'),
  withBase('/pwa-512x512.png'),
  withBase('/pwa-maskable-512x512.png'),
  withBase('/apple-touch-icon.png'),
  withBase('/favicon-32x32.png'),
  withBase('/favicon.ico'),
  withBase('/fixtures/diagnostics-fixtures.json'),
  withBase('/fixtures/full-logits.bin'),
  withBase('/fixtures/diagnostics-fixtures-boris-2.json'),
  withBase('/fixtures/full-logits-boris-2.bin'),
  withBase('/fixtures/diagnostics-fixtures-klm-1.6.json'),
  withBase('/fixtures/full-logits-klm-1.6.bin'),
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
  // Never intercept cross-origin downloads (Hugging Face, CORS tool APIs)
  if (url.origin !== self.location.origin) {
    return;
  }

  // Never intercept requests outside this app's base path
  if (BASE_PATH && url.pathname !== BASE_PATH && !url.pathname.startsWith(`${BASE_PATH}/`)) {
    return;
  }

  // Never intercept Next.js dev HMR endpoints, hot-update manifests, or API routes
  if (
    url.pathname.startsWith(withBase('/_next/webpack-hmr')) ||
    url.pathname.includes('hot-update') ||
    url.pathname.startsWith(withBase('/api/'))
  ) {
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
          if (!url.pathname.endsWith('/')) {
            const withTrailing = await caches.match(`${url.origin}${url.pathname}/`, {
              ignoreSearch: true,
            });
            if (withTrailing) return withTrailing;
          }
          const root = await caches.match(withBase('/'));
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
