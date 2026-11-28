/* Null AI Service Worker — caches app shell & static assets only.
   Model weights live in OPFS and are NEVER precached or intercepted here. */

const CACHE_NAME = 'null-ai-shell-v1';
const APP_SHELL_URLS = [
  '/',
  '/index.txt',
  '/diagnostics',
  '/diagnostics.txt',
  '/about',
  '/about.txt',
  '/manifest.json',
  '/icon.svg',
  '/pwa-192x192.png',
  '/pwa-512x512.png',
  '/apple-touch-icon.png',
  '/favicon-32x32.png',
  '/fixtures/diagnostics-fixtures.json',
  '/fixtures/full-logits.bin',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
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
      )
      .then(() => {
        if (!self.registration.active) {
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
              if (resp.ok && resp.type === 'basic') {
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

  // Skip range requests or non-HTTP(S)
  if (req.headers.has('range')) return;

  // Navigation requests: network-first with offline cache fallback
  if (req.mode === 'navigate') {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp.ok) {
            const copy = resp.clone();
            caches.open(CACHE_NAME).then((c) => c.put(req, copy));
          }
          return resp;
        })
        .catch(async () => {
          const cached = await caches.match(req, { ignoreSearch: true });
          if (cached) return cached;
          const root = await caches.match('/');
          return root || new Response('Offline', { status: 503 });
        })
    );
    return;
  }

  // Static app assets (_next/static, fonts, fixtures, icons, RSC .txt): cache-first with ignoreSearch offline fallback
  event.respondWith(
    caches.match(req, { ignoreSearch: false }).then(async (cached) => {
      if (cached) {
        return cached;
      }
      try {
        const resp = await fetch(req);
        if (resp.ok && resp.type === 'basic') {
          const copy = resp.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, copy));
        }
        return resp;
      } catch {
        const ignoreSearchMatch = await caches.match(req, { ignoreSearch: true });
        return ignoreSearchMatch || new Response('Offline', { status: 503 });
      }
    })
  );
});
