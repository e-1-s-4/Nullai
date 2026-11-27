/* Null AI Service Worker — caches app shell & static assets only.
   Model weights live in OPFS and are NEVER precached or intercepted here. */

const CACHE_NAME = 'null-ai-shell-v1';
const APP_SHELL_URLS = [
  '/',
  '/diagnostics',
  '/about',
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
  if (event.data && event.data.type === 'SKIP_WAITING') {
    self.skipWaiting();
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

  // Static app assets (_next/static, fonts, fixtures, icons): cache-first, background revalidate
  event.respondWith(
    caches.match(req, { ignoreSearch: false }).then((cached) => {
      if (cached) {
        return cached;
      }
      return fetch(req).then((resp) => {
        if (resp.ok && resp.type === 'basic') {
          const copy = resp.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, copy));
        }
        return resp;
      });
    })
  );
});
