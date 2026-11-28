import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.resolve(__dirname, 'out');
const PORT = Number.parseInt(process.env.PORT || '3000', 10) || 3000;
const HOST = process.env.HOST || '0.0.0.0';

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.wasm': 'application/wasm',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.ttf': 'font/ttf',
  '.bin': 'application/octet-stream',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
};

function safeResolve(relPath) {
  const normalized = path.posix.normalize('/' + relPath).replace(/^\/+/, '');
  const resolved = path.resolve(OUT_DIR, normalized);
  if (resolved !== OUT_DIR && !resolved.startsWith(OUT_DIR + path.sep)) {
    return null;
  }
  return resolved;
}

function isRegularFile(filePath) {
  try {
    return fs.statSync(filePath).isFile();
  } catch {
    return false;
  }
}

function resolveOutFile(urlPathname) {
  let decoded;
  try {
    decoded = decodeURIComponent(urlPathname);
  } catch {
    return null;
  }

  const cleanPath = decoded.replace(/\/+$/, '') || '/';
  const candidates =
    cleanPath === '/'
      ? ['index.html']
      : [
          cleanPath.slice(1),
          `${cleanPath.slice(1)}.html`,
          path.posix.join(cleanPath.slice(1), 'index.html'),
        ];

  for (const candidate of candidates) {
    const resolved = safeResolve(candidate);
    if (resolved && isRegularFile(resolved)) {
      return resolved;
    }
  }
  return null;
}

function sendFile(req, res, filePath, statusCode) {
  const ext = path.extname(filePath).toLowerCase();
  const rel = path.relative(OUT_DIR, filePath).replace(/\\/g, '/');
  const contentType = MIME_TYPES[ext] || 'application/octet-stream';

  let cacheControl = 'public, max-age=3600';
  if (rel === 'sw.js' || ext === '.html') {
    cacheControl = 'no-cache';
  } else if (rel.startsWith('_next/static/')) {
    cacheControl = 'public, max-age=31536000, immutable';
  }

  const stat = fs.statSync(filePath);
  res.writeHead(statusCode, {
    'Content-Type': contentType,
    'Content-Length': stat.size,
    'Cache-Control': cacheControl,
    'X-Content-Type-Options': 'nosniff',
    'Referrer-Policy': 'no-referrer',
  });

  if (req.method === 'HEAD') {
    res.end();
    return;
  }

  const stream = fs.createReadStream(filePath);
  stream.on('error', () => {
    if (!res.headersSent) {
      res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
    }
    res.end('Internal Server Error');
  });
  stream.pipe(res);
}

const server = http.createServer((req, res) => {
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Method Not Allowed');
    return;
  }

  const reqUrl = new URL(req.url || '/', 'http://localhost');
  const filePath = resolveOutFile(reqUrl.pathname);

  if (filePath) {
    sendFile(req, res, filePath, 200);
    return;
  }

  const ext = path.extname(reqUrl.pathname).toLowerCase();
  if (!ext || ext === '.html') {
    const notFoundPath = safeResolve('404.html');
    if (notFoundPath && isRegularFile(notFoundPath)) {
      sendFile(req, res, notFoundPath, 404);
      return;
    }
  }

  res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end('Not Found');
});

server.listen(PORT, HOST, () => {
  console.log(`Null AI static server listening on http://${HOST}:${PORT}`);
});

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    server.close(() => process.exit(0));
  });
}
