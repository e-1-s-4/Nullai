import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || '0.0.0.0';
const OUT_DIR = path.resolve(process.cwd(), 'out');
const RAW_BASE =
  process.env.NEXT_PUBLIC_BASE_PATH ??
  (process.env.GITHUB_PAGES === 'true' ? '/Nullai' : '');
const BASE_PATH = RAW_BASE.trim().replace(/\/+$/, '').replace(/^\/$/, '');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.wasm': 'application/wasm',
  '.bin': 'application/octet-stream',
};

function resolveFile(reqPathname) {
  let pathname = reqPathname;
  if (BASE_PATH) {
    if (pathname === BASE_PATH || pathname === `${BASE_PATH}/`) {
      pathname = '/';
    } else if (pathname.startsWith(`${BASE_PATH}/`)) {
      pathname = pathname.slice(BASE_PATH.length);
    } else {
      return null;
    }
  }

  let decoded;
  try {
    decoded = decodeURIComponent(pathname);
  } catch {
    return null;
  }

  const normalized = path.posix.normalize(decoded);
  const rel = normalized.replace(/^\/+/, '');
  const candidates = [];

  if (!rel) {
    candidates.push(path.join(OUT_DIR, 'index.html'));
  } else {
    candidates.push(path.join(OUT_DIR, rel));
    if (!path.extname(rel)) {
      candidates.push(path.join(OUT_DIR, `${rel}.html`));
      candidates.push(path.join(OUT_DIR, rel, 'index.html'));
    }
  }

  for (const candidate of candidates) {
    const resolved = path.resolve(candidate);
    if (resolved !== OUT_DIR && !resolved.startsWith(`${OUT_DIR}${path.sep}`)) {
      continue;
    }
    try {
      const stat = fs.statSync(resolved);
      if (stat.isFile()) return resolved;
    } catch {
      // try next candidate
    }
  }
  return null;
}

if (!fs.existsSync(OUT_DIR)) {
  console.error('Missing static export directory ./out. Run "npm run build" first.');
  process.exit(1);
}

const server = http.createServer((req, res) => {
  const method = req.method || 'GET';
  if (method !== 'GET' && method !== 'HEAD') {
    res.writeHead(405, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Method Not Allowed');
    return;
  }

  const reqUrl = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
  if (BASE_PATH && (reqUrl.pathname === '/' || reqUrl.pathname === BASE_PATH)) {
    res.writeHead(302, { Location: `${BASE_PATH}/` });
    res.end();
    return;
  }

  const filePath = resolveFile(reqUrl.pathname);
  if (filePath) {
    const ext = path.extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] || 'application/octet-stream';
    const headers = {
      'Content-Type': contentType,
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    };
    if (path.basename(filePath) === 'sw.js') {
      headers['Cache-Control'] = 'no-cache';
    }
    res.writeHead(200, headers);
    if (method === 'HEAD') {
      res.end();
      return;
    }
    fs.createReadStream(filePath).pipe(res);
    return;
  }

  const notFoundPath = path.join(OUT_DIR, '404.html');
  if (fs.existsSync(notFoundPath)) {
    res.writeHead(404, {
      'Content-Type': 'text/html; charset=utf-8',
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    });
    if (method === 'HEAD') {
      res.end();
      return;
    }
    fs.createReadStream(notFoundPath).pipe(res);
    return;
  }

  res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end('Not Found');
});

server.listen(PORT, HOST, () => {
  console.log(`Static export server listening on http://${HOST}:${PORT}${BASE_PATH || '/'}`);
});
