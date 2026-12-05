const rawBasePath =
  process.env.NEXT_PUBLIC_BASE_PATH ??
  (process.env.GITHUB_PAGES === 'true' ? '/Nullai' : '');

export const BASE_PATH = rawBasePath
  .trim()
  .replace(/\/+$/, '')
  .replace(/^\/$/, '');

export function withBasePath(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${BASE_PATH}${normalized}`;
}
