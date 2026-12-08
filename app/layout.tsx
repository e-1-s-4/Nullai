import type { Metadata, Viewport } from 'next';
import '@fontsource/plus-jakarta-sans/400.css';
import '@fontsource/plus-jakarta-sans/500.css';
import '@fontsource/plus-jakarta-sans/600.css';
import '@fontsource/plus-jakarta-sans/700.css';
import '@fontsource/jetbrains-mono/400.css';
import '@fontsource/jetbrains-mono/500.css';
import 'katex/dist/katex.min.css';
import './globals.css';
import { withBasePath } from '../lib/base-path';

export const viewport: Viewport = {
  themeColor: [
    { media: '(prefers-color-scheme: light)', color: '#fafafa' },
    { media: '(prefers-color-scheme: dark)', color: '#0c0d10' },
  ],
  width: 'device-width',
  initialScale: 1,
};

export const metadata: Metadata = {
  title: 'Null AI — Local Browser Inference',
  description: 'Your AI. Your device. Your data. Private, offline-capable AI chat powered by Boris-2-Think, Boris-2, KLM 1.6, and KLM 1.6 Chat in your browser.',
  manifest: withBasePath('/manifest.json'),
  appleWebApp: {
    capable: true,
    statusBarStyle: 'default',
    title: 'Null AI',
  },
  icons: {
    icon: [
      { url: withBasePath('/icon.svg'), type: 'image/svg+xml' },
      { url: withBasePath('/favicon-32x32.png'), sizes: '32x32', type: 'image/png' },
    ],
    apple: withBasePath('/apple-touch-icon.png'),
  },
  openGraph: {
    title: 'Null AI — Local Browser Inference',
    description: 'Your AI. Your device. Your data. Powered locally by Boris-2-Think, Boris-2, KLM 1.6, and KLM 1.6 Chat.',
    type: 'website',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'Null AI — Local Browser Inference',
    description: 'Your AI. Your device. Your data. Powered locally by Boris-2-Think, Boris-2, KLM 1.6, and KLM 1.6 Chat.',
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  const isDev = process.env.NODE_ENV !== 'production';
  const scriptSrc = isDev
    ? "script-src 'self' 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval'"
    : "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'";
  const connectSrc = isDev
    ? "connect-src 'self' ws: wss: https://huggingface.co https://*.huggingface.co https://*.hf.co https://en.wikipedia.org https://*.wikipedia.org https://api.duckduckgo.com https://geocoding-api.open-meteo.com https://api.open-meteo.com"
    : "connect-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co https://en.wikipedia.org https://*.wikipedia.org https://api.duckduckgo.com https://geocoding-api.open-meteo.com https://api.open-meteo.com";
  const cspContent = `default-src 'self'; ${scriptSrc}; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; ${connectSrc}; worker-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self';`;

  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <meta httpEquiv="Content-Security-Policy" content={cspContent} />
      </head>
      <body className="antialiased selection:bg-zinc-200 dark:selection:bg-zinc-800" suppressHydrationWarning>
        {children}
      </body>
    </html>
  );
}
