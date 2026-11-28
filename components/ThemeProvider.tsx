'use client';

import React, { useEffect } from 'react';
import { MotionConfig } from 'motion/react';
import { useAppStore } from '../lib/store/app-store';

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const bootstrap = useAppStore((s) => s.bootstrap);
  const settings = useAppStore((s) => s.settings);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  useEffect(() => {
    const root = document.documentElement;
    const media = window.matchMedia('(prefers-color-scheme: dark)');

    const applyTheme = () => {
      const dark =
        settings.theme === 'dark' || (settings.theme === 'system' && media.matches);
      root.classList.toggle('dark', dark);
    };

    applyTheme();
    media.addEventListener('change', applyTheme);

    root.setAttribute('data-accent', settings.accent);
    const px = settings.fontSize === 'sm' ? '14px' : settings.fontSize === 'lg' ? '16px' : '15px';
    root.style.setProperty('--chat-font-size', px);

    return () => media.removeEventListener('change', applyTheme);
  }, [settings.theme, settings.accent, settings.fontSize]);

  useEffect(() => {
    const mq = window.matchMedia('(min-width: 768px)');
    const onChange = (e: MediaQueryListEvent) => {
      if (!e.matches) {
        useAppStore.getState().setSidebarOpen(false);
      }
    };
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  return <MotionConfig reducedMotion="user">{children}</MotionConfig>;
}
