'use client';

import React from 'react';
import { ThemeProvider } from '../components/ThemeProvider';
import { Sidebar } from '../components/Sidebar';
import { ChatWorkspace } from '../components/ChatWorkspace';
import { SettingsModal } from '../components/SettingsModal';
import { SearchModal } from '../components/SearchModal';

export default function HomePage() {
  return (
    <ThemeProvider>
      <div className="flex h-dvh w-full overflow-hidden bg-[var(--bg-canvas)] text-[var(--text-primary)]">
        <Sidebar />
        <ChatWorkspace />
      </div>
      <SettingsModal />
      <SearchModal />
    </ThemeProvider>
  );
}
