import React from 'react';

export function NullMark({ className = 'w-5 h-5' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <circle cx="12" cy="12" r="7.25" stroke="currentColor" strokeWidth="1.9" />
      <line
        x1="18.2"
        y1="5.8"
        x2="5.8"
        y2="18.2"
        stroke="currentColor"
        strokeWidth="1.9"
        strokeLinecap="round"
      />
    </svg>
  );
}
