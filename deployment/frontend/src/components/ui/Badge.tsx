import React from 'react';

export type BadgeTone = 'neutral' | 'accent' | 'success' | 'warning' | 'danger' | 'glass';

interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  tone?: BadgeTone;
  dot?: boolean;
}

const TONE_STYLES: Record<BadgeTone, React.CSSProperties> = {
  neutral: {
    backgroundColor: 'var(--hig-subtle)',
    color: 'var(--hig-secondary)',
    border: '1px solid var(--hig-hairline)',
  },
  accent: {
    backgroundColor: 'var(--hig-accent-tint)',
    color: 'var(--hig-accent)',
    border: '1px solid rgba(0, 113, 227, 0.2)',
  },
  success: {
    backgroundColor: 'var(--hig-green-tint)',
    color: 'var(--hig-green-text)',
    border: '1px solid rgba(52, 199, 89, 0.25)',
  },
  warning: {
    backgroundColor: 'var(--hig-orange-tint)',
    color: 'var(--hig-orange-text)',
    border: '1px solid rgba(255, 159, 10, 0.25)',
  },
  danger: {
    backgroundColor: 'var(--hig-red-tint)',
    color: 'var(--hig-red-text)',
    border: '1px solid rgba(255, 59, 48, 0.25)',
  },
  glass: {
    backgroundColor: 'var(--hig-glass-dark)',
    color: '#FFFFFF',
    border: '1px solid rgba(255, 255, 255, 0.2)',
  },
};

const DOT_COLORS: Record<BadgeTone, string> = {
  neutral: 'var(--hig-secondary)',
  accent: 'var(--hig-accent)',
  success: '#34C759',
  warning: '#FF9F0A',
  danger: '#FF3B30',
  glass: '#FFFFFF',
};

export const Badge: React.FC<BadgeProps> = ({
  tone = 'neutral',
  dot = false,
  className = '',
  style,
  children,
  ...rest
}) => {
  const glassCls = tone === 'glass' ? 'hig-image-glass shadow-sm' : '';
  return (
    <span
      style={{ ...TONE_STYLES[tone], ...style }}
      className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-hig-sm font-medium leading-none whitespace-nowrap ${glassCls} ${className}`.trim()}
      {...rest}
    >
      {dot && (
        <span
          className="w-1.5 h-1.5 rounded-full shrink-0"
          style={{ backgroundColor: DOT_COLORS[tone] }}
        />
      )}
      {children}
    </span>
  );
};
