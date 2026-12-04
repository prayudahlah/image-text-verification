import React from 'react';

interface CardProps extends React.HTMLAttributes<HTMLDivElement> {
  padding?: 'default' | 'compact' | 'none';
  variant?: 'default' | 'elevated' | 'glass';
  interactive?: boolean;
}

export const Card: React.FC<CardProps> = ({
  padding = 'default',
  variant = 'default',
  interactive = false,
  className = '',
  children,
  ...rest
}) => {
  const padCls =
    padding === 'default'
      ? 'p-6 lg:p-8'
      : padding === 'compact'
      ? 'p-4 lg:p-5'
      : '';

  const variantCls =
    variant === 'elevated'
      ? 'bg-hig-card border border-hig-hairline shadow-hig-elevated'
      : variant === 'glass'
      ? 'hig-light-glass shadow-hig'
      : 'bg-hig-card border border-hig-hairline shadow-hig';

  const interCls = interactive
    ? 'cursor-pointer hig-interactive hig-hover-scale hig-focus hover:shadow-hig-elevated hover:border-black/10 dark:hover:border-white/20'
    : '';

  return (
    <div
      className={`rounded-hig-card ${variantCls} ${padCls} ${interCls} ${className}`.trim()}
      {...rest}
    >
      {children}
    </div>
  );
};
