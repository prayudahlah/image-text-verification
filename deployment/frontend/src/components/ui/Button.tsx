import React from 'react';

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'ghost';
  size?: 'md' | 'sm';
}

export const Button: React.FC<ButtonProps> = ({
  variant = 'primary',
  size = 'md',
  className = '',
  children,
  ...rest
}) => {
  const variantCls =
    variant === 'primary'
      ? 'bg-gradient-to-b from-[#0077ED] to-[#0066CC] hover:from-[#0080FF] hover:to-[#0070DF] text-white shadow-[0_2px_10px_rgba(0,113,227,0.3)] border-t border-white/25 active:brightness-95'
      : variant === 'secondary'
      ? 'bg-hig-subtle text-hig-text hover:bg-hig-subtle-hover border border-hig-hairline active:brightness-95'
      : 'bg-transparent text-hig-secondary hover:bg-hig-hover hover:text-hig-text';

  const sizeCls =
    size === 'md'
      ? 'min-h-[44px] px-5 py-2 text-hig-body font-medium'
      : 'min-h-[40px] px-3.5 py-1.5 text-hig-sm font-medium';

  return (
    <button
      className={`inline-flex items-center justify-center gap-2 rounded-full hig-interactive hig-hover-scale hig-focus disabled:opacity-45 disabled:pointer-events-none select-none ${variantCls} ${sizeCls} ${className}`.trim()}
      {...rest}
    >
      {children}
    </button>
  );
};
