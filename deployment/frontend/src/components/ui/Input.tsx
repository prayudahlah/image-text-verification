import React from 'react';

interface InputProps extends React.InputHTMLAttributes<HTMLInputElement> {
  leadingIcon?: React.ReactNode;
  trailingElement?: React.ReactNode;
}

export const Input = React.forwardRef<HTMLInputElement, InputProps>(
  ({ leadingIcon, trailingElement, className = '', ...rest }, ref) => {
    return (
      <div className="relative flex-1 flex items-center">
        {leadingIcon && (
          <span className="pointer-events-none absolute left-3.5 text-hig-secondary flex items-center justify-center">
            {leadingIcon}
          </span>
        )}
        <input
          ref={ref}
          className={`w-full h-[46px] ${
            leadingIcon ? 'pl-10' : 'pl-4'
          } ${
            trailingElement ? 'pr-12' : 'pr-4'
          } rounded-hig-control bg-hig-subtle border border-hig-hairline text-hig-body text-hig-text placeholder:text-hig-secondary font-medium hig-interactive hig-input-focus ${className}`.trim()}
          {...rest}
        />
        {trailingElement && (
          <span className="absolute right-3 text-hig-secondary flex items-center justify-center">
            {trailingElement}
          </span>
        )}
      </div>
    );
  }
);

Input.displayName = 'Input';

export const Textarea = React.forwardRef<
  HTMLTextAreaElement,
  React.TextareaHTMLAttributes<HTMLTextAreaElement>
>(({ className = '', ...rest }, ref) => (
  <textarea
    ref={ref}
    className={`w-full px-4 py-3 rounded-hig-control bg-hig-subtle border border-hig-hairline text-hig-body text-hig-text placeholder:text-hig-secondary font-medium hig-interactive hig-input-focus resize-y ${className}`.trim()}
    {...rest}
  />
));

Textarea.displayName = 'Textarea';

export const Select = React.forwardRef<
  HTMLSelectElement,
  React.SelectHTMLAttributes<HTMLSelectElement>
>(({ className = '', children, ...rest }, ref) => (
  <div className="relative">
    <select
      ref={ref}
      className={`h-[46px] pl-4 pr-9 rounded-hig-control bg-hig-subtle border border-hig-hairline text-hig-body text-hig-text font-medium appearance-none cursor-pointer hig-interactive hig-input-focus ${className}`.trim()}
      {...rest}
    >
      {children}
    </select>
    <div className="pointer-events-none absolute right-3.5 top-1/2 -translate-y-1/2 text-hig-secondary">
      <svg className="w-4 h-4 fill-current" viewBox="0 0 20 20">
        <path d="M5.293 7.293a1 1 0 011.414 0L10 10.586l3.293-3.293a1 1 0 111.414 1.414l-4 4a1 1 0 01-1.414 0l-4-4a1 1 0 010-1.414z" />
      </svg>
    </div>
  </div>
));

Select.displayName = 'Select';
