import React from 'react';

export type ProgressTone = 'accent' | 'success' | 'warning' | 'danger' | 'neutral';

interface ProgressBarProps {
  value: number;
  tone?: ProgressTone;
  ariaLabel: string;
  showPercentage?: boolean;
}

const FILL_GRADIENTS: Record<ProgressTone, string> = {
  accent: 'linear-gradient(90deg, #0071E3, #40A9FF)',
  success: 'linear-gradient(90deg, #34C759, #30D158)',
  warning: 'linear-gradient(90deg, #FF9F0A, #FFB340)',
  danger: 'linear-gradient(90deg, #FF3B30, #FF6961)',
  neutral: 'linear-gradient(90deg, var(--hig-secondary), var(--hig-tertiary))',
};

export const ProgressBar: React.FC<ProgressBarProps> = ({
  value,
  tone = 'accent',
  ariaLabel,
}) => {
  const clamped = Math.min(100, Math.max(0, value));
  return (
    <div
      role="progressbar"
      aria-label={ariaLabel}
      aria-valuenow={Math.round(clamped)}
      aria-valuemin={0}
      aria-valuemax={100}
      className="h-[7px] w-full rounded-full bg-hig-subtle overflow-hidden relative shadow-inner"
    >
      <div
        className="h-full rounded-full transition-[width] duration-600 ease-hig"
        style={{
          width: `${Math.max(clamped, 2)}%`,
          background: FILL_GRADIENTS[tone],
        }}
      />
    </div>
  );
};
