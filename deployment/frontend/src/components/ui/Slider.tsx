import React from 'react';

interface SliderProps {
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  ariaLabel: string;
  label?: string;
  icon?: React.ReactNode;
}

export const Slider: React.FC<SliderProps> = ({
  value,
  min,
  max,
  step = 0.05,
  onChange,
  ariaLabel,
  label,
  icon,
}) => {
  return (
    <label className="min-h-[44px] inline-flex items-center gap-2.5 text-hig-sm text-hig-secondary select-none">
      {icon}
      {label && <span>{label}</span>}
      <input
        type="range"
        aria-label={ariaLabel}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-24 h-1.5 rounded-full accent-[#0071E3] cursor-pointer hig-focus"
      />
    </label>
  );
};
