import React, { useEffect } from 'react';
import { X } from 'lucide-react';
import { Card } from './Card';

interface ModalProps {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}

export const Modal: React.FC<ModalProps> = ({
  open,
  onClose,
  title,
  subtitle,
  children,
}) => {
  useEffect(() => {
    if (!open) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="hig-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40 backdrop-blur-md animate-in fade-in duration-200"
      onClick={onClose}
    >
      <Card
        variant="elevated"
        className="max-w-xl w-full flex flex-col gap-6 animate-in zoom-in-95 duration-200 border border-white/20 dark:border-white/10"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2 id="hig-modal-title" className="text-hig-lg text-hig-text">
              {title}
            </h2>
            {subtitle && (
              <p className="text-hig-sm text-hig-secondary mt-1">{subtitle}</p>
            )}
          </div>
          <button
            type="button"
            aria-label="Tutup dialog"
            onClick={onClose}
            className="w-8 h-8 rounded-full bg-hig-subtle hover:bg-hig-subtle-hover inline-flex items-center justify-center text-hig-secondary hover:text-hig-text hig-interactive hig-focus"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        {children}
      </Card>
    </div>
  );
};
