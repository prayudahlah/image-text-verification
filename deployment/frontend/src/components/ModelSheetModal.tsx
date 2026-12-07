import React from 'react';
import { HealthResponse } from '../types';
import { Badge, Modal, ProgressBar } from './ui';

interface ModelSheetModalProps {
  open: boolean;
  onClose: () => void;
  health: HealthResponse | null;
}

export const ModelSheetModal: React.FC<ModelSheetModalProps> = ({ open, onClose, health }) => {
  if (!open || !health) return null;
  const cfg = health.cfg;
  const m = cfg?.metrics_test || {};
  const macroF1 = (m.f1_macro || 0) * 100;

  return (
    <Modal
      open={open}
      onClose={onClose}
      title="Spesifikasi Artefak Model"
      subtitle={`deployment/model/${health.weights} · Perangkat ${health.device.toUpperCase()}`}
    >
      <div className="p-6 rounded-hig-control bg-hig-subtle flex flex-col gap-1">
        <span className="text-hig-sm text-hig-secondary">Macro-F1 pada Set Uji (n=700)</span>
        <div className="flex items-baseline gap-3">
          <span className="text-hig-xl text-hig-text tabular-nums">{macroF1.toFixed(1)}%</span>
          <Badge tone="success">Pairwise {((cfg?.pairwise_test || 0) * 100).toFixed(1)}%</Badge>
        </div>
      </div>

      <div className="divide-y divide-hig-hairline">
        <div className="py-3 first:pt-0 flex flex-col lg:flex-row lg:items-center justify-between gap-1 text-hig-sm">
          <span className="text-hig-secondary">Encoder Teks</span>
          <span className="font-medium text-hig-text uppercase">{cfg?.teks}</span>
        </div>
        <div className="py-3 flex flex-col lg:flex-row lg:items-center justify-between gap-1 text-hig-sm">
          <span className="text-hig-secondary">Encoder Gambar</span>
          <span className="font-medium text-hig-text uppercase">{cfg?.gambar}</span>
        </div>
        <div className="py-3 flex flex-col lg:flex-row lg:items-center justify-between gap-1 text-hig-sm">
          <span className="text-hig-secondary">Mekanisme Fusion</span>
          <span className="font-medium text-hig-text">
            {cfg?.fusion} (d={cfg?.d}, {cfg?.heads} heads)
          </span>
        </div>
        <div className="py-3 last:pb-0 flex flex-col lg:flex-row lg:items-center justify-between gap-1 text-hig-sm">
          <span className="text-hig-secondary">Balanced Accuracy</span>
          <span className="font-medium text-hig-text tabular-nums">
            {((m.bal_acc || 0) * 100).toFixed(1)}%
          </span>
        </div>
      </div>

      <div className="flex flex-col gap-3.5 pt-2">
        <div className="flex flex-col gap-1.5">
          <div className="flex justify-between text-hig-sm">
            <span className="text-hig-secondary">F1 True</span>
            <span className="font-medium text-hig-text tabular-nums">
              {((m.f1_true || 0) * 100).toFixed(1)}%
            </span>
          </div>
          <ProgressBar ariaLabel="F1 True" value={(m.f1_true || 0) * 100} tone="success" />
        </div>

        <div className="flex flex-col gap-1.5">
          <div className="flex justify-between text-hig-sm">
            <span className="text-hig-secondary">F1 Miscaptioned</span>
            <span className="font-medium text-hig-text tabular-nums">
              {((m.f1_mc || 0) * 100).toFixed(1)}%
            </span>
          </div>
          <ProgressBar ariaLabel="F1 Miscaptioned" value={(m.f1_mc || 0) * 100} tone="warning" />
        </div>

        <div className="flex flex-col gap-1.5">
          <div className="flex justify-between text-hig-sm">
            <span className="text-hig-secondary">F1 Out-of-Context</span>
            <span className="font-medium text-hig-text tabular-nums">
              {((m.f1_ooc || 0) * 100).toFixed(1)}%
            </span>
          </div>
          <ProgressBar ariaLabel="F1 Out-of-Context" value={(m.f1_ooc || 0) * 100} tone="danger" />
        </div>
      </div>
    </Modal>
  );
};
