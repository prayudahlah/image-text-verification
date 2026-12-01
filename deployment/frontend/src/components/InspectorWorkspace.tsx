import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Calendar,
  CheckCircle2,
  Edit3,
  ExternalLink,
  Globe,
  RotateCcw,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { VerificationLabel, VerifyEnvelope } from '../types';
import { Badge, BadgeTone, Button, Card, ProgressBar, ProgressTone, Textarea } from './ui';

interface InspectorWorkspaceProps {
  data: VerifyEnvelope;
  onBackToFeed?: () => void;
  onRunWhatIf: (newCaption: string) => void;
  isReverifying: boolean;
}

const LABEL_META: Record<
  VerificationLabel,
  {
    badge: string;
    headline: string;
    description: string;
    shortLabel: string;
    badgeTone: BadgeTone;
    barTone: ProgressTone;
    icon: React.FC<{ className?: string }>;
    accentColor: string;
    accentBg: string;
  }
> = {
  true: {
    badge: 'True · Selaras',
    headline: 'Gambar & Caption Selaras',
    description:
      'Model menilai visual pada foto dan teks caption memiliki keselarasan konteks dan entitas yang valid.',
    shortLabel: 'True (Selaras)',
    badgeTone: 'success',
    barTone: 'success',
    icon: CheckCircle2,
    accentColor: '#34C759',
    accentBg: 'rgba(52, 199, 89, 0.12)',
  },
  miscaptioned: {
    badge: 'Miscaptioned · Salah Deskripsi',
    headline: 'Caption Tidak Sesuai Foto',
    description:
      'Teks caption terindikasi salah mendeskripsikan peristiwa, objek, atau subjek yang tampil pada foto.',
    shortLabel: 'Miscaptioned (Salah Deskripsi)',
    badgeTone: 'warning',
    barTone: 'warning',
    icon: AlertTriangle,
    accentColor: '#FF9F0A',
    accentBg: 'rgba(255, 159, 10, 0.12)',
  },
  'out-of-context': {
    badge: 'Out-of-Context · Salah Konteks',
    headline: 'Gambar Berasal dari Konteks Lain',
    description:
      'Foto terindikasi diambil dari peristiwa, lokasi, atau waktu yang berbeda dengan narasi yang dicantumkan.',
    shortLabel: 'Out-of-Context (Konteks Lain)',
    badgeTone: 'danger',
    barTone: 'danger',
    icon: ShieldAlert,
    accentColor: '#FF3B30',
    accentBg: 'rgba(255, 59, 48, 0.12)',
  },
};

export const InspectorWorkspace: React.FC<InspectorWorkspaceProps> = ({
  data,
  onBackToFeed,
  onRunWhatIf,
  isReverifying,
}) => {
  const { article, verification } = data;
  const [isEditingCaption, setIsEditingCaption] = useState(false);
  const [draftCaption, setDraftCaption] = useState(article.caption_used);

  useEffect(() => {
    setDraftCaption(article.caption_used);
    setIsEditingCaption(false);
  }, [article.caption_used, article.image_data_url]);

  const verdict = LABEL_META[verification.label];
  const VerdictIcon = verdict.icon;
  const topProb = verification.prob[verification.label] ?? 0;
  const isModified = article.caption_used.trim() !== article.caption.trim();

  return (
    <div className="flex flex-col gap-6 animate-in fade-in duration-300">
      {/* Navigation & Meta Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-2 border-b border-hig-hairline">
        <div className="flex flex-wrap items-center gap-2.5">
          {onBackToFeed && (
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={onBackToFeed}
              className="font-medium"
            >
              <ArrowLeft className="w-4 h-4" />
              Kembali ke Feed
            </Button>
          )}
          <Badge tone="neutral" dot>
            {article.portal || 'Berita'}
          </Badge>
          {article.category && (
            <span className="text-hig-sm text-hig-secondary font-medium capitalize px-2 py-0.5 rounded-md bg-hig-subtle">
              {article.category}
            </span>
          )}
          {article.published_at && (
            <Badge tone="accent">
              <Calendar className="w-3.5 h-3.5" />
              <span>Terbit: {article.published_at}</span>
            </Badge>
          )}
        </div>

        {article.url && (
          <a
            href={article.url}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 text-hig-sm text-hig-accent font-semibold hover:underline hig-focus px-3 py-1.5 rounded-full hover:bg-hig-accent-tint hig-interactive"
          >
            <Globe className="w-3.5 h-3.5" />
            Buka Artikel Sumber
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        )}
      </div>

      {/* Article Title */}
      {article.title && (
        <h2 className="text-[26px] lg:text-[30px] font-bold text-hig-text tracking-tight leading-snug">
          {article.title}
        </h2>
      )}

      {/* Main Grid: Left Media & Metadata / Right Verdict & Simulation */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column: Image & Details */}
        <div className="lg:col-span-6 flex flex-col gap-6 lg:sticky lg:top-24">
          <Card variant="elevated" className="flex flex-col gap-5">
            <div className="relative overflow-hidden rounded-[20px] bg-slate-100 dark:bg-zinc-900 border border-hig-hairline aspect-[16/10] flex items-center justify-center group shadow-sm">
              <img
                src={article.image_data_url}
                alt={article.title || 'Gambar berita'}
                className="w-full h-full object-contain group-hover:scale-[1.02] hig-interactive duration-300"
              />
              <div className="absolute bottom-3 left-3">
                <Badge tone="glass">{article.portal || 'Kompas.com'}</Badge>
              </div>
            </div>

            {/* Key Metadata Rows */}
            <div className="divide-y divide-hig-hairline pt-1 text-hig-sm">
              <div className="py-2.5 first:pt-0 flex items-center justify-between gap-4">
                <span className="text-hig-secondary">Portal Sumber</span>
                <span className="text-hig-text font-semibold">{article.portal || '-'}</span>
              </div>
              <div className="py-2.5 flex items-center justify-between gap-4">
                <span className="text-hig-secondary">Tanggal Terbit Berita</span>
                <span className="text-hig-text font-semibold flex items-center gap-1.5 text-hig-accent">
                  <Calendar className="w-3.5 h-3.5" />
                  {article.published_at || 'Tidak tersedia'}
                </span>
              </div>
              <div className="py-2.5 last:pb-0 flex items-center justify-between gap-4">
                <span className="text-hig-secondary">Kategori Topik</span>
                <span className="text-hig-text font-semibold capitalize">
                  {article.category || '-'}
                </span>
              </div>
            </div>
          </Card>
        </div>

        {/* Right Column: Model Decision & Inspection */}
        <div className="lg:col-span-6 flex flex-col gap-6">
          {/* Main Verdict Card */}
          <Card
            variant="elevated"
            className="flex flex-col gap-5 relative overflow-hidden"
            style={{
              borderLeft: `5px solid ${verdict.accentColor}`,
            }}
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <div
                  className="w-9 h-9 rounded-full flex items-center justify-center shrink-0"
                  style={{
                    backgroundColor: verdict.accentBg,
                    color: verdict.accentColor,
                  }}
                >
                  <VerdictIcon className="w-5 h-5" />
                </div>
                <Badge tone={verdict.badgeTone} dot>
                  {verdict.badge}
                </Badge>
              </div>
              <span className="text-[13px] font-bold text-hig-text px-3 py-1 rounded-full bg-hig-subtle border border-hig-hairline tabular-nums">
                Konfidensi {(topProb * 100).toFixed(1)}%
              </span>
            </div>

            <div>
              <h3 className="text-hig-xl text-hig-text">{verdict.headline}</h3>
              <p className="text-hig-body text-hig-secondary mt-1.5 leading-relaxed">
                {verdict.description}
              </p>
            </div>

            {isReverifying && (
              <div className="pt-3 border-t border-hig-hairline text-hig-sm text-hig-accent font-semibold flex items-center gap-2">
                <Sparkles className="w-4 h-4 animate-spin" />
                Memperbarui prediksi model dengan caption baru...
              </div>
            )}
          </Card>

          {/* Model Probabilities Distribution */}
          <Card className="flex flex-col gap-5">
            <div className="flex items-center justify-between">
              <h3 className="text-hig-md text-hig-text">Distribusi Probabilitas Kelas</h3>
              <span className="text-hig-xs text-hig-secondary uppercase tracking-wider font-semibold">
                Softmax (IndoBERT + CLIP)
              </span>
            </div>

            <div className="flex flex-col gap-4">
              {(['true', 'miscaptioned', 'out-of-context'] as VerificationLabel[]).map((cls) => {
                const pct = (verification.prob[cls] || 0) * 100;
                const m = LABEL_META[cls];
                const isWinner = verification.label === cls;

                return (
                  <div
                    key={cls}
                    className={`p-3 rounded-[14px] flex flex-col gap-2 ${
                      isWinner ? 'bg-hig-subtle/80 border border-hig-hairline' : ''
                    }`}
                  >
                    <div className="flex items-center justify-between text-hig-sm">
                      <span
                        className={`flex items-center gap-1.5 ${
                          isWinner ? 'font-bold text-hig-text' : 'text-hig-secondary font-medium'
                        }`}
                      >
                        {isWinner && (
                          <span
                            className="w-2 h-2 rounded-full"
                            style={{ backgroundColor: m.accentColor }}
                          />
                        )}
                        {m.shortLabel}
                      </span>
                      <span
                        className={`tabular-nums ${
                          isWinner ? 'font-bold text-hig-text' : 'text-hig-secondary font-medium'
                        }`}
                      >
                        {pct.toFixed(1)}%
                      </span>
                    </div>
                    <ProgressBar
                      ariaLabel={`Probabilitas ${m.shortLabel}`}
                      value={pct}
                      tone={m.barTone}
                    />
                  </div>
                );
              })}
            </div>
          </Card>

          {/* Caption & What-If Simulation Box */}
          <Card className="flex flex-col gap-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <h3 className="text-hig-md text-hig-text">Caption yang Diuji</h3>
                {isModified && (
                  <Badge tone="warning" dot>
                    Caption Modifikasi
                  </Badge>
                )}
              </div>

              <div className="flex items-center gap-2">
                {isModified && (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    disabled={isReverifying}
                    onClick={() => onRunWhatIf(article.caption)}
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Reset Asli
                  </Button>
                )}
                <Button
                  type="button"
                  variant={isEditingCaption ? 'secondary' : 'secondary'}
                  size="sm"
                  onClick={() => setIsEditingCaption((v) => !v)}
                >
                  <Edit3 className="w-3.5 h-3.5" />
                  {isEditingCaption ? 'Batal' : 'Simulasi Ubah'}
                </Button>
              </div>
            </div>

            {!isEditingCaption ? (
              <div className="p-4 rounded-[16px] bg-hig-subtle border border-hig-hairline text-hig-body text-hig-text leading-relaxed font-medium">
                “{article.caption_used}”
              </div>
            ) : (
              <div className="flex flex-col gap-4 p-4 rounded-[16px] bg-hig-subtle border border-hig-hairline">
                <div className="text-hig-sm text-hig-secondary">
                  Ubah narasi caption di bawah untuk melihat apakah model akan mendeteksi perubahan
                  keselarasan:
                </div>
                <Textarea
                  rows={3}
                  aria-label="Editor caption berita"
                  value={draftCaption}
                  onChange={(e) => setDraftCaption(e.target.value)}
                  placeholder="Ketik variasi caption baru di sini..."
                  className="bg-hig-card"
                />
                <div className="flex justify-end gap-2">
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      setIsEditingCaption(false);
                      setDraftCaption(article.caption_used);
                    }}
                  >
                    Batal
                  </Button>
                  <Button
                    type="button"
                    variant="primary"
                    size="sm"
                    disabled={isReverifying || !draftCaption.trim()}
                    onClick={() => {
                      setIsEditingCaption(false);
                      onRunWhatIf(draftCaption.trim());
                    }}
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    {isReverifying ? 'Menguji...' : 'Uji Sekarang'}
                  </Button>
                </div>
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
};
