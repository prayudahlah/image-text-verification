import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  Calendar,
  CheckCircle2,
  Filter,
  Loader2,
  Newspaper,
  RefreshCw,
  Search,
  ShieldAlert,
} from 'lucide-react';
import { FeedResponse, NewsSource, TopicPreset, VerificationLabel, VerifyEnvelope } from '../types';
import { Badge, BadgeTone, Button, Card, Input, SegmentedControl, Select } from './ui';

interface LiveFeedViewProps {
  topics: TopicPreset[];
  feedData: FeedResponse | null;
  isLoading: boolean;
  onScrapeTopic: (topic: string, limit: number, source: NewsSource) => void;
  onSelectArticle: (item: VerifyEnvelope) => void;
}

const BADGE_STYLE: Record<
  VerificationLabel,
  { label: string; tone: BadgeTone; icon: React.FC<{ className?: string }> }
> = {
  true: {
    label: 'True (Selaras)',
    tone: 'success',
    icon: CheckCircle2,
  },
  miscaptioned: {
    label: 'Miscaptioned (Salah Deskripsi)',
    tone: 'warning',
    icon: AlertTriangle,
  },
  'out-of-context': {
    label: 'Out-of-Context (Konteks Lain)',
    tone: 'danger',
    icon: ShieldAlert,
  },
};

export const LiveFeedView: React.FC<LiveFeedViewProps> = ({
  topics,
  feedData,
  isLoading,
  onScrapeTopic,
  onSelectArticle,
}) => {
  const [selectedTopic, setSelectedTopic] = useState<string>('banjir');
  const [selectedSource, setSelectedSource] = useState<NewsSource>('all');
  const [customTopic, setCustomTopic] = useState<string>('');
  const [limit, setLimit] = useState<number>(6);
  const [labelFilter, setLabelFilter] = useState<'all' | VerificationLabel>('all');

  const handleTrigger = (topicSlug: string, sourceOverride?: NewsSource) => {
    const src = sourceOverride ?? selectedSource;
    setSelectedTopic(topicSlug);
    setLabelFilter('all');
    onScrapeTopic(topicSlug, limit, src);
  };

  const handleSourceChange = (nextSource: NewsSource) => {
    setSelectedSource(nextSource);
    const activeTopic = customTopic.trim() || selectedTopic;
    handleTrigger(activeTopic, nextSource);
  };

  const filteredItems = useMemo(() => {
    if (!feedData) return [];
    if (labelFilter === 'all') return feedData.items;
    return feedData.items.filter((item) => item.verification.label === labelFilter);
  }, [feedData, labelFilter]);

  return (
    <div className="flex flex-col gap-8 animate-in fade-in duration-300">
      {/* Control Card: Topic Search & Selector */}
      <Card variant="elevated" className="flex flex-col gap-6">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-5">
          <div className="max-w-2xl">
            <div className="flex flex-wrap items-center gap-2 mb-2">
              <Badge tone="accent" dot>
                Kompas.com & Tempo.co
              </Badge>
              <Badge tone="neutral">Inferensi Otomatis</Badge>
            </div>
            <h2 className="text-hig-xl text-hig-text">Feed Berita & Verifikasi Terpadu</h2>
            <p className="text-hig-body text-hig-secondary mt-1">
              Ambil berita terkini dari Kompas.com dan Tempo.co lengkap dengan gambar, caption
              asli, dan tanggal terbit, lalu uji keselarasan faktualnya secara otomatis.
            </p>
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (customTopic.trim()) {
                handleTrigger(customTopic.trim());
              }
            }}
            className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3 w-full lg:w-auto"
          >
            <Input
              type="text"
              aria-label="Cari topik berita kustom"
              leadingIcon={<Search className="w-4 h-4 text-hig-accent" />}
              value={customTopic}
              onChange={(e) => setCustomTopic(e.target.value)}
              placeholder="Topik lain (mis. IKN)..."
              className="sm:w-56"
            />

            <Select
              aria-label="Jumlah berita yang diambil"
              value={limit}
              onChange={(e) => setLimit(Number(e.target.value))}
            >
              <option value={4}>4 Berita</option>
              <option value={6}>6 Berita</option>
              <option value={9}>9 Berita</option>
            </Select>

            <Button
              type="submit"
              variant="primary"
              disabled={isLoading}
              onClick={() => {
                if (!customTopic.trim()) handleTrigger(selectedTopic);
              }}
              className="shrink-0"
            >
              {isLoading ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <RefreshCw className="w-4 h-4" />
              )}
              <span>{isLoading ? 'Men-scrape...' : 'Scrape'}</span>
            </Button>
          </form>
        </div>

        {/* Source & Quick Topic Chips */}
        <div className="pt-4 border-t border-hig-hairline flex flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <span className="text-hig-xs text-hig-secondary uppercase tracking-wider font-semibold">
              Sumber Portal Berita:
            </span>
            <SegmentedControl<NewsSource>
              ariaLabel="Pilih sumber portal berita"
              value={selectedSource}
              onChange={handleSourceChange}
              options={[
                { value: 'all', label: 'Kompas + Tempo' },
                { value: 'kompas', label: 'Kompas.com' },
                { value: 'tempo', label: 'Tempo.co' },
              ]}
            />
          </div>

          <div className="flex flex-col gap-2">
            <span className="text-hig-xs text-hig-secondary uppercase tracking-wider font-semibold">
              Pilih Topik Populer:
            </span>
            <div
              role="group"
              aria-label="Pilihan topik berita"
              className="flex items-center gap-2 overflow-x-auto no-scrollbar py-1"
            >
              {topics.map((t) => {
                const active = selectedTopic === t.slug;
                return (
                  <button
                    key={t.slug}
                    type="button"
                    disabled={isLoading}
                    onClick={() => handleTrigger(t.slug)}
                    className={`min-h-[38px] px-4 rounded-full text-hig-sm font-medium hig-interactive hig-focus whitespace-nowrap shrink-0 ${
                      active
                        ? 'bg-hig-accent text-white shadow-sm font-semibold'
                        : 'bg-hig-subtle hover:bg-hig-subtle-hover text-hig-text border border-hig-hairline'
                    }`}
                  >
                    {t.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </Card>

      {/* Stats Summary Bar (Apple Fitness Style) */}
      {feedData && !isLoading && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <Card
            interactive
            padding="compact"
            role="button"
            tabIndex={0}
            aria-pressed={labelFilter === 'all'}
            onClick={() => setLabelFilter('all')}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') setLabelFilter('all');
            }}
            className={`${
              labelFilter === 'all'
                ? 'ring-2 ring-hig-accent bg-hig-card-elevated shadow-md'
                : 'bg-hig-card hover:bg-hig-subtle'
            }`}
          >
            <div className="text-[28px] font-bold text-hig-text tabular-nums leading-none">
              {feedData.stats.total}
            </div>
            <div className="text-hig-sm text-hig-secondary mt-1 font-medium flex items-center justify-between">
              <span>Total “{feedData.topic}”</span>
              <Filter className="w-3.5 h-3.5 opacity-60" />
            </div>
          </Card>

          <Card
            interactive
            padding="compact"
            role="button"
            tabIndex={0}
            aria-pressed={labelFilter === 'true'}
            onClick={() => setLabelFilter('true')}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') setLabelFilter('true');
            }}
            className={`${
              labelFilter === 'true'
                ? 'ring-2 ring-[#34C759] bg-hig-card-elevated shadow-md'
                : 'bg-hig-card hover:bg-hig-subtle'
            }`}
          >
            <div
              className="text-[28px] font-bold tabular-nums leading-none"
              style={{ color: 'var(--hig-green-text)' }}
            >
              {feedData.stats.true}
            </div>
            <div className="text-hig-sm text-hig-secondary mt-1 font-medium flex items-center justify-between">
              <span>True (Selaras)</span>
              <CheckCircle2 className="w-3.5 h-3.5 text-[#34C759]" />
            </div>
          </Card>

          <Card
            interactive
            padding="compact"
            role="button"
            tabIndex={0}
            aria-pressed={labelFilter === 'miscaptioned'}
            onClick={() => setLabelFilter('miscaptioned')}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') setLabelFilter('miscaptioned');
            }}
            className={`${
              labelFilter === 'miscaptioned'
                ? 'ring-2 ring-[#FF9F0A] bg-hig-card-elevated shadow-md'
                : 'bg-hig-card hover:bg-hig-subtle'
            }`}
          >
            <div
              className="text-[28px] font-bold tabular-nums leading-none"
              style={{ color: 'var(--hig-orange-text)' }}
            >
              {feedData.stats.miscaptioned}
            </div>
            <div className="text-hig-sm text-hig-secondary mt-1 font-medium flex items-center justify-between">
              <span>Miscaptioned</span>
              <AlertTriangle className="w-3.5 h-3.5 text-[#FF9F0A]" />
            </div>
          </Card>

          <Card
            interactive
            padding="compact"
            role="button"
            tabIndex={0}
            aria-pressed={labelFilter === 'out-of-context'}
            onClick={() => setLabelFilter('out-of-context')}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') setLabelFilter('out-of-context');
            }}
            className={`${
              labelFilter === 'out-of-context'
                ? 'ring-2 ring-[#FF3B30] bg-hig-card-elevated shadow-md'
                : 'bg-hig-card hover:bg-hig-subtle'
            }`}
          >
            <div
              className="text-[28px] font-bold tabular-nums leading-none"
              style={{ color: 'var(--hig-red-text)' }}
            >
              {feedData.stats['out-of-context']}
            </div>
            <div className="text-hig-sm text-hig-secondary mt-1 font-medium flex items-center justify-between">
              <span>Out-of-Context</span>
              <ShieldAlert className="w-3.5 h-3.5 text-[#FF3B30]" />
            </div>
          </Card>
        </div>
      )}

      {/* Loading Skeleton */}
      {isLoading && (
        <div
          aria-live="polite"
          aria-busy="true"
          className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6"
        >
          {Array.from({ length: limit }).map((_, idx) => (
            <Card key={idx} className="animate-pulse flex flex-col gap-4">
              <div className="aspect-[16/10] rounded-[18px] bg-hig-subtle" />
              <div className="flex flex-col gap-3">
                <div className="h-4 w-28 rounded-full bg-hig-subtle" />
                <div className="h-5 w-full rounded-hig-control bg-hig-subtle" />
                <div className="h-4 w-3/4 rounded-hig-control bg-hig-subtle" />
              </div>
            </Card>
          ))}
        </div>
      )}

      {/* Empty State */}
      {!feedData && !isLoading && (
        <Card className="py-20 text-center flex flex-col items-center justify-center gap-3">
          <div className="w-14 h-14 rounded-full bg-hig-subtle text-hig-secondary flex items-center justify-center">
            <Newspaper className="w-6 h-6 text-hig-accent" />
          </div>
          <h3 className="text-hig-lg text-hig-text">Belum Ada Berita yang Diambil</h3>
          <p className="text-hig-body text-hig-secondary max-w-md">
            Pilih sumber dan topik di atas atau tekan tombol Scrape untuk mengambil berita terbaru
            dari Kompas.com dan Tempo.co.
          </p>
        </Card>
      )}

      {/* Filtered Empty */}
      {!isLoading && feedData && filteredItems.length === 0 && (
        <Card className="py-14 text-center">
          <p className="text-hig-body text-hig-secondary">
            Tidak ada artikel yang cocok dengan filter status ini. Klik kartu Total untuk melihat
            semua.
          </p>
        </Card>
      )}

      {/* Feed Cards Grid */}
      {!isLoading && feedData && filteredItems.length > 0 && (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {filteredItems.map((item, idx) => {
            const { article, verification } = item;
            const b = BADGE_STYLE[verification.label];
            const BadgeIcon = b.icon;
            const conf = verification.prob[verification.label] ?? 0;

            return (
              <Card
                key={article.url || idx}
                interactive
                variant="elevated"
                role="button"
                tabIndex={0}
                aria-label={`Lihat detail artikel ${article.title}`}
                onClick={() => onSelectArticle(item)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') onSelectArticle(item);
                }}
                className="group flex flex-col justify-between gap-5 text-left"
              >
                <div className="flex flex-col gap-4">
                  {/* Image Container with Floating Badges */}
                  <div className="relative aspect-[16/10] rounded-[18px] bg-slate-100 dark:bg-zinc-900 border border-hig-hairline overflow-hidden shadow-sm">
                    <img
                      src={article.image_data_url}
                      alt={article.title}
                      className="w-full h-full object-cover group-hover:scale-105 hig-interactive duration-300"
                    />
                    <div className="absolute top-3 left-3">
                      <Badge tone="glass" className="capitalize">
                        {article.category || 'Berita'}
                      </Badge>
                    </div>
                  </div>

                  {/* Verdict & Prediction Indicator */}
                  <div className="flex items-center justify-between gap-2">
                    <Badge tone={b.tone} dot>
                      <BadgeIcon className="w-3.5 h-3.5" />
                      <span>{b.label}</span>
                    </Badge>
                    <span className="text-hig-xs font-bold text-hig-secondary tabular-nums">
                      {(conf * 100).toFixed(0)}%
                    </span>
                  </div>

                  {/* Publish Date */}
                  <div className="flex items-center gap-1.5 text-hig-xs font-medium text-hig-secondary">
                    <Calendar className="w-3.5 h-3.5 shrink-0 text-hig-accent" />
                    <span className="truncate">
                      Terbit: {article.published_at || 'Tidak tersedia'}
                    </span>
                  </div>

                  {/* Title & Caption */}
                  <div className="flex flex-col gap-2">
                    <h3 className="text-[16px] font-bold text-hig-text group-hover:text-hig-accent hig-interactive line-clamp-2 leading-snug">
                      {article.title}
                    </h3>
                    <p className="text-hig-sm text-hig-secondary line-clamp-3 leading-relaxed">
                      “{article.caption}”
                    </p>
                  </div>
                </div>

                {/* Footer Link */}
                <div className="pt-3.5 border-t border-hig-hairline flex items-center justify-between text-hig-sm text-hig-secondary">
                  <span className="font-medium text-xs">{article.portal || 'Kompas.com'}</span>
                  <span className="inline-flex items-center gap-1 text-hig-accent font-semibold text-xs group-hover:translate-x-0.5 hig-interactive">
                    Inspeksi Lengkap
                    <ArrowUpRight className="w-3.5 h-3.5 shrink-0" />
                  </span>
                </div>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
};
