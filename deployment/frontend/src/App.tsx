import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  Calendar,
  CheckCircle2,
  Cpu,
  Globe,
  ImagePlus,
  Link2,
  Loader2,
  Newspaper,
  Sparkles,
  UploadCloud,
  X,
} from 'lucide-react';
import {
  fetchHealth,
  fetchSamples,
  scrapeTopicFeed,
  verifyByUrl,
  verifyManualUpload,
  verifyRemotePair,
} from './api';
import { InspectorWorkspace } from './components/InspectorWorkspace';
import { LiveFeedView } from './components/LiveFeedView';
import { ModelSheetModal } from './components/ModelSheetModal';
import { Badge, Button, Card, Input, SegmentedControl, Textarea } from './components/ui';
import { FeedResponse, HealthResponse, NewsSource, SampleItem, VerifyEnvelope } from './types';

type ActiveTab = 'url' | 'feed' | 'upload';

const DEFAULT_TOPICS = [
  { slug: 'banjir', label: 'Banjir', group: 'Bencana' },
  { slug: 'kebakaran', label: 'Kebakaran', group: 'Bencana' },
  { slug: 'kecelakaan', label: 'Kecelakaan', group: 'Peristiwa' },
  { slug: 'korupsi', label: 'Korupsi', group: 'Hukum' },
  { slug: 'politik', label: 'Politik', group: 'Nasional' },
  { slug: 'ekonomi', label: 'Ekonomi', group: 'Ekonomi' },
  { slug: 'transportasi', label: 'Transportasi', group: 'Infrastruktur' },
  { slug: 'lingkungan', label: 'Lingkungan', group: 'Alam' },
];

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>('url');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [modelModalOpen, setModelModalOpen] = useState(false);

  const [urlInput, setUrlInput] = useState('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [isReverifying, setIsReverifying] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [currentResult, setCurrentResult] = useState<VerifyEnvelope | null>(null);

  const [feedData, setFeedData] = useState<FeedResponse | null>(null);
  const [isFeedLoading, setIsFeedLoading] = useState(false);
  const [selectedFeedItem, setSelectedFeedItem] = useState<VerifyEnvelope | null>(null);

  const [manualFile, setManualFile] = useState<File | null>(null);
  const [manualPreview, setManualPreview] = useState<string | null>(null);
  const [manualTitle, setManualTitle] = useState('');
  const [manualCaption, setManualCaption] = useState('');
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => {});
    fetchSamples()
      .then(setSamples)
      .catch(() => {});
  }, []);

  const handleAnalyzeUrl = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!urlInput.trim()) return;
    setErrorMsg(null);
    setIsAnalyzing(true);
    try {
      const res = await verifyByUrl(urlInput.trim());
      setCurrentResult(res);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal menganalisis URL berita.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handlePickSample = async (sample: SampleItem) => {
    setErrorMsg(null);
    setIsAnalyzing(true);
    setUrlInput(sample.url);
    try {
      const res = await verifyRemotePair({
        image_url: sample.image_url,
        caption: sample.caption,
        title: sample.title,
        article_url: sample.url,
        category: sample.category,
        portal: `Sampel · ${sample.scenario}`,
        published_at: sample.published_at,
      });
      if (sample.caption_orig) {
        res.article.caption = sample.caption_orig;
      }
      setCurrentResult(res);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal memuat sampel berita.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleScrapeFeed = async (
    topic: string,
    limit: number,
    source: NewsSource = 'all'
  ) => {
    setErrorMsg(null);
    setSelectedFeedItem(null);
    setIsFeedLoading(true);
    try {
      const res = await scrapeTopicFeed(topic, 1, limit, source);
      setFeedData(res);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal melakukan scraping berita.');
    } finally {
      setIsFeedLoading(false);
    }
  };

  const handleFilePick = (file: File | undefined) => {
    if (!file) return;
    setManualFile(file);
    const reader = new FileReader();
    reader.onload = () => setManualPreview(reader.result as string);
    reader.readAsDataURL(file);
  };

  const handleClearManualFile = () => {
    setManualFile(null);
    setManualPreview(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleManualSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!manualFile || !manualCaption.trim()) return;
    setErrorMsg(null);
    setIsAnalyzing(true);
    try {
      const res = await verifyManualUpload(manualFile, manualCaption.trim(), manualTitle.trim());
      setCurrentResult(res);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal memverifikasi gambar unggahan.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleWhatIfReverify = async (
    target: VerifyEnvelope,
    newCaption: string,
    onUpdate: (updated: VerifyEnvelope) => void
  ) => {
    setIsReverifying(true);
    setErrorMsg(null);
    try {
      let updated: VerifyEnvelope;
      if (target.article.image_url) {
        updated = await verifyRemotePair({
          image_url: target.article.image_url,
          caption: newCaption,
          title: target.article.title,
          article_url: target.article.url,
          category: target.article.category,
          portal: target.article.portal,
          published_at: target.article.published_at,
        });
      } else if (manualFile) {
        updated = await verifyManualUpload(manualFile, newCaption, target.article.title);
      } else {
        return;
      }
      updated.article.caption = target.article.caption;
      onUpdate(updated);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal menjalankan simulasi caption.');
    } finally {
      setIsReverifying(false);
    }
  };

  const handleTabChange = (next: ActiveTab) => {
    setActiveTab(next);
    setErrorMsg(null);
    if (next === 'feed' && !feedData && !isFeedLoading) {
      handleScrapeFeed('banjir', 6, 'all');
    }
  };

  const f1Macro = health?.cfg?.metrics_test?.f1_macro;

  return (
    <div className="min-h-screen flex flex-col selection:bg-hig-accent/20 selection:text-hig-accent">
      {/* Apple-style Frosted Header */}
      <header className="sticky top-0 z-40 hig-header-glass">
        <div className="max-w-7xl mx-auto px-4 lg:px-8 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-[12px] bg-gradient-to-tr from-[#0066CC] to-[#2997FF] text-white flex items-center justify-center shadow-[0_2px_10px_rgba(0,113,227,0.35)] border-t border-white/25">
              <CheckCircle2 className="w-5 h-5" />
            </div>
            <div>
              <div className="text-[17px] font-bold text-hig-text tracking-tight leading-tight flex items-center gap-1.5">
                <span>VeritasID</span>
                <span className="text-[11px] font-semibold uppercase tracking-wider px-1.5 py-0.5 rounded-full bg-hig-subtle text-hig-secondary border border-hig-hairline">
                  AI Verifier
                </span>
              </div>
              <div className="text-hig-sm text-hig-secondary mt-0.5 hidden lg:block">
                Verifikasi Gambar & Caption Berita
              </div>
            </div>
          </div>

          <SegmentedControl<ActiveTab>
            ariaLabel="Mode navigasi utama"
            value={activeTab}
            onChange={handleTabChange}
            options={[
              { value: 'url', label: 'Inspeksi URL', icon: <Link2 className="w-4 h-4" /> },
              { value: 'feed', label: 'Scraping Topik', icon: <Newspaper className="w-4 h-4" /> },
              { value: 'upload', label: 'Studio Manual', icon: <ImagePlus className="w-4 h-4" /> },
            ]}
          />

          <Button
            type="button"
            variant="secondary"
            size="sm"
            aria-label="Lihat spesifikasi model"
            onClick={() => setModelModalOpen(true)}
            className="hidden sm:inline-flex"
          >
            <span
              aria-hidden="true"
              className="w-2 h-2 rounded-full animate-pulse"
              style={{ backgroundColor: health ? '#34C759' : '#FF9F0A' }}
            />
            <Cpu className="w-4 h-4 text-hig-secondary" />
            <span className="text-hig-secondary font-medium">
              {f1Macro ? `IndoBERT + CLIP · F1 ${(f1Macro * 100).toFixed(0)}%` : 'IndoBERT + CLIP'}
            </span>
          </Button>
        </div>
      </header>

      {/* Main Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 lg:px-8 py-8 flex flex-col gap-8">
        {errorMsg && (
          <div
            role="alert"
            style={{
              backgroundColor: 'var(--hig-red-tint)',
              color: 'var(--hig-red-text)',
              border: '1px solid rgba(255, 59, 48, 0.2)',
            }}
            className="p-4 lg:p-5 rounded-hig-card flex items-center gap-3 text-hig-body font-medium shadow-sm animate-in fade-in"
          >
            <AlertCircle className="w-5 h-5 shrink-0" />
            <span className="flex-1">{errorMsg}</span>
            <button
              onClick={() => setErrorMsg(null)}
              className="text-current opacity-70 hover:opacity-100 p-1"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        )}

        {/* TAB 1: INSPEKSI URL */}
        {activeTab === 'url' && (
          <div className="flex flex-col gap-8">
            <Card variant="elevated" className="flex flex-col gap-8">
              <div className="max-w-3xl flex flex-col gap-3">
                <div className="flex items-center gap-2">
                  <Badge tone="accent" dot>
                    Apple HIG · Multimodal AI
                  </Badge>
                  <Badge tone="neutral">Bahasa Indonesia</Badge>
                </div>
                <h1 className="text-hig-xl text-hig-text">
                  Verifikasi Keselarasan Gambar & Caption Berita
                </h1>
                <p className="text-hig-body text-hig-secondary leading-relaxed">
                  Tempel tautan artikel berita Indonesia (Kompas.com dll.) untuk mengekstrak foto
                  utama, caption resmi, dan tanggal terbit berita secara otomatis, lalu uji
                  kesesuaian faktualnya dengan model IndoBERT + CLIP.
                </p>
              </div>

              {/* URL Input Form */}
              <form
                onSubmit={handleAnalyzeUrl}
                className="flex flex-col lg:flex-row items-stretch lg:items-center gap-3"
              >
                <Input
                  type="url"
                  aria-label="URL artikel berita"
                  leadingIcon={<Globe className="w-4 h-4 text-hig-accent" />}
                  value={urlInput}
                  onChange={(e) => setUrlInput(e.target.value)}
                  placeholder="https://www.kompas.com/read/2025/10/17/... atau portal berita lainnya"
                  className="shadow-sm"
                />
                <Button
                  type="submit"
                  variant="primary"
                  disabled={isAnalyzing || !urlInput.trim()}
                  className="shrink-0"
                >
                  {isAnalyzing ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      <span>Memproses...</span>
                    </>
                  ) : (
                    <>
                      <span>Periksa Berita</span>
                      <ArrowRight className="w-4 h-4" />
                    </>
                  )}
                </Button>
              </form>

              {/* Curated Sample Grid */}
              {samples.length > 0 && (
                <div className="pt-6 border-t border-hig-hairline flex flex-col gap-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-hig-md text-hig-text">
                        Sampel Evaluasi Tiga Kelas Riset
                      </h3>
                      <p className="text-hig-sm text-hig-secondary mt-0.5">
                        Pilih salah satu kasus benchmark untuk melihat verifikasi seketika:
                      </p>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    {samples.map((s) => {
                      const tone =
                        s.ground_truth === 'true'
                          ? 'success'
                          : s.ground_truth === 'miscaptioned'
                          ? 'warning'
                          : 'danger';

                      return (
                        <div
                          key={s.id}
                          role="button"
                          tabIndex={0}
                          onClick={() => handlePickSample(s)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') handlePickSample(s);
                          }}
                          className="group p-5 rounded-[18px] bg-hig-subtle hover:bg-hig-subtle-hover border border-hig-hairline hig-interactive hig-focus cursor-pointer flex flex-col justify-between gap-4 text-left hover:shadow-md"
                        >
                          <div className="flex flex-col gap-2.5">
                            <div className="flex items-center justify-between gap-2">
                              <Badge tone={tone} dot>
                                {s.scenario}
                              </Badge>
                              {s.published_at && (
                                <span className="inline-flex items-center gap-1 text-[11px] text-hig-secondary">
                                  <Calendar className="w-3 h-3" />
                                  {s.published_at.split(',')[0]}
                                </span>
                              )}
                            </div>
                            <h4 className="text-[14px] font-semibold text-hig-text line-clamp-2 group-hover:text-hig-accent hig-interactive">
                              {s.title}
                            </h4>
                          </div>

                          <div className="pt-2 border-t border-hig-hairline flex items-center justify-between text-hig-sm">
                            <span className="text-hig-secondary text-xs truncate max-w-[180px]">
                              {s.category || 'Berita'}
                            </span>
                            <span className="inline-flex items-center gap-1 text-hig-accent font-medium text-xs group-hover:translate-x-0.5 hig-interactive">
                              Uji Sampel
                              <ArrowRight className="w-3.5 h-3.5" />
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </Card>

            {isAnalyzing && (
              <Card
                aria-live="polite"
                aria-busy="true"
                variant="glass"
                className="py-20 flex flex-col items-center justify-center gap-4 text-center"
              >
                <div className="w-14 h-14 rounded-full bg-hig-accent-tint flex items-center justify-center text-hig-accent">
                  <Loader2 className="w-7 h-7 animate-spin" />
                </div>
                <div className="text-hig-lg text-hig-text">Menganalisis Berita...</div>
                <p className="text-hig-body text-hig-secondary max-w-md">
                  Mengekstrak foto utama, membaca caption resmi, memeriksa tanggal terbit, dan
                  menjalankan inferensi model multimodal IndoBERT + CLIP.
                </p>
              </Card>
            )}

            {!isAnalyzing && !currentResult && (
              <div className="py-14 text-center rounded-[24px] border border-dashed border-hig-hairline-strong p-8 flex flex-col items-center justify-center gap-2">
                <div className="w-12 h-12 rounded-full bg-hig-subtle flex items-center justify-center text-hig-secondary mb-1">
                  <Sparkles className="w-5 h-5 text-hig-accent" />
                </div>
                <h3 className="text-hig-md text-hig-text">Belum Ada Pemeriksaan Berita Aktif</h3>
                <p className="text-hig-body text-hig-secondary max-w-md">
                  Ketikkan URL berita Kompas di atas atau klik salah satu dari sampel evaluasi di
                  atas untuk memulai pemeriksaan.
                </p>
              </div>
            )}

            {!isAnalyzing && currentResult && (
              <InspectorWorkspace
                data={currentResult}
                onRunWhatIf={(newCaption) =>
                  handleWhatIfReverify(currentResult, newCaption, setCurrentResult)
                }
                isReverifying={isReverifying}
              />
            )}
          </div>
        )}

        {/* TAB 2: SCRAPING TOPIK */}
        {activeTab === 'feed' && (
          <>
            {selectedFeedItem ? (
              <InspectorWorkspace
                data={selectedFeedItem}
                onBackToFeed={() => setSelectedFeedItem(null)}
                onRunWhatIf={(newCaption) =>
                  handleWhatIfReverify(selectedFeedItem, newCaption, setSelectedFeedItem)
                }
                isReverifying={isReverifying}
              />
            ) : (
              <LiveFeedView
                topics={health?.topics || DEFAULT_TOPICS}
                feedData={feedData}
                isLoading={isFeedLoading}
                onScrapeTopic={handleScrapeFeed}
                onSelectArticle={(item) => setSelectedFeedItem(item)}
              />
            )}
          </>
        )}

        {/* TAB 3: STUDIO MANUAL */}
        {activeTab === 'upload' && (
          <div className="flex flex-col gap-8">
            <Card variant="elevated" className="flex flex-col gap-8">
              <div>
                <Badge tone="accent" dot className="mb-2">
                  Studio Uji Bebas
                </Badge>
                <h1 className="text-hig-xl text-hig-text">Studio Verifikasi Manual</h1>
                <p className="text-hig-body text-hig-secondary mt-1 max-w-2xl">
                  Unggah gambar berita secara lokal dan tulis caption uji untuk mengevaluasi apakah
                  model mendeteksi keselarasan (True), salah deskripsi (Miscaptioned), atau salah
                  konteks (Out-of-Context).
                </p>
              </div>

              <form
                onSubmit={handleManualSubmit}
                className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start"
              >
                <div className="lg:col-span-5 flex flex-col gap-3">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    aria-label="Pilih berkas gambar"
                    onChange={(e) => handleFilePick(e.target.files?.[0])}
                    className="hidden"
                  />
                  <div
                    role="button"
                    tabIndex={0}
                    aria-label="Unggah foto berita"
                    onClick={() => fileInputRef.current?.click()}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
                    }}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault();
                      handleFilePick(e.dataTransfer.files?.[0]);
                    }}
                    className={`relative w-full aspect-[4/3] rounded-[20px] bg-hig-subtle border-2 ${
                      manualPreview
                        ? 'border-hig-hairline overflow-hidden'
                        : 'border-dashed border-hig-hairline-strong hover:border-hig-accent'
                    } hig-interactive hig-focus flex flex-col items-center justify-center p-4 text-center cursor-pointer group`}
                  >
                    {manualPreview ? (
                      <>
                        <img
                          src={manualPreview}
                          alt="Pratinjau unggahan"
                          className="w-full h-full object-contain rounded-hig-control"
                        />
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleClearManualFile();
                          }}
                          className="absolute top-3 right-3 w-8 h-8 rounded-full bg-black/60 text-white flex items-center justify-center hover:bg-black/80 hig-interactive"
                        >
                          <X className="w-4 h-4" />
                        </button>
                      </>
                    ) : (
                      <div className="flex flex-col items-center gap-3 p-6">
                        <div className="w-12 h-12 rounded-full bg-hig-accent-tint text-hig-accent flex items-center justify-center group-hover:scale-110 hig-interactive">
                          <UploadCloud className="w-6 h-6" />
                        </div>
                        <div>
                          <span className="text-hig-body font-semibold text-hig-text block">
                            Pilih atau Tarik Foto ke Sini
                          </span>
                          <span className="text-hig-sm text-hig-secondary mt-1 block">
                            Format JPG, PNG, atau WEBP
                          </span>
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                <div className="lg:col-span-7 flex flex-col gap-5">
                  <div className="flex flex-col gap-2">
                    <label className="text-hig-sm font-semibold text-hig-text">
                      Judul Berita (Opsional)
                    </label>
                    <Input
                      type="text"
                      placeholder="Contoh: Evakuasi Warga Terdampak Banjir di Jakarta Timur"
                      value={manualTitle}
                      onChange={(e) => setManualTitle(e.target.value)}
                    />
                  </div>

                  <div className="flex flex-col gap-2">
                    <label className="text-hig-sm font-semibold text-hig-text">
                      Teks Caption / Keterangan Gambar <span className="text-hig-accent">*</span>
                    </label>
                    <Textarea
                      rows={5}
                      placeholder="Tuliskan keterangan gambar berita yang ingin diuji kesesuaiannya..."
                      value={manualCaption}
                      onChange={(e) => setManualCaption(e.target.value)}
                    />
                  </div>

                  <Button
                    type="submit"
                    variant="primary"
                    disabled={isAnalyzing || !manualFile || !manualCaption.trim()}
                    className="w-full mt-2"
                  >
                    {isAnalyzing ? (
                      <>
                        <Loader2 className="w-4 h-4 animate-spin" />
                        <span>Menganalisis...</span>
                      </>
                    ) : (
                      <>
                        <span>Verifikasi Gambar & Caption</span>
                        <ArrowRight className="w-4 h-4" />
                      </>
                    )}
                  </Button>
                </div>
              </form>
            </Card>

            {!isAnalyzing && currentResult && (
              <InspectorWorkspace
                data={currentResult}
                onRunWhatIf={(newCaption) =>
                  handleWhatIfReverify(currentResult, newCaption, setCurrentResult)
                }
                isReverifying={isReverifying}
              />
            )}
          </div>
        )}
      </main>

      <ModelSheetModal
        open={modelModalOpen}
        onClose={() => setModelModalOpen(false)}
        health={health}
      />
    </div>
  );
};

export default App;
