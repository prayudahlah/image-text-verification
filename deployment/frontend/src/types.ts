export type VerificationLabel = 'true' | 'miscaptioned' | 'out-of-context';
export type NewsSource = 'all' | 'kompas' | 'tempo';

export interface VerificationResult {
  label: VerificationLabel;
  prob: Record<VerificationLabel, number>;
}

export interface ArticleData {
  url: string;
  portal: string;
  title: string;
  image_url: string;
  caption: string;
  caption_used: string;
  category: string;
  published_at?: string;
  caption_source: string;
  image_data_url: string;
}

export interface VerifyEnvelope {
  article: ArticleData;
  verification: VerificationResult;
}

export interface TopicPreset {
  slug: string;
  label: string;
  group: string;
}

export interface ModelConfig {
  teks: string;
  gambar: string;
  fusion: string;
  d: number;
  heads: number;
  layers: number;
  classes: string[];
  metrics_test: Record<string, number>;
  pairwise_test: number;
}

export interface HealthResponse {
  status: string;
  device: string;
  weights: string;
  cfg: ModelConfig;
  topics: TopicPreset[];
}

export interface SampleItem {
  id: string;
  ground_truth: VerificationLabel;
  scenario: string;
  title: string;
  url: string;
  image_url: string;
  caption: string;
  caption_orig?: string;
  changed_tokens?: string[];
  category: string;
  published_at?: string;
  note: string;
}

export interface FeedResponse {
  topic: string;
  source?: NewsSource;
  page: number;
  stats: {
    total: number;
    true: number;
    miscaptioned: number;
    'out-of-context': number;
  };
  items: VerifyEnvelope[];
}
