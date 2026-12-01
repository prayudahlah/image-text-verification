import { FeedResponse, HealthResponse, NewsSource, SampleItem, VerifyEnvelope } from './types';

const API_BASE = import.meta.env.VITE_API_BASE || '';

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Permintaan gagal (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) message = body.detail;
    } catch {
      message = `Permintaan gagal (${res.status})`;
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  return handleJson<HealthResponse>(res);
}

export async function fetchSamples(): Promise<SampleItem[]> {
  const res = await fetch(`${API_BASE}/api/samples`);
  const data = await handleJson<{ items: SampleItem[] }>(res);
  return data.items;
}

export async function verifyByUrl(url: string, customCaption?: string): Promise<VerifyEnvelope> {
  const res = await fetch(`${API_BASE}/api/verify/url`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url, custom_caption: customCaption }),
  });
  return handleJson<VerifyEnvelope>(res);
}

export async function verifyRemotePair(payload: {
  image_url: string;
  caption: string;
  title?: string;
  article_url?: string;
  category?: string;
  portal?: string;
  published_at?: string;
}): Promise<VerifyEnvelope> {
  const res = await fetch(`${API_BASE}/api/verify/remote-pair`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleJson<VerifyEnvelope>(res);
}

export async function verifyManualUpload(
  file: File,
  caption: string,
  title?: string
): Promise<VerifyEnvelope> {
  const form = new FormData();
  form.append('image', file);
  form.append('caption', caption);
  if (title) form.append('title', title);
  const res = await fetch(`${API_BASE}/api/verify/upload`, {
    method: 'POST',
    body: form,
  });
  return handleJson<VerifyEnvelope>(res);
}

export async function scrapeTopicFeed(
  topic: string,
  page = 1,
  limit = 6,
  source: NewsSource = 'all'
): Promise<FeedResponse> {
  const res = await fetch(`${API_BASE}/api/scrape/feed`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ topic, page, limit, source }),
  });
  return handleJson<FeedResponse>(res);
}
