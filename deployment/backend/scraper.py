from __future__ import annotations

import base64
import datetime
import html as ihtml
import io
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from PIL import Image, ImageOps

UA_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}

KOMPAS_ARTICLE_RE = re.compile(
    r'href="(https://[a-z]+\.kompas\.com/read/\d{4}/\d{2}/\d{2}/[^"?#]+)"'
)
FOTO_SRC_RE = re.compile(r'<img[^>]+src="([^"]+)"')
KOMPAS_CAPTION_RE = re.compile(r'<div class="photo__caption[^"]*"[^>]*>(.*?)</div>', re.S)
FOTO_PATH_RE = re.compile(r"/data/photo/[\w/.-]+")
SKIP_IMAGE_RE = re.compile(r"(logo|default|placeholder|avatar|icon|ads|banner)", re.I)

BULAN_ID = [
    "",
    "Januari",
    "Februari",
    "Maret",
    "April",
    "Mei",
    "Juni",
    "Juli",
    "Agustus",
    "September",
    "Oktober",
    "November",
    "Desember",
]

BULAN_MAP = {
    "jan": 1, "januari": 1, "january": 1,
    "feb": 2, "februari": 2, "february": 2,
    "mar": 3, "maret": 3, "march": 3,
    "apr": 4, "april": 4,
    "mei": 5, "may": 5,
    "jun": 6, "juni": 6, "june": 6,
    "jul": 7, "juli": 7, "july": 7,
    "agu": 8, "ags": 8, "agustus": 8, "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "okt": 10, "oktober": 10, "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "des": 12, "desember": 12, "dec": 12, "december": 12,
}

TOPIC_PRESETS = [
    {"slug": "banjir", "label": "Banjir", "group": "Bencana"},
    {"slug": "kebakaran", "label": "Kebakaran", "group": "Bencana"},
    {"slug": "gempa-bumi", "label": "Gempa Bumi", "group": "Bencana"},
    {"slug": "kecelakaan", "label": "Kecelakaan", "group": "Peristiwa"},
    {"slug": "korupsi", "label": "Korupsi", "group": "Hukum"},
    {"slug": "politik", "label": "Politik", "group": "Nasional"},
    {"slug": "demo", "label": "Demonstrasi", "group": "Nasional"},
    {"slug": "ekonomi", "label": "Ekonomi", "group": "Ekonomi"},
    {"slug": "transportasi", "label": "Transportasi", "group": "Infrastruktur"},
    {"slug": "kesehatan", "label": "Kesehatan", "group": "Sosial"},
    {"slug": "lingkungan", "label": "Lingkungan", "group": "Alam"},
    {"slug": "jakarta", "label": "Jakarta", "group": "Kota"},
    {"slug": "surabaya", "label": "Surabaya", "group": "Kota"},
]


def _plain(s: str) -> str:
    return re.sub(r"\s+", " ", ihtml.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def format_indonesian_date(raw: str | None, fallback_url: str | None = None) -> str:
    """Menormalisasi berbagai format tanggal meta/ISO/teks/URL menjadi format Indonesia yang rapi."""
    s = (raw or "").strip()
    if s:
        # 1. ISO / SQL: 2026-09-15T18:40:33+07:00 atau 2026-09-15 18:40:33 atau 2026/09/15
        m_iso = re.search(
            r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T\s]+(\d{1,2}):(\d{2}))?",
            s,
        )
        if m_iso:
            y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                if m_iso.group(4) and m_iso.group(5):
                    hh, mm = int(m_iso.group(4)), int(m_iso.group(5))
                    return f"{d} {BULAN_ID[mo]} {y}, {hh:02d}:{mm:02d} WIB"
                return f"{d} {BULAN_ID[mo]} {y}"

        # 2. Format DD/MM/YYYY, HH:MM WIB (misal Kompas .read__time: 15/09/2026, 18:40 WIB)
        m_dmy = re.search(
            r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?:[\s,.-]+(\d{1,2})[:.](\d{2}))?",
            s,
        )
        if m_dmy:
            d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                if m_dmy.group(4) and m_dmy.group(5):
                    hh, mm = int(m_dmy.group(4)), int(m_dmy.group(5))
                    return f"{d} {BULAN_ID[mo]} {y}, {hh:02d}:{mm:02d} WIB"
                return f"{d} {BULAN_ID[mo]} {y}"

        # 3. Format teks: "Selasa, 15 Sep 2026 18:40 WIB" atau "15 September 2026"
        m_txt = re.search(
            r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})(?:[\s,|-]+(\d{1,2})[:.](\d{2}))?",
            s,
        )
        if m_txt:
            d = int(m_txt.group(1))
            mo = BULAN_MAP.get(m_txt.group(2).lower(), 0)
            y = int(m_txt.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                if m_txt.group(4) and m_txt.group(5):
                    hh, mm = int(m_txt.group(4)), int(m_txt.group(5))
                    return f"{d} {BULAN_ID[mo]} {y}, {hh:02d}:{mm:02d} WIB"
                return f"{d} {BULAN_ID[mo]} {y}"

    if fallback_url:
        m_kompas = re.search(r"/read/(\d{4})/(\d{2})/(\d{2})/(\d{2})(\d{2})\d+/", fallback_url)
        if m_kompas:
            y, mo, d = int(m_kompas.group(1)), int(m_kompas.group(2)), int(m_kompas.group(3))
            hh, mm = int(m_kompas.group(4)), int(m_kompas.group(5))
            if 1 <= mo <= 12 and 1 <= d <= 31 and 0 <= hh <= 23 and 0 <= mm <= 59:
                return f"{d} {BULAN_ID[mo]} {y}, {hh:02d}:{mm:02d} WIB"
        m_url = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", fallback_url)
        if m_url:
            y, mo, d = int(m_url.group(1)), int(m_url.group(2)), int(m_url.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                return f"{d} {BULAN_ID[mo]} {y}"

    return ""


def _extract_published_date_raw(page: str, soup: BeautifulSoup | None = None, ld_date: str = "") -> str:
    # Cek meta umum lewat regex cepat (untuk jalur Kompas tanpa inisialisasi soup penuh)
    meta_patterns = [
        r'<meta[^>]+property="article:published_time"[^>]+content="([^"]+)"',
        r'<meta[^>]+content="([^"]+)"[^>]+property="article:published_time"',
        r'<meta[^>]+name="content_PublishedDate"[^>]+content="([^"]+)"',
        r'<meta[^>]+content="([^"]+)"[^>]+name="content_PublishedDate"',
        r'<meta[^>]+name="pubdate"[^>]+content="([^"]+)"',
        r'<meta[^>]+name="publishdate"[^>]+content="([^"]+)"',
        r'<meta[^>]+itemprop="datePublished"[^>]+content="([^"]+)"',
    ]
    for pat in meta_patterns:
        m = re.search(pat, page, re.I)
        if m and m.group(1).strip():
            return m.group(1).strip()

    if ld_date:
        return ld_date

    m_read_time = re.search(r'<div class="read__time[^"]*"[^>]*>(.*?)</div>', page, re.S)
    if m_read_time:
        return _plain(m_read_time.group(1))

    if soup is not None:
        time_el = soup.find("time")
        if time_el:
            dt = (time_el.get("datetime") or time_el.get_text(" ") or "").strip()
            if dt:
                return dt
        for sel in (".detail__date", ".read__time", ".date", ".post-date", ".article-date"):
            el = soup.select_one(sel)
            if el:
                txt = _plain(el.get_text(" "))
                if txt:
                    return txt

    return ""


def fetch_html(url: str, timeout: int = 20) -> str:
    parsed = urllib.parse.urlparse(url)
    headers = {
        **UA_HEADERS,
        "Referer": f"{parsed.scheme}://{parsed.netloc}/",
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        charset = resp.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="ignore")


def download_image(url: str, referer_url: str | None = None, timeout: int = 20) -> Image.Image:
    parsed = urllib.parse.urlparse(referer_url or url)
    headers = {
        **UA_HEADERS,
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        "Referer": f"{parsed.scheme}://{parsed.netloc}/",
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    im = Image.open(io.BytesIO(data))
    return ImageOps.exif_transpose(im).convert("RGB")


def image_to_data_url(im: Image.Image, max_side: int = 960, quality: int = 86) -> str:
    copy = im.copy()
    w, h = copy.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        copy = copy.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
    buf = io.BytesIO()
    copy.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _parse_kompas_strict(url: str, page: str) -> dict[str, Any] | None:
    i = page.find('<div class="cover-photo')
    j = page.find("<!-- photo carousel -->", i) if i >= 0 else -1
    blok = page[i:j] if (i >= 0 and j > i) else ""
    utuh = bool(blok)

    og_m = re.search(r'property="og:image"\s+content="([^"]+)"', page) or re.search(
        r'content="([^"]+)"\s+property="og:image"', page
    )
    title_m = re.search(r"<h1[^>]*>(.*?)</h1>", page, re.S)
    cat_m = re.search(r"//([a-z]+)\.kompas\.com/", url)

    img_m = FOTO_SRC_RE.search(blok) if utuh else None
    cap_m = KOMPAS_CAPTION_RE.search(blok) if utuh else None

    image_url = og_m.group(1).strip() if og_m else (img_m.group(1).strip() if img_m else "")
    caption = _plain(cap_m.group(1)) if (cap_m and utuh) else ""
    caption_source = "kompas_cover_photo"

    if caption and og_m and img_m:
        k_og = FOTO_PATH_RE.findall(og_m.group(1))
        k_img = FOTO_PATH_RE.findall(img_m.group(1))
        if k_og and k_img and k_og[-1] != k_img[-1]:
            image_url = img_m.group(1).strip()

    if not caption:
        any_cap = KOMPAS_CAPTION_RE.search(page)
        if any_cap:
            caption = _plain(any_cap.group(1))
            caption_source = "kompas_photo_caption"

    if not image_url or not caption:
        return None

    raw_pub = _extract_published_date_raw(page)
    published_at = format_indonesian_date(raw_pub, fallback_url=url)

    return {
        "url": url,
        "portal": "Kompas.com",
        "title": _plain(title_m.group(1)) if title_m else "",
        "image_url": image_url,
        "caption": caption,
        "category": cat_m.group(1) if cat_m else "berita",
        "published_at": published_at,
        "caption_source": caption_source,
    }


def _extract_jsonld_candidates(soup: BeautifulSoup) -> dict[str, str]:
    out: dict[str, str] = {}
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text() or ""
        if not raw.strip():
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        nodes = data if isinstance(data, list) else [data]
        for node in nodes:
            if not isinstance(node, dict):
                continue
            graph = node.get("@graph")
            if isinstance(graph, list):
                nodes.extend(g for g in graph if isinstance(g, dict))
            headline = node.get("headline") or node.get("name")
            if isinstance(headline, str) and not out.get("title"):
                out["title"] = _plain(headline)
            date_pub = node.get("datePublished") or node.get("dateCreated")
            if isinstance(date_pub, str) and not out.get("datePublished"):
                out["datePublished"] = date_pub.strip()
            img = node.get("image")
            if isinstance(img, dict):
                if isinstance(img.get("url"), str) and not out.get("image_url"):
                    out["image_url"] = img["url"].strip()
                if isinstance(img.get("caption"), str) and not out.get("caption"):
                    out["caption"] = _plain(img["caption"])
            elif isinstance(img, list) and img:
                first = img[0]
                if isinstance(first, str) and not out.get("image_url"):
                    out["image_url"] = first.strip()
                elif isinstance(first, dict):
                    if isinstance(first.get("url"), str) and not out.get("image_url"):
                        out["image_url"] = first["url"].strip()
                    if isinstance(first.get("caption"), str) and not out.get("caption"):
                        out["caption"] = _plain(first["caption"])
            elif isinstance(img, str) and not out.get("image_url"):
                out["image_url"] = img.strip()
    return out


PORTAL_CAPTION_SELECTORS = [
    ("div.photo__caption", "photo__caption"),
    ("figure.detail__media-image figcaption", "detik_figcaption"),
    (".detail__media-caption", "detik_media_caption"),
    ("figure figcaption", "html_figcaption"),
    ("figcaption", "figcaption"),
    ("div.ket_foto", "tribun_ket_foto"),
    (".foto-caption", "tempo_caption"),
    (".wp-caption-text", "wp_caption"),
    (".media__caption", "media_caption"),
    (".image-caption", "image_caption"),
]


def scrape_article(url: str) -> dict[str, Any]:
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc.lower()
    page = fetch_html(url)

    if "kompas.com" in host:
        kompas_res = _parse_kompas_strict(url, page)
        if kompas_res:
            return kompas_res

    soup = BeautifulSoup(page, "html.parser")
    ld = _extract_jsonld_candidates(soup)

    h1 = soup.find("h1")
    og_title = soup.find("meta", attrs={"property": "og:title"})
    title = (
        _plain(h1.get_text(" "))
        if h1
        else (ld.get("title") or (og_title.get("content", "").strip() if og_title else ""))
    )

    og_img = soup.find("meta", attrs={"property": "og:image"})
    tw_img = soup.find("meta", attrs={"name": "twitter:image"})
    image_url = ""
    for cand in [
        og_img.get("content", "").strip() if og_img else "",
        ld.get("image_url", ""),
        tw_img.get("content", "").strip() if tw_img else "",
    ]:
        if cand and not SKIP_IMAGE_RE.search(cand):
            image_url = urllib.parse.urljoin(url, cand)
            break

    if not image_url:
        fig_img = soup.select_one("article figure img, figure img, article img")
        if fig_img:
            src = fig_img.get("src") or fig_img.get("data-src") or ""
            if src and not SKIP_IMAGE_RE.search(src):
                image_url = urllib.parse.urljoin(url, src)

    caption = ""
    caption_source = ""
    for sel, source_name in PORTAL_CAPTION_SELECTORS:
        el = soup.select_one(sel)
        if el:
            txt = _plain(el.get_text(" "))
            if len(txt.split()) >= 4:
                caption = txt
                caption_source = source_name
                break

    if not caption and ld.get("caption") and len(ld["caption"].split()) >= 4:
        caption = ld["caption"]
        caption_source = "json_ld"

    if not caption:
        hero_img = soup.select_one("article img[alt], figure img[alt]")
        if hero_img:
            alt_txt = _plain(hero_img.get("alt", ""))
            if len(alt_txt.split()) >= 6 and alt_txt.lower() != title.lower():
                caption = alt_txt
                caption_source = "img_alt"

    if not caption:
        og_desc = soup.find("meta", attrs={"property": "og:description"}) or soup.find(
            "meta", attrs={"name": "description"}
        )
        if og_desc and og_desc.get("content"):
            caption = _plain(og_desc["content"])
            caption_source = "meta_description_fallback"

    portal = host.replace("www.", "")
    section_meta = soup.find("meta", attrs={"property": "article:section"})
    category = (
        _plain(section_meta["content"]).lower()
        if (section_meta and section_meta.get("content"))
        else portal.split(".")[0]
    )

    if not image_url:
        raise ValueError("Tidak dapat menemukan gambar utama pada halaman artikel tersebut.")
    if not caption:
        raise ValueError("Tidak dapat menemukan caption foto pada halaman artikel tersebut.")

    raw_pub = _extract_published_date_raw(page, soup=soup, ld_date=ld.get("datePublished", ""))
    published_at = format_indonesian_date(raw_pub, fallback_url=url)

    return {
        "url": url,
        "portal": portal,
        "title": title,
        "image_url": image_url,
        "caption": caption,
        "category": category,
        "published_at": published_at,
        "caption_source": caption_source,
    }


def scrape_kompas_topic_urls(tag: str, page: int = 1, max_urls: int = 16) -> list[str]:
    slug = re.sub(r"[^a-z0-9-]+", "-", tag.strip().lower()).strip("-")
    if not slug:
        slug = "banjir"
    tag_url = f"https://www.kompas.com/tag/{slug}?page={max(1, page)}"
    html = fetch_html(tag_url)
    seen: set[str] = set()
    urls: list[str] = []
    for u in KOMPAS_ARTICLE_RE.findall(html):
        if u not in seen:
            seen.add(u)
            urls.append(u)
            if len(urls) >= max_urls:
                break
    return urls


def scrape_kompas_feed(tag: str = "banjir", page: int = 1, limit: int = 6) -> list[dict[str, Any]]:
    candidate_urls = scrape_kompas_topic_urls(tag=tag, page=page, max_urls=max(limit * 3, 12))
    if not candidate_urls:
        return []

    def _safe_scrape(u: str) -> dict[str, Any] | None:
        try:
            art = scrape_article(u)
            if SKIP_IMAGE_RE.search(art["image_url"]):
                return None
            if len(art["caption"].split()) < 6:
                return None
            return art
        except Exception:
            return None

    articles: list[dict[str, Any]] = []
    seen_photos: set[str] = set()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_safe_scrape, candidate_urls):
            if res is None:
                continue
            m = FOTO_PATH_RE.search(res["image_url"])
            pkey = m.group(0) if m else res["image_url"]
            if pkey in seen_photos:
                continue
            seen_photos.add(pkey)
            articles.append(res)
            if len(articles) >= limit:
                break
    return articles


TEMPO_RSS_FEEDS = [
    "https://rss.tempo.co/",
    "https://rss.tempo.co/nasional",
    "https://rss.tempo.co/bisnis",
]


def _extract_tempo_category(link: str) -> str:
    parsed = urllib.parse.urlparse(link)
    host = parsed.netloc.lower()
    sub = host.split(".")[0]
    if sub and sub not in ("www", "rss", "tempo"):
        return sub
    parts = [p for p in parsed.path.split("/") if p]
    if parts and parts[0] not in ("read",):
        return parts[0].lower()
    return "berita"


def _fetch_tempo_rss_items(feed_url: str) -> list[dict[str, Any]]:
    xml_text = fetch_html(feed_url, timeout=15)
    root = ET.fromstring(xml_text)
    items: list[dict[str, Any]] = []
    for item in root.findall(".//item"):
        title = _plain(item.findtext("title") or "")
        link = (item.findtext("link") or "").strip()
        img = (item.findtext("img") or "").strip()
        desc = _plain(item.findtext("description") or "")
        pub_raw = (item.findtext("pubDate") or "").strip()

        if not link or not img or SKIP_IMAGE_RE.search(img):
            continue
        if len(desc.split()) < 5:
            continue

        items.append(
            {
                "url": link,
                "portal": "Tempo.co",
                "title": title,
                "image_url": img,
                "caption": desc,
                "category": _extract_tempo_category(link),
                "published_at": format_indonesian_date(pub_raw, fallback_url=link),
                "caption_source": "tempo_rss",
            }
        )
    return items


def _safe_fetch_tempo_rss(feed_url: str) -> list[dict[str, Any]]:
    try:
        return _fetch_tempo_rss_items(feed_url)
    except Exception:
        return []


def scrape_tempo_feed(
    tag: str = "banjir",
    page: int = 1,
    limit: int = 6,
    fallback_latest: bool = True,
) -> list[dict[str, Any]]:
    raw_lists: list[list[dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=len(TEMPO_RSS_FEEDS)) as pool:
        for res in pool.map(_safe_fetch_tempo_rss, TEMPO_RSS_FEEDS):
            raw_lists.append(res)

    seen_urls: set[str] = set()
    all_items: list[dict[str, Any]] = []
    for lst in raw_lists:
        for it in lst:
            if it["url"] not in seen_urls:
                seen_urls.add(it["url"])
                all_items.append(it)

    if not all_items:
        return []

    query = re.sub(r"[-_]+", " ", (tag or "").strip().lower())
    tokens = [t for t in re.split(r"\s+", query) if len(t) >= 2]

    exact_matches: list[dict[str, Any]] = []
    partial_matches: list[dict[str, Any]] = []
    for it in all_items:
        haystack = f"{it['title']} {it['caption']} {it['category']} {it['url']}".lower()
        if query and query in haystack:
            exact_matches.append(it)
        elif tokens and any(tok in haystack for tok in tokens):
            partial_matches.append(it)

    matched = exact_matches + partial_matches
    pool_items = matched if matched else (all_items if fallback_latest else [])
    start = max(0, (max(1, page) - 1) * limit)
    return pool_items[start : start + limit]


def scrape_news_feed(
    tag: str = "banjir",
    page: int = 1,
    limit: int = 6,
    source: str = "all",
) -> list[dict[str, Any]]:
    src = (source or "all").lower()
    if src == "kompas":
        return scrape_kompas_feed(tag=tag, page=page, limit=limit)
    if src == "tempo":
        return scrape_tempo_feed(tag=tag, page=page, limit=limit, fallback_latest=True)

    half = max(1, (limit + 1) // 2)

    def _get_kompas() -> list[dict[str, Any]]:
        try:
            return scrape_kompas_feed(tag=tag, page=page, limit=limit)
        except Exception:
            return []

    def _get_tempo() -> list[dict[str, Any]]:
        try:
            return scrape_tempo_feed(tag=tag, page=page, limit=limit, fallback_latest=True)
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_k = pool.submit(_get_kompas)
        fut_t = pool.submit(_get_tempo)
        kompas_items = fut_k.result()
        tempo_items = fut_t.result()

    merged: list[dict[str, Any]] = []
    k_idx, t_idx = 0, 0
    while len(merged) < limit and (k_idx < len(kompas_items) or t_idx < len(tempo_items)):
        if k_idx < len(kompas_items) and (k_idx < half or t_idx >= len(tempo_items)):
            merged.append(kompas_items[k_idx])
            k_idx += 1
        if len(merged) >= limit:
            break
        if t_idx < len(tempo_items) and (t_idx < half or k_idx >= len(kompas_items)):
            merged.append(tempo_items[t_idx])
            t_idx += 1
        elif k_idx < len(kompas_items):
            merged.append(kompas_items[k_idx])
            k_idx += 1

    return merged[:limit]


def load_curated_samples(repo_root: Path) -> list[dict[str, Any]]:
    articles_file = repo_root / "data" / "03_articles.jsonl"
    mc_file = repo_root / "data" / "05_mc_raw.jsonl"

    samples: list[dict[str, Any]] = []
    art_by_url: dict[str, dict[str, Any]] = {}

    if articles_file.exists():
        with open(articles_file, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= 300:
                    break
                if line.strip():
                    row = json.loads(line)
                    art_by_url[row["url"]] = row

    true_picks = list(art_by_url.values())[:3]
    for i, a in enumerate(true_picks):
        samples.append(
            {
                "id": f"sample-true-{i}",
                "ground_truth": "true",
                "scenario": "Berita Asli (True)",
                "title": a["title"],
                "url": a["url"],
                "image_url": a["image"],
                "caption": a["caption"],
                "category": a["category"],
                "published_at": format_indonesian_date(None, fallback_url=a["url"]),
                "note": "Pasangan gambar dan caption asli dari Kompas.com",
            }
        )

    if mc_file.exists():
        mc_count = 0
        with open(mc_file, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not row.get("valid"):
                    continue
                src_art = art_by_url.get(row["source"])
                changed_tokens = row.get("changed", [])
                samples.append(
                    {
                        "id": f"sample-mc-{mc_count}",
                        "ground_truth": "miscaptioned",
                        "scenario": "Miscaptioned",
                        "title": src_art["title"] if src_art else "Sampel Evaluasi Miscaptioned",
                        "url": row["source"],
                        "image_url": row["image"],
                        "caption": row["caption"],
                        "caption_orig": row.get("caption_orig"),
                        "changed_tokens": changed_tokens,
                        "category": src_art["category"] if src_art else "evaluasi",
                        "published_at": format_indonesian_date(None, fallback_url=row["source"]),
                        "note": f"Perubahan: {' → '.join(changed_tokens[:2])}" if len(changed_tokens) >= 2 else "Caption dimodifikasi",
                    }
                )
                mc_count += 1
                if mc_count >= 3:
                    break

    vals = list(art_by_url.values())
    if len(vals) >= 10:
        ooc_pairs = [(vals[3], vals[8]), (vals[5], vals[9])]
        for i, (cap_art, img_art) in enumerate(ooc_pairs):
            samples.append(
                {
                    "id": f"sample-ooc-{i}",
                    "ground_truth": "out-of-context",
                    "scenario": "Out-of-Context",
                    "title": cap_art["title"],
                    "url": cap_art["url"],
                    "image_url": img_art["image"],
                    "caption": cap_art["caption"],
                    "category": cap_art["category"],
                    "published_at": format_indonesian_date(None, fallback_url=cap_art["url"]),
                    "note": f"Foto diambil dari berita lain ({img_art['category']})",
                }
            )

    return samples
