from __future__ import annotations

import io
import sys
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent
DEPLOYMENT_DIR = BACKEND_DIR.parent
REPO_ROOT = DEPLOYMENT_DIR.parent
MODEL_DIR = DEPLOYMENT_DIR / "model"

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from predict import load_model, predict  # noqa: E402
from scraper import (  # noqa: E402
    TOPIC_PRESETS,
    download_image,
    format_indonesian_date,
    image_to_data_url,
    load_curated_samples,
    scrape_article,
    scrape_news_feed,
)

app = FastAPI(
    title="VeritasID — News Image-Caption Verification API",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model_bundle: tuple[Any, Any, dict[str, Any], str] | None = None
_image_cache: OrderedDict[str, tuple[Image.Image, str]] = OrderedDict()
MAX_CACHE = 36


def get_model_bundle() -> tuple[Any, Any, dict[str, Any], str]:
    global _model_bundle
    if _model_bundle is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, tokenizer, cfg = load_model(MODEL_DIR, device=device)
        _model_bundle = (model, tokenizer, cfg, device)
    return _model_bundle


def get_cached_remote_image(image_url: str, referer_url: str | None = None) -> tuple[Image.Image, str]:
    if image_url in _image_cache:
        _image_cache.move_to_end(image_url)
        return _image_cache[image_url]
    im = download_image(image_url, referer_url=referer_url)
    data_url = image_to_data_url(im)
    _image_cache[image_url] = (im, data_url)
    if len(_image_cache) > MAX_CACHE:
        _image_cache.popitem(last=False)
    return im, data_url


@app.on_event("startup")
def _startup() -> None:
    get_model_bundle()


class VerifyUrlRequest(BaseModel):
    url: str = Field(..., min_length=5)
    custom_caption: str | None = None


class VerifyRemotePairRequest(BaseModel):
    image_url: str = Field(..., min_length=5)
    caption: str = Field(..., min_length=3)
    title: str | None = None
    article_url: str | None = None
    category: str | None = None
    portal: str | None = None
    published_at: str | None = None


class ScrapeFeedRequest(BaseModel):
    topic: str = Field(default="banjir", min_length=2)
    page: int = Field(default=1, ge=1, le=200)
    limit: int = Field(default=6, ge=1, le=12)
    source: Literal["all", "kompas", "tempo"] = "all"


@app.get("/api/health")
def health() -> dict[str, Any]:
    _, _, cfg, device = get_model_bundle()
    weights = "model.pt" if (MODEL_DIR / "model.pt").exists() else "model_fp16.pt"
    return {
        "status": "ok",
        "device": device,
        "weights": weights,
        "cfg": cfg,
        "topics": TOPIC_PRESETS,
    }


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    return {"items": load_curated_samples(REPO_ROOT)}


@app.post("/api/verify/url")
def verify_from_url(req: VerifyUrlRequest) -> dict[str, Any]:
    model, tokenizer, cfg, device = get_model_bundle()
    try:
        art = scrape_article(req.url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gagal mengambil artikel dari URL sumber: {exc}",
        ) from exc

    try:
        im, data_url = get_cached_remote_image(art["image_url"], referer_url=art["url"])
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Artikel berhasil dibaca, tetapi gagal mengunduh gambar utama: {exc}",
        ) from exc

    caption_used = (req.custom_caption or art["caption"]).strip()
    verification = predict(model, tokenizer, cfg, im, caption_used, device=device)

    return {
        "article": {
            **art,
            "caption_used": caption_used,
            "image_data_url": data_url,
        },
        "verification": verification,
    }


@app.post("/api/verify/remote-pair")
def verify_remote_pair(req: VerifyRemotePairRequest) -> dict[str, Any]:
    model, tokenizer, cfg, device = get_model_bundle()
    try:
        im, data_url = get_cached_remote_image(req.image_url, referer_url=req.article_url)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gagal mengunduh gambar dari URL: {exc}",
        ) from exc

    verification = predict(model, tokenizer, cfg, im, req.caption, device=device)
    pub = req.published_at or format_indonesian_date(None, fallback_url=req.article_url)

    return {
        "article": {
            "url": req.article_url or "",
            "portal": req.portal or "Kompas.com",
            "title": req.title or "",
            "image_url": req.image_url,
            "caption": req.caption,
            "caption_used": req.caption,
            "category": req.category or "berita",
            "published_at": pub,
            "caption_source": "custom_or_sample",
            "image_data_url": data_url,
        },
        "verification": verification,
    }


@app.post("/api/verify/upload")
async def verify_upload(
    image: UploadFile = File(...),
    caption: str = Form(...),
    title: str = Form(""),
) -> dict[str, Any]:
    model, tokenizer, cfg, device = get_model_bundle()
    if not caption.strip():
        raise HTTPException(status_code=422, detail="Caption tidak boleh kosong.")

    raw = await image.read()
    try:
        pil_im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Berkas gambar tidak valid: {exc}") from exc

    data_url = image_to_data_url(pil_im)
    verification = predict(model, tokenizer, cfg, pil_im, caption.strip(), device=device)

    return {
        "article": {
            "url": "",
            "portal": "Unggahan Manual",
            "title": title.strip() or (image.filename or "Pemeriksaan Gambar Manual"),
            "image_url": "",
            "caption": caption.strip(),
            "caption_used": caption.strip(),
            "category": "studio",
            "published_at": "",
            "caption_source": "manual_upload",
            "image_data_url": data_url,
        },
        "verification": verification,
    }


@app.post("/api/scrape/feed")
def scrape_and_verify_feed(req: ScrapeFeedRequest) -> dict[str, Any]:
    model, tokenizer, cfg, device = get_model_bundle()
    try:
        articles = scrape_news_feed(
            tag=req.topic,
            page=req.page,
            limit=req.limit,
            source=req.source,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gagal melakukan scraping topik '{req.topic}' ({req.source}): {exc}",
        ) from exc

    if not articles:
        return {
            "topic": req.topic,
            "source": req.source,
            "page": req.page,
            "stats": {"total": 0, "true": 0, "miscaptioned": 0, "out-of-context": 0},
            "items": [],
        }

    def _fetch_img(art: dict[str, Any]) -> tuple[dict[str, Any], Image.Image, str] | None:
        try:
            im, data_url = get_cached_remote_image(art["image_url"], referer_url=art["url"])
            return art, im, data_url
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        downloaded = [r for r in pool.map(_fetch_img, articles) if r is not None]

    items: list[dict[str, Any]] = []
    counts = {"true": 0, "miscaptioned": 0, "out-of-context": 0}

    for art, im, data_url in downloaded:
        ver = predict(model, tokenizer, cfg, im, art["caption"], device=device)
        counts[ver["label"]] = counts.get(ver["label"], 0) + 1
        items.append(
            {
                "article": {
                    **art,
                    "caption_used": art["caption"],
                    "image_data_url": data_url,
                },
                "verification": ver,
            }
        )

    return {
        "topic": req.topic,
        "source": req.source,
        "page": req.page,
        "stats": {
            "total": len(items),
            **counts,
        },
        "items": items,
    }


FRONTEND_DIST = DEPLOYMENT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
