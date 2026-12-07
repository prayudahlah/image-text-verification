from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoTokenizer

from models import build_model

CLASSES = ["true", "out-of-context", "miscaptioned"]


def letterbox(im: Image.Image, size: int) -> Image.Image:
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    im = im.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def load_model(artifact_dir: str | Path, device: str = "cpu"):
    art = Path(artifact_dir)
    cfg = json.loads((art / "config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(art / "tokenizer")
    model = build_model(cfg).to(device)
    weights = art / "model.pt"
    if not weights.exists():
        weights = art / "model_fp16.pt"
    if not weights.exists():
        raise FileNotFoundError(
            f"tidak ada model.pt atau model_fp16.pt di {art}"
        )
    state = torch.load(weights, map_location=device, weights_only=True)
    state = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model, tokenizer, cfg


@torch.no_grad()
def predict(model, tokenizer, cfg, image, caption: str, device: str = "cpu") -> dict:
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    pixel = letterbox(image, cfg["img_size"])
    pixel = torch.from_numpy(np.asarray(pixel, dtype="uint8").copy()).permute(2, 0, 1).float().div(255.0)
    enc = tokenizer(
        caption,
        truncation=True,
        max_length=cfg["max_len"],
        padding="max_length",
        return_tensors="pt",
    )
    batch = {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
        "pixel_values": pixel.unsqueeze(0).to(device),
    }
    logits = model(batch)
    prob = torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()
    idx = int(prob.argmax())
    return {
        "label": CLASSES[idx],
        "prob": {c: round(float(p), 4) for c, p in zip(CLASSES, prob)},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Prediksi kesesuaian gambar dan caption")
    ap.add_argument("--artifact", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--image", required=True)
    ap.add_argument("--caption", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, tokenizer, cfg = load_model(args.artifact, args.device)
    hasil = predict(model, tokenizer, cfg, args.image, args.caption, args.device)
    print(json.dumps(hasil, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
