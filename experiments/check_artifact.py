from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from experiments.lib.data import PairDataset, load_pairs
from experiments.lib.metrics import score

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "final_indobert_clip_xattn_uni"

sys.path.insert(0, str(ART))
from models import build_model  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    probs, ys = [], []
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        logits = model(batch)
        probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
        ys.append(batch["label"].cpu().numpy())
    return np.concatenate(ys), np.concatenate(probs)


def main() -> int:
    cfg = json.loads((ART / "config.json").read_text())
    tok = AutoTokenizer.from_pretrained(ART / "tokenizer")
    test = [r for r in load_pairs() if r["split"] == "test"]
    loader = DataLoader(PairDataset(test, tok, cfg["max_len"], cfg["img_size"]), batch_size=16, shuffle=False)

    model = build_model(cfg).to(DEVICE)
    model.load_state_dict(torch.load(ART / "model.pt", map_location=DEVICE, weights_only=True))
    y, p = evaluate(model, loader)
    sc = score(y, p.argmax(1))
    print("fp32:", {k: round(v, 4) for k, v in sc.items() if k != "confusion"})
    print("config:", cfg["metrics_test"])
    for k in ["acc", "bal_acc", "f1_macro", "f1_true", "f1_ooc", "f1_mc"]:
        print(f"  {k:10s} hitung {sc[k]:.4f} | config {cfg['metrics_test'][k]:.4f} | selisih {abs(sc[k] - cfg['metrics_test'][k]):.4f}")

    model16 = build_model(cfg).to(DEVICE)
    model16.load_state_dict(torch.load(ART / "model_fp16.pt", map_location=DEVICE, weights_only=True))
    y16, p16 = evaluate(model16, loader)
    agree = float((p.argmax(1) == p16.argmax(1)).mean())
    print(f"fp16 vs fp32: kesamaan label {agree:.4f}, selisih prob maks {np.abs(p - p16).max():.4f}")

    print("\ncontoh prediksi:")
    for i in [0, 1, 2]:
        r = test[i]
        print(f"  aktual {r['label']:15s} -> prediksi {cfg['classes'][p[i].argmax()]:15s} "
              f"P(true)={p[i, 0]:.3f} | {r['caption'][:70]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
