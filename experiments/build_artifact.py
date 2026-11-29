from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from experiments.lib.data import PairDataset, load_pairs
from experiments.lib.metrics import score
from experiments.lib.models import build_model
from experiments.lib.run import loader_generator, seed_worker, set_seed

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "final_indobert_clip_xattn_uni"
DEPLOY = ROOT / "deploy"

CFG = {
    "teks": "indobert",
    "gambar": "clip",
    "fusion": "xattn_uni",
    "d": 256,
    "heads": 4,
    "layers": 1,
    "bidirectional": False,
    "dropout": 0.1,
    "max_len": 128,
    "img_size": 224,
    "lr": 1e-5,
    "batch": 16,
    "epochs": 7,
    "seed": 727,
    "classes": ["true", "out-of-context", "miscaptioned"],
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def class_weights(rows: list[dict]) -> torch.Tensor:
    counts = defaultdict(int)
    for r in rows:
        counts[r["label"]] += 1
    names = ["true", "out-of-context", "miscaptioned"]
    w = torch.tensor([len(rows) / (3 * counts.get(n, 1)) for n in names], dtype=torch.float)
    return w.to(DEVICE)


@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    probs, ys = [], []
    for batch in loader:
        batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            logits = model(batch)
        probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        ys.append(batch["label"].cpu().numpy())
    return np.concatenate(ys), np.concatenate(probs)


def build_pairs(rows: list[dict]) -> list[tuple[int, int]]:
    idx = defaultdict(list)
    for i, r in enumerate(rows):
        idx[(r["source"], r["image"])].append(i)
    pairs = []
    for ids in idx.values():
        ts = [i for i in ids if rows[i]["label"] == "true"]
        ms = [i for i in ids if rows[i]["label"] == "miscaptioned"]
        if ts and ms:
            for m in ms:
                pairs.append((ts[0], m))
    return pairs


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    set_seed(CFG["seed"])
    rows = load_pairs()
    pool = [r for r in rows if r["split"] == "pool"]
    test = [r for r in rows if r["split"] == "test"]
    print(f"pool {len(pool)} | test {len(test)}")

    tok = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
    train_ds = PairDataset(pool, tok, max_len=CFG["max_len"], image_size=CFG["img_size"])
    test_ds = PairDataset(test, tok, max_len=CFG["max_len"], image_size=CFG["img_size"])
    train_loader = DataLoader(
        train_ds, batch_size=CFG["batch"], shuffle=True, num_workers=4, pin_memory=True,
        worker_init_fn=seed_worker, generator=loader_generator(CFG["seed"]),
    )
    test_loader = DataLoader(
        test_ds, batch_size=CFG["batch"], shuffle=False, num_workers=4, pin_memory=True,
        worker_init_fn=seed_worker, generator=loader_generator(CFG["seed"]),
    )

    model = build_model(CFG).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=class_weights(pool))
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    steps = len(train_loader) * CFG["epochs"]
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=int(0.1 * steps), num_training_steps=steps
    )

    t0 = time.perf_counter()
    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                loss = crit(model(batch), batch["label"])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        print(f"epoch {epoch}/{CFG['epochs']} loss {total / len(train_loader):.4f}")
    wall = time.perf_counter() - t0
    print(f"latih selesai: {wall / 60:.1f} menit")

    y, p = predict_all(model, test_loader)
    sc = score(y, p.argmax(1))
    pairs = build_pairs(test)
    pw = float(np.mean([p[a, 0] > p[b, 0] for a, b in pairs])) if pairs else None
    print({k: round(v, 4) for k, v in sc.items() if k != "confusion"})
    print("pairwise", round(pw, 4) if pw is not None else None)

    ART.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, ART / "model.pt")
    torch.save({k: v.half() for k, v in state.items()}, ART / "model_fp16.pt")
    tok.save_pretrained(ART / "tokenizer")
    for name in ("models.py", "predict.py", "README.md"):
        src = DEPLOY / name
        if src.exists():
            shutil.copy2(src, ART / name)

    meta = dict(CFG)
    meta["metrics_test"] = {k: round(float(v), 4) for k, v in sc.items() if k != "confusion"}
    meta["confusion_test"] = sc["confusion"]
    meta["pairwise_test"] = round(pw, 4) if pw is not None else None
    meta["wall_clock_s"] = round(wall, 1)
    (ART / "config.json").write_text(json.dumps(meta, indent=2))

    sums = {p.name: sha256(p) for p in sorted(ART.iterdir()) if p.is_file()}
    (ART / "SHA256SUMS").write_text("\n".join(f"{v}  {k}" for k, v in sums.items()) + "\n")

    print("artifact:", ART.relative_to(ROOT))
    for name, size in sorted((p.name, p.stat().st_size) for p in ART.iterdir() if p.is_file()):
        print(f"  {name:20s} {size / 1e6:8.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
