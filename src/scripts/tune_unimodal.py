from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from src.lib.data import PairDataset, load_pairs
from src.lib.metrics import append_ledger, count_params, done_ids, read_ledger, score
from src.lib.models import build_model
from src.lib.run import Run, loader_generator, seed_worker, set_seed

ROOT = Path(__file__).resolve().parents[2]
RESULTS_MAIN = ROOT / "results" / "main"
RESULTS_UNI = ROOT / "results" / "unimodal"
DOCS = ROOT / "reports" / "docs"
FIG = ROOT / "reports" / "figures" / "03_experiments"
RUNS = RESULTS_UNI / "runs"
SMOKE = os.getenv("SMOKE", "0") == "1"
LEDGER = RESULTS_UNI / ("ledger_unimodal_smoke.csv" if SMOKE else "ledger_unimodal.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 727
MAX_LEN = 128
IMG = 224
WARMUP = 0.1
BIRU = "#3b6ea5"
MERAH = "#b5654a"
HIJAU = "#4a8c6f"

GRID = [(1e-5, 0.1), (1e-5, 0.3), (2e-5, 0.1), (2e-5, 0.3), (5e-5, 0.1), (5e-5, 0.3)]
MODAL = {
    "teks": {"teks": "indobert", "gambar": None, "tune": "U", "oof": "P", "final": "W"},
    "gambar": {"teks": None, "gambar": "clip", "tune": "V", "oof": "Q", "final": "X"},
}

plt.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 160, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": ":",
    "legend.frameon": False, "legend.fontsize": 7,
})


def class_weights(rows):
    counts = defaultdict(int)
    for r in rows:
        counts[r["label"]] += 1
    names = ["true", "out-of-context", "miscaptioned"]
    w = torch.tensor([len(rows) / (3 * counts.get(n, 1)) for n in names], dtype=torch.float)
    return w.to(DEVICE)


def make_loader(rows, tok, shuffle, seed):
    return DataLoader(
        PairDataset(rows, tok, MAX_LEN, IMG), batch_size=16, shuffle=shuffle,
        num_workers=4, pin_memory=True, worker_init_fn=seed_worker,
        generator=loader_generator(seed),
    )


@torch.no_grad()
def evaluate(model, dl):
    model.eval()
    probs, ys, ids = [], [], []
    for batch in dl:
        batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            logits = model(batch)
        probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
        ys.append(batch["label"].cpu().numpy())
        ids.append(batch["index"].cpu().numpy())
    return np.concatenate(ys), np.concatenate(probs), np.concatenate(ids)


def build(cfg, run):
    return build_model({"teks": cfg["teks"], "gambar": cfg["gambar"], "dropout": run.dropout})


def train_val(run: Run, cfg, train_rows, val_rows, tok) -> dict:
    if run.run_id in done_ids(LEDGER) and os.getenv("FORCE", "0") != "1":
        print("lewati:", run.run_id)
        return next(r for r in read_ledger(LEDGER) if r["run_id"] == run.run_id)

    set_seed(run.seed)
    tr = make_loader(train_rows, tok, True, run.seed)
    va = make_loader(val_rows, tok, False, run.seed)
    model = build(cfg, run).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=class_weights(train_rows))
    opt = torch.optim.AdamW(model.parameters(), lr=run.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    steps = len(tr) * run.max_epochs
    sched = get_cosine_schedule_with_warmup(opt, int(WARMUP * steps), steps)

    best_f1, best_ep, best_state, bad = -1.0, 0, None, 0
    epoch = 0
    for epoch in range(1, run.max_epochs + 1):
        model.train()
        for batch in tr:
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
        y, p, _ = evaluate(model, va)
        f1 = score(y, p.argmax(1))["f1_macro"]
        print(f"  {run.run_id} epoch {epoch} f1_macro {f1:.4f}")
        if f1 > best_f1:
            best_f1, best_ep, bad = f1, epoch, 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= run.patience:
                break

    model.load_state_dict(best_state)
    y, p, ids = evaluate(model, va)
    sc = score(y, p.argmax(1))
    torch.save(best_state, RUNS / f"{run.run_id}.pt")
    np.savez(RUNS / f"{run.run_id}-val.npz", ids=ids, y=y, prob=p)
    row = run.row() | {
        "epochs_run": epoch, "epoch_best": best_ep,
        "acc": round(sc["acc"], 4), "bal_acc": round(sc["bal_acc"], 4),
        "f1_macro": round(sc["f1_macro"], 4), "f1_true": round(sc["f1_true"], 4),
        "f1_ooc": round(sc["f1_ooc"], 4), "f1_mc": round(sc["f1_mc"], 4),
        "val_n": len(val_rows), "params": count_params(model), "catatan": "fold0-val",
    }
    append_ledger(row, LEDGER)
    del model, opt, crit, scaler, tr, va, sched
    torch.cuda.empty_cache()
    return row


def train_test(run: Run, cfg, train_rows, test_rows, epochs: int, tok) -> dict:
    if run.run_id in done_ids(LEDGER) and os.getenv("FORCE", "0") != "1":
        print("lewati:", run.run_id)
        return next(r for r in read_ledger(LEDGER) if r["run_id"] == run.run_id)

    set_seed(run.seed)
    tr = make_loader(train_rows, tok, True, run.seed)
    te = make_loader(test_rows, tok, False, run.seed)
    model = build(cfg, run).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=class_weights(train_rows))
    opt = torch.optim.AdamW(model.parameters(), lr=run.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    steps = len(tr) * epochs
    sched = get_cosine_schedule_with_warmup(opt, int(WARMUP * steps), steps)

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in tr:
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
        print(f"  {run.run_id} epoch {epoch}/{epochs}")

    y, p, ids = evaluate(model, te)
    sc = score(y, p.argmax(1))
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, RUNS / f"{run.run_id}.pt")
    np.savez(RUNS / f"{run.run_id}-test.npz", ids=ids, y=y, prob=p)
    row = run.row() | {
        "epochs_run": epochs, "epoch_best": epochs,
        "acc": round(sc["acc"], 4), "bal_acc": round(sc["bal_acc"], 4),
        "f1_macro": round(sc["f1_macro"], 4), "f1_true": round(sc["f1_true"], 4),
        "f1_ooc": round(sc["f1_ooc"], 4), "f1_mc": round(sc["f1_mc"], 4),
        "val_n": len(test_rows), "params": count_params(model), "catatan": "test-700",
    }
    append_ledger(row, LEDGER)
    del model, opt, crit, scaler, tr, te, sched
    torch.cuda.empty_cache()
    return row


def build_pairs(rows):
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


def pairwise(run_id, pairs):
    p = np.load(RUNS / f"{run_id}-test.npz")["prob"][:, 0]
    return float(np.mean([p[a] > p[b] for a, b in pairs])) if pairs else float("nan")


def run_modality(name: str, pool, test, tok, do_oof: bool) -> dict:
    cfg = MODAL[name]
    train_ex = [r for r in pool if r["fold"] != 0]
    val_ex = [r for r in pool if r["fold"] == 0]
    if SMOKE:
        def head(rows, n=100):
            out = []
            for lab in ["true", "out-of-context", "miscaptioned"]:
                out += [r for r in rows if r["label"] == lab][:n]
            return out
        train_ex, val_ex = head(train_ex), head(val_ex, 50)

    print(f"\n=== {name}: tuning 6 run ===")
    for i, (lr, do) in enumerate(GRID, 1):
        run = Run(f"{cfg['tune']}{i}", f"unimodal_tuning_{name}", cfg["teks"], cfg["gambar"], "none",
                  lr=lr, dropout=do, batch=16, seed=SEED, max_epochs=8, patience=3)
        if SMOKE:
            run = replace(run, max_epochs=1, patience=1)
        train_val(run, cfg, train_ex, val_ex, tok)

    led = pd.DataFrame(read_ledger(LEDGER))
    led["f1_macro"] = pd.to_numeric(led["f1_macro"], errors="coerce")
    tun = led[led.kode.str.startswith(cfg["tune"]) & led.kode.str[1:].str.isdigit()]
    best = tun.sort_values("f1_macro", ascending=False).iloc[0]
    best_lr, best_do = float(best["lr"]), float(best["dropout"])
    print(f"{name}: terbaik lr={best_lr:g} do={best_do:g} f1={best['f1_macro']:.4f}")

    if do_oof and not SMOKE:
        print(f"=== {name}: OOF 5 fold ===")
        for k in range(5):
            run = Run(f"{cfg['oof']}{k + 1}", f"unimodal_oof_{name}", cfg["teks"], cfg["gambar"], "none",
                      lr=best_lr, dropout=best_do, batch=16, seed=SEED, max_epochs=8, patience=3)
            tr = [r for r in pool if r["fold"] != k]
            va = [r for r in pool if r["fold"] == k]
            train_val(run, cfg, tr, va, tok)
        led = pd.DataFrame(read_ledger(LEDGER))
        led["epoch_best"] = pd.to_numeric(led["epoch_best"], errors="coerce")
        oof = led[led.kode.str.startswith(cfg["oof"]) & led.kode.str[1:].str.isdigit()]
        epochs = int(np.median(oof["epoch_best"].tolist()))
    else:
        epochs = int(best["epoch_best"])

    print(f"=== {name}: final 3 seed, {epochs} epoch ===")
    for i, seed in enumerate([SEED, SEED + 1, SEED + 2], 1):
        run = Run(f"{cfg['final']}{i}", f"unimodal_final_{name}", cfg["teks"], cfg["gambar"], "none",
                  lr=best_lr, dropout=best_do, batch=16, seed=seed, max_epochs=epochs, patience=3)
        if SMOKE:
            run = replace(run, max_epochs=1, patience=1)
            epochs_run = 1
        else:
            epochs_run = epochs
        train_test(run, cfg, pool if not SMOKE else train_ex, test[:150] if SMOKE else test, epochs_run, tok)

    return {"modal": name, "lr": best_lr, "dropout": best_do, "epochs": epochs}


def fig_tuning() -> None:
    led = pd.DataFrame(read_ledger(LEDGER))
    for col in ["f1_macro", "lr", "dropout"]:
        led[col] = pd.to_numeric(led[col], errors="coerce")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (name, cfg) in zip(axes, MODAL.items()):
        sub = led[led.kode.str.startswith(cfg["tune"]) & led.kode.str[1:].str.isdigit()]
        if not len(sub):
            ax.axis("off")
            continue
        sub = sub.sort_values("f1_macro")
        labels = [f"{r.kode} lr={r.lr:g} do={r.dropout:g}" for _, r in sub.iterrows()]
        ax.barh(labels, sub.f1_macro, color=BIRU)
        for y, v in enumerate(sub.f1_macro):
            ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=7)
        ax.set_title(f"Tuning {name}")
        ax.set_xlabel("macro-F1")
        ax.set_xlim(0, 0.8)
    fig.tight_layout()
    fig.savefig(FIG / ("14_unimodal_tuning_smoke.png" if SMOKE else "14_unimodal_tuning.png"))
    plt.close(fig)


def fig_compare(test) -> None:
    led = pd.DataFrame(read_ledger(LEDGER))
    led["f1_macro"] = pd.to_numeric(led["f1_macro"], errors="coerce")
    rows, names = [], []
    pairs = build_pairs(test)
    detail = []
    for name, cfg in MODAL.items():
        sub = led[led.kode.str.startswith(cfg["final"]) & led.kode.str[1:].str.isdigit()]
        if len(sub):
            rows.append(sub.f1_macro.mean())
            names.append(f"{name} saja")
            detail.append((name, sub.f1_macro.mean(), float(np.nanmean([pairwise(r, pairs) for r in sub.run_id]))))
    main = pd.read_csv(RESULTS_MAIN / "ledger.csv")
    main["f1_macro"] = pd.to_numeric(main.f1_macro, errors="coerce")
    z = main[main.kode.isin(["Z1", "Z2", "Z3"])]
    if len(z):
        rows.append(z.f1_macro.mean())
        names.append("fusion")
        detail.append(("fusion", z.f1_macro.mean(), float("nan")))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.bar(names, rows, color=[MERAH, HIJAU, BIRU][: len(rows)])
    for x, v in enumerate(rows):
        ax.text(x, v + 0.006, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("macro-F1 di test 700")
    ax.set_title("Perbandingan unimodal dan fusion")
    fig.tight_layout()
    fig.savefig(FIG / ("15_unimodal_vs_fusion_smoke.png" if SMOKE else "15_unimodal_vs_fusion.png"))
    plt.close(fig)

    lines = ["# Hasil tuning unimodal", "", "| Modalitas | macro-F1 test | pairwise test |", "|---|---|---|"]
    for name, f1, pw in detail:
        lines.append(f"| {name} | {f1:.4f} | {pw:.4f} |" if not np.isnan(pw) else f"| {name} | {f1:.4f} | - |")
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / ("unimodal_results_smoke.md" if SMOKE else "unimodal_results.md")).write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modal", choices=["teks", "gambar", "both"], default="both")
    args = ap.parse_args()

    set_seed(SEED)
    rows = load_pairs()
    pool = [r for r in rows if r["split"] == "pool"]
    test = [r for r in rows if r["split"] == "test"]
    tok = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
    RUNS.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    todo = ["teks", "gambar"] if args.modal == "both" else [args.modal]
    hasil = [run_modality(n, pool, test, tok, do_oof=(n == "teks")) for n in todo]

    fig_tuning()
    fig_compare(test[:150] if SMOKE else test)
    print(json.dumps(hasil, indent=2))
    print("ledger:", LEDGER.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
