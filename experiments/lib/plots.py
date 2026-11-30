from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BIRU = "#3b6ea5"
MERAH = "#b5654a"
HIJAU = "#4a8c6f"
KUNING = "#c9a227"


def barh(labels, values, title, xlabel="macro-F1", xmax=0.8, color=BIRU, figsize=None):
    n = len(list(labels))
    fig, ax = plt.subplots(figsize=figsize or (7.0, max(2.4, 0.34 * n + 0.8)))
    ax.barh(labels, values, color=color)
    for y, v in enumerate(values):
        ax.text(v + xmax * 0.006, y, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def per_class(df: pd.DataFrame, labels, title, ylim=(0, 0.9)):
    x = np.arange(len(df))
    w = 0.26
    fig, ax = plt.subplots(figsize=(max(6.4, 1.0 * len(df) + 3), 3.8))
    for i, (col, name, color) in enumerate(
        [("f1_true", "true", BIRU), ("f1_ooc", "out-of-context", MERAH), ("f1_mc", "miscaptioned", HIJAU)]
    ):
        ax.bar(x + (i - 1) * w, df[col], width=w, label=name, color=color)
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylim(*ylim)
    ax.set_ylabel("F1")
    ax.legend(ncol=3, loc="upper left")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def heatmap(pivot: pd.DataFrame, title, xlabel="dropout", ylabel="learning rate"):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    im = ax.imshow(pivot.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), [f"{c:g}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [f"{v:g}" for v in pivot.index])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                    color="white" if v > np.nanmax(pivot.values) * 0.72 else "black")
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, label="macro-F1")
    fig.tight_layout()
    return fig


def band_bar(labels, values, title, ylabel="macro-F1", ylim=None, color=HIJAU):
    values = np.asarray(values, dtype=float)
    mean, std = values.mean(), values.std(ddof=1)
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.bar(labels, values, color=color)
    ax.axhline(mean, color=MERAH, linestyle="--", linewidth=1.2, label=f"rata-rata {mean:.4f}")
    ax.axhspan(mean - std, mean + std, color=MERAH, alpha=0.08, label=f"±1 sd ({std:.4f})")
    for x, v in enumerate(values):
        ax.text(x, v + 0.004, f"{v:.4f}", ha="center", fontsize=8)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def confusion(cm, labels, title):
    cm = np.asarray(cm)
    pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=20)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("prediksi")
    ax.set_ylabel("aktual")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.0%}", ha="center", va="center",
                    color="white" if pct[i, j] > 0.55 else "black", fontsize=8)
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, label="proporsi per baris")
    fig.tight_layout()
    return fig


def curves(df: pd.DataFrame, kodes, title):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    sub = df[df.kode.isin(kodes)]
    for kode, g in sub.groupby("kode"):
        ax.plot(g.epoch, g.f1_macro, marker="o", markersize=3, linewidth=1.2, label=kode)
    ax.set_xlabel("epoch")
    ax.set_ylabel("F1 validasi")
    ax.set_title(title)
    ax.legend(ncol=3, fontsize=6)
    fig.tight_layout()
    return fig
