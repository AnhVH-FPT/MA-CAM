#!/usr/bin/env python3
"""
make_x5090_figures.py - figures of the RTX 5090 extension (amendment 02c) for report 09 and the manuscript.

  fig1_mask_budget   CAM Pointing Game and slice Macro-F1 versus the share of training patients with a tumorMask
                     (0 % = Baseline, 100 % = MA-CAM; MobileNetV3-L, 5 folds x seeds 0-4; mean +- SD over runs)
  fig2_controls      per-run CAM Pointing Game (left) and slice Macro-F1 (right) of Baseline, multi-task
                     segmentation and MA-CAM on MobileNetV3-L, and Baseline / MA-CAM on ResNet-50 (seeds 0-4)
  fig4_mask_quality  E6 / E7: CAM PG and Macro-F1 with true masks, bounding boxes (100 % / 25 %) and shifted masks
  fig3_seeds         E1: per-seed (5-fold mean) difference MA-CAM - Baseline in slice Macro-F1 (10 seeds) with
                     the non-inferiority margin -2 pp, and in CAM Pointing Game
Data: outputs/logs/x5090/{x5090_runs.csv, x5090_mask_curve.csv} (summarize_x5090.py).
Usage: python scripts/reporting/make_x5090_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import C, GRID, INK2, MUTED, OI, plt, save, style_axes  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
L = ROOT / "outputs" / "logs" / "x5090"
OUT = ROOT / "outputs" / "figures" / "report_x5090"
SEG_C = OI["purple"]


def fig_mask(Cv):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    fr = Cv.mask_fraction_pct.values
    x = np.arange(len(fr))                                   # categorical axis: 0, 1, 5, 10, 25, 50, 100 %
    for ax, m, lab in ((axes[0], "xai_pg", "CAM Pointing Game (%)"), (axes[1], "slice_macro_f1", "Slice Macro-F1 (%)")):
        y, e = 100 * Cv[f"{m}_mean"].values, 100 * Cv[f"{m}_std"].values
        ax.errorbar(x, y, yerr=e, color=C["h2"], marker="o", ms=5, lw=1.5, capsize=3, zorder=3)
        ax.scatter([0], [y[0]], color=C["baseline"], s=40, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:d}" for v in fr])
        ax.set_xlabel("Training patients with a tumor mask (%)")
        ax.set_ylabel(lab)
        style_axes(ax, grid="y")
    r = Cv.set_index("mask_fraction_pct")
    if "pg_gain_retention" in r and 25 in r.index:
        axes[0].text(int(np.flatnonzero(fr == 25)[0]), 100 * r.loc[25, "xai_pg_mean"] - 9,
                     f"{100 * r.loc[25, 'pg_gain_retention']:.0f}% of gain", ha="left", va="top", fontsize=7.5,
                     color=INK2)
    axes[0].set_title("(a) Localization")
    axes[1].set_title("(b) Accuracy")
    axes[0].text(0.25, 100 * Cv.xai_pg_mean.iloc[0], "Baseline", ha="left", va="center", fontsize=7.5, color=C["baseline"])
    fig.tight_layout()
    return save(fig, OUT / "fig1_mask_budget")


def fig_controls(R):
    groups = [("Baseline (MobileNetV3-L)", "Baseline", C["baseline"]),
              ("Multi-task segmentation (MobileNetV3-L)", "Multi-task seg.", SEG_C),
              ("MA-CAM (MobileNetV3-L)", "MA-CAM", C["h2"]),
              ("Baseline (ResNet-50)", "Baseline", C["baseline"]),
              ("MA-CAM (ResNet-50)", "MA-CAM", C["h2"])]
    R = R[R.seed < 5]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    rng = np.random.default_rng(0)
    pos = [0, 1, 2, 3.6, 4.6]
    for ax, m, lab in ((axes[0], "xai_pg", "CAM Pointing Game (%)"), (axes[1], "slice_macro_f1", "Slice Macro-F1 (%)")):
        for p, (cfg, _, col) in zip(pos, groups):
            v = 100 * R[R.config == cfg][m].values
            if not len(v):
                continue
            ax.scatter(p + rng.uniform(-0.15, 0.15, len(v)), v, s=10, color=col, alpha=0.55, linewidth=0, zorder=2)
            ax.plot([p - 0.25, p + 0.25], [v.mean()] * 2, color=INK2, lw=1.6, zorder=3)
        ax.set_xticks(pos)
        ax.set_xticklabels([g[1] for g in groups], rotation=30, ha="right", fontsize=8)
        ax.axvline(2.8, color=GRID, lw=1)
        ax.set_ylabel(lab)
        style_axes(ax, grid="y")
        lo, hi = ax.get_ylim()
        for xm, t in ((1, "MobileNetV3-L"), (4.1, "ResNet-50")):
            ax.text(xm, hi, t, ha="center", va="bottom", fontsize=7.5, color=MUTED)
    axes[0].set_title("(a) Localization", pad=12)
    axes[1].set_title("(b) Accuracy", pad=12)
    fig.tight_layout()
    return save(fig, OUT / "fig2_controls")


def fig_seeds(R):
    a = R[R.config == "MA-CAM (MobileNetV3-L)"].set_index(["fold", "seed"])
    b = R[R.config == "Baseline (MobileNetV3-L)"].set_index(["fold", "seed"])
    ii = a.index.intersection(b.index)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, m, lab, margin in ((axes[0], "slice_macro_f1", "Δ Slice Macro-F1 (pp)", -2),
                               (axes[1], "xai_pg", "Δ CAM Pointing Game (pp)", None)):
        d = 100 * (a.loc[ii, m] - b.loc[ii, m]).groupby(level="seed").mean()
        ax.bar(d.index, d.values, color=[C["h2"] if v >= 0 else C["baseline"] for v in d.values], width=0.65)
        ax.axhline(0, color=MUTED, lw=0.8)
        if margin is not None:
            ax.axhline(margin, color=INK2, lw=1, ls="--")
            ax.text(9.4, margin, "NI margin", ha="right", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(d.index)
        ax.set_xlabel("Seed (5-fold mean)")
        ax.set_ylabel(lab)
        style_axes(ax, grid="y")
    axes[0].set_title("(a) Accuracy, MA-CAM − Baseline")
    axes[1].set_title("(b) Localization, MA-CAM − Baseline")
    fig.tight_layout()
    return save(fig, OUT / "fig3_seeds")


def fig_quality(R):
    """E6 / E7: CAM PG of MA-CAM trained with true masks, bounding boxes, or masks moved away from the tumour."""
    groups = [("Baseline (MobileNetV3-L)", "Baseline", C["baseline"]),
              ("MA-CAM, shifted masks (control)", "Shifted\nmask", MUTED),
              ("MA-CAM, box masks (25 %)", "Box\n25 %", C["h2"]),
              ("MA-CAM, box masks (100 %)", "Box\n100 %", C["h2"]),
              ("MA-CAM, 25 % masks", "Mask\n25 %", C["h2"]),
              ("MA-CAM (MobileNetV3-L)", "Mask\n100 %", C["h2"])]
    R = R[R.seed < 5]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    rng = np.random.default_rng(0)
    for ax, m, lab in ((axes[0], "xai_pg", "CAM Pointing Game (%)"), (axes[1], "slice_macro_f1", "Slice Macro-F1 (%)")):
        for p, (cfg, _, col) in enumerate(groups):
            v = 100 * R[R.config == cfg][m].dropna().values
            if not len(v):
                continue
            hollow = "box" in cfg
            ax.scatter(p + rng.uniform(-0.15, 0.15, len(v)), v, s=10, facecolor="white" if hollow else col,
                       edgecolor=col, linewidth=0.8, alpha=0.8, zorder=2)
            ax.plot([p - 0.25, p + 0.25], [v.mean()] * 2, color=INK2, lw=1.6, zorder=3)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[1] for g in groups], fontsize=7.5)
        ax.set_ylabel(lab)
        style_axes(ax, grid="y")
    axes[0].set_title("(a) Localization")
    axes[1].set_title("(b) Accuracy")
    fig.tight_layout()
    return save(fig, OUT / "fig4_mask_quality")


def main():
    R = pd.read_csv(L / "x5090_runs.csv")
    Cv = pd.read_csv(L / "x5090_mask_curve.csv")
    for p in (fig_mask(Cv), fig_controls(R), fig_seeds(R), fig_quality(R)):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
