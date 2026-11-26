#!/usr/bin/env python3
"""
make_phase1_figures.py - figures for reports/04_phase1_baselines_report.docx (English,
    publication style of fig_style.py: PNG 300 DPI + vector PDF)

Input : outputs/logs/baselines_4090/runs_baselines.csv, summary_baselines.csv (summarize_baselines.py)
Output: outputs/figures/report_phase1/
  fig1_overall_metrics.png      Accuracy, Macro-F1, Balanced Accuracy, AUC: slice (filled) and patient
                                (hollow) level, mean +- std over 5 folds
  fig2_class_sensitivity.png    per-class sensitivity (slice level), mean +- std over 5 folds
  fig3_fold_variability.png     Macro-F1 per outer fold (seed mean) for every backbone
  fig4_efficiency.png           Macro-F1 versus number of parameters (log scale)

Colours: Okabe-Ito colour-blind-safe palette, fixed order per backbone (identity also given by the row label).
Usage:  python scripts/reporting/make_phase1_figures.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import BACKBONE as NAMES, GRID, INK2, SEQ, TERMS, save, style_axes  # noqa: E402

LOGS = ROOT / "outputs" / "logs" / "baselines_4090"
OUT = ROOT / "outputs" / "figures" / "report_phase1"
ORDER = ["resnet50", "convnext_tiny", "efficientnet_b0", "mobilenetv3_large", "shufflenet_v2_x1_0"]
COLOR = dict(zip(ORDER, SEQ))
PARAMS_M = {"resnet50": 23.51, "convnext_tiny": 27.82, "efficientnet_b0": 4.01, "mobilenetv3_large": 2.97,
            "shufflenet_v2_x1_0": 1.26}   # measured with the 3-class CAM head (see report)
SURFACE = "white"


def style(ax):
    style_axes(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def dot_panel(ax, summ, metric, title, patient=True, xlim=None):
    y = np.arange(len(ORDER))[::-1]
    for yi, b in zip(y, ORDER):
        r = summ.loc[b]
        m, s = r[f"test_slice_{metric}_mean"] * 100, r[f"test_slice_{metric}_std"] * 100
        ax.errorbar(m, yi + (0.14 if patient else 0), xerr=s, fmt="o", ms=6.5, color=COLOR[b], ecolor=COLOR[b],
                    elinewidth=1.4, capsize=0, mec=SURFACE, mew=1.2, zorder=3)
        if patient:
            pm_, ps = r[f"test_patient_{metric}_mean"] * 100, r[f"test_patient_{metric}_std"] * 100
            ax.errorbar(pm_, yi - 0.14, xerr=ps, fmt="D", ms=5.5, mfc=SURFACE, color=COLOR[b], ecolor=COLOR[b],
                        elinewidth=1.4, capsize=0, mew=1.4, zorder=3)
    ax.set_yticks(y, [NAMES[b] for b in ORDER])
    ax.set_title(title)
    ax.set_xlabel("%")
    if xlim:
        ax.set_xlim(*xlim)
    style(ax)


def shared_xlim(summ, metrics, levels):
    lo, hi = [], []
    for m in metrics:
        for lv in levels:
            mean, std = summ[f"test_{lv}_{m}_mean"] * 100, summ[f"test_{lv}_{m}_std"] * 100
            lo.append((mean - std).min())
            hi.append((mean + std).max())
    a, b = min(lo), min(max(hi), 100)
    pad = (b - a) * 0.08
    return a - pad, min(b + pad, 100.5)


def fig1(summ):
    metrics = [("acc", "Accuracy"), ("macro_f1", "Macro-F1"), ("bal_acc", "Balanced Accuracy"), ("auc", "AUC-ROC")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), sharey=True)
    xl = shared_xlim(summ, [m for m, _ in metrics[:3]], ["slice", "patient"])
    for i, (ax, (m, t)) in enumerate(zip(axes, metrics)):
        dot_panel(ax, summ, m, t, xlim=None if m == "auc" else xl)
        if i:
            ax.tick_params(labelleft=False)
    h = [plt.Line2D([], [], marker="o", ls="", color=INK2, ms=6, label=TERMS["slice"]),
         plt.Line2D([], [], marker="D", ls="", mfc=SURFACE, color=INK2, ms=5, mew=1.3, label=TERMS["patient"])]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, OUT / "fig1_overall_metrics")


def fig2(summ):
    cls = [("sens_meningioma", "Meningioma"), ("sens_glioma", "Glioma"), ("sens_pituitary", "Pituitary")]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), sharey=True)
    xl = shared_xlim(summ, [c for c, _ in cls], ["slice"])
    for i, (ax, (c, t)) in enumerate(zip(axes, cls)):
        dot_panel(ax, summ, c, f"Sensitivity – {t}", patient=False, xlim=xl)
        if i:
            ax.tick_params(labelleft=False)
    fig.tight_layout()
    save(fig, OUT / "fig2_class_sensitivity")


def fig3(runs):
    pf = runs.groupby(["backbone", "fold"]).test_slice_macro_f1.mean().unstack() * 100
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for b in ORDER:
        v = pf.loc[b]
        ax.plot(v.index, v.values, color=COLOR[b], lw=1.8, marker="o", ms=6, mec=SURFACE, mew=1.2, zorder=3,
                label=NAMES[b])
    ax.set_xticks(range(1, 6), [f"Fold {k}" for k in range(1, 6)])
    ax.set_xlim(0.8, 5.2)
    ax.legend(loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.1), fontsize=8)
    ax.set_ylabel("Slice-level Macro-F1 (%)")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, OUT / "fig3_fold_variability")


def fig4(summ):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for b in ORDER:
        r = summ.loc[b]
        m, s = r["test_slice_macro_f1_mean"] * 100, r["test_slice_macro_f1_std"] * 100
        ax.errorbar(PARAMS_M[b], m, yerr=s, fmt="o", ms=8, color=COLOR[b], ecolor=COLOR[b], elinewidth=1.4,
                    capsize=0, mec=SURFACE, mew=1.4, zorder=3)
        dx, dy, ha = {"mobilenetv3_large": (-9, 4, "right"), "efficientnet_b0": (9, -12, "left"),
                      "resnet50": (-9, 4, "right")}.get(b, (9, 4, "left"))
        ax.annotate(NAMES[b], (PARAMS_M[b], m), xytext=(dx, dy), textcoords="offset points", fontsize=8.5,
                    color=INK2, ha=ha)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"])
    ax.set_xlim(0.9, 60)
    ax.set_xlabel("Parameters (millions, log scale)")
    ax.set_ylabel("Slice-level Macro-F1 (%)")
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, OUT / "fig4_efficiency")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(LOGS / "summary_baselines.csv").set_index("backbone")
    runs = pd.read_csv(LOGS / "runs_baselines.csv")
    fig1(summ)
    fig2(summ)
    fig3(runs)
    fig4(summ)
    print(f"saved 4 figures to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
