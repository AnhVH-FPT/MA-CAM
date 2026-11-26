#!/usr/bin/env python3
"""
make_phase4_figures.py - figures of Phase 4 (CPU deployment, RQ4) for reports/08 and the manuscript.

  fig1_pareto            end-to-end p50 latency (4 intra-op threads) vs (a) slice Macro-F1 and (b) Pointing Game of
                         the true-class CAM; FP32 / FP16 / INT8 of the five baselines and MA-CAM; step line = Pareto
                         frontier (lower latency, higher score)
  fig2_latency_breakdown p50 of preprocessing, network and post-processing (CAM + abstention), FP32, 1 and 4 threads
  fig3_conversion        per-fold change of slice Macro-F1 versus FP32 after FP16 / INT8 conversion; band = +-0.5 pp
                         (pre-registered H2d tolerance)
Data: outputs/logs/phase4/{summary_phase4.csv, fidelity.csv} (run_phase4.py --summarize).
Usage: python scripts/reporting/make_phase4_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import C, GRID, INK2, MUTED, plt, save, style_axes  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
L4 = ROOT / "outputs" / "logs" / "phase4"
OUT = ROOT / "outputs" / "figures" / "report_phase4"
ORDER = ["baseline_resnet50", "baseline_convnext_tiny", "baseline_efficientnet_b0", "baseline_mobilenetv3_large",
         "baseline_shufflenet_v2_x1_0", "h2_mobilenetv3_large"]
LABEL = {"baseline_resnet50": "ResNet-50", "baseline_convnext_tiny": "ConvNeXt-Tiny",
         "baseline_efficientnet_b0": "EfficientNet-B0", "baseline_mobilenetv3_large": "MobileNetV3-Large",
         "baseline_shufflenet_v2_x1_0": "ShuffleNetV2 ×1.0", "h2_mobilenetv3_large": "MA-CAM (MobileNetV3-L)"}
SHORT = {"baseline_resnet50": "ResNet-50", "baseline_convnext_tiny": "ConvNeXt-Tiny",
         "baseline_efficientnet_b0": "EfficientNet-B0", "baseline_mobilenetv3_large": "MobileNetV3-L",
         "baseline_shufflenet_v2_x1_0": "ShuffleNetV2", "h2_mobilenetv3_large": "MA-CAM (MobileNetV3-L)"}
# label anchors in data units (x = ms, y = %) for panels (a) Macro-F1 and (b) Pointing Game
LABEL_POS = {"macro_f1": {"h2_mobilenetv3_large": (11, 95.1), "baseline_efficientnet_b0": (31, 95.1),
                          "baseline_resnet50": (36, 92.6), "baseline_convnext_tiny": (45, 95.1),
                          "baseline_mobilenetv3_large": (22, 91.0), "baseline_shufflenet_v2_x1_0": (22, 90.2)},
             "pg": {"h2_mobilenetv3_large": (21, 78), "baseline_efficientnet_b0": (24, 58),
                    "baseline_shufflenet_v2_x1_0": (24, 53), "baseline_mobilenetv3_large": (24, 28),
                    "baseline_resnet50": (36, 47), "baseline_convnext_tiny": (40, 24)}}
YLIM = {"macro_f1": (82.5, 95.6), "pg": (10, 88)}
PREC = {"fp32": ("FP32", "o"), "fp16": ("FP16", "s"), "int8": ("INT8", "^"), "int8full": ("INT8, all ops", "D")}


def color(m):
    return C["h2"] if m.startswith("h2") else C["baseline"]


def frontier(x, y):
    """Indices of Pareto-optimal points (minimise x, maximise y), sorted by x."""
    idx = np.argsort(x, kind="stable")
    keep, best = [], -np.inf
    for i in idx:
        if y[i] > best:
            keep.append(i)
            best = y[i]
    return keep


def fig_pareto(S):
    s = S[(S.threads == 4) & S.model.isin(ORDER)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, col, ttl in ((axes[0], "macro_f1", "(a) Slice Macro-F1 (%)"), (axes[1], "pg", "(b) Pointing Game of CAM (%)")):
        x, y = s.total_p50_ms.values, 100 * s[col].values
        fr = frontier(x, y)
        fx, fy = x[fr], y[fr]
        ax.step(np.r_[fx, 58], np.r_[fy, fy[-1]], where="post", color=MUTED, lw=1, ls="--", zorder=1,
                label="Pareto frontier")
        for _, r in s.iterrows():
            lab, mk = PREC[r.precision]
            full = r.precision != "int8full"
            ax.scatter(r.total_p50_ms, 100 * r[col], marker=mk, s=34 if mk != "D" else 26, zorder=3,
                       facecolor=color(r.model) if full else "white", edgecolor=color(r.model) if not full else "white",
                       linewidth=1.0)
        # one direct label per model (FP32 point), placed in empty space with a thin leader line
        for m, (tx, ty) in LABEL_POS[col].items():
            r = s[(s.model == m) & (s.precision == "fp32")].iloc[0]
            ax.annotate(SHORT[m], (r.total_p50_ms, 100 * r[col]), xytext=(tx, ty), textcoords="data", fontsize=7.5,
                        color=INK2, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=3))
        ax.set_xlim(10, 58)
        ax.axvline(50, color=GRID, lw=1.2, zorder=0)
        ax.set_ylim(*YLIM[col])
        ax.text(49.5, YLIM[col][0], "50 ms", ha="right", va="bottom", fontsize=7.5, color=MUTED)
        ax.set_xlabel("End-to-end latency, p50 (ms, 4 threads)")
        ax.set_title(ttl)
        style_axes(ax, grid="y")
    hs = [plt.Line2D([], [], marker=PREC[p][1], ls="", color=INK2, markerfacecolor=INK2 if p != "int8full" else "white",
                     label=PREC[p][0] if p != "int8full" else "INT8, all ops (ConvNeXt, post hoc)")
          for p in PREC]
    hs += [plt.Line2D([], [], marker="o", ls="", color=C["baseline"], label="Baseline"),
           plt.Line2D([], [], marker="o", ls="", color=C["h2"], label="MA-CAM (proposed)"),
           plt.Line2D([], [], ls="--", color=MUTED, label="Pareto frontier")]
    fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
    fig.tight_layout()
    return save(fig, OUT / "fig1_pareto")


def fig_breakdown(S):
    s = S[(S.precision == "fp32") & S.model.isin(ORDER)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    stages = [("pre_p50_ms", "Preprocessing", "#bdbdbd"), ("net_p50_ms", "Network (ONNX Runtime)", "#525252"),
              ("post_p50_ms", "CAM + abstention", "#000000")]
    ylab = [LABEL[m] for m in ORDER][::-1]
    for ax, th in zip(axes, (1, 4)):
        t = s[s.threads == th].set_index("model").loc[ORDER[::-1]]
        left = np.zeros(len(t))
        for col, lab, colr in stages:
            ax.barh(range(len(t)), t[col].values, left=left, color=colr, height=0.62, label=lab,
                    edgecolor="white", linewidth=1)
            left += t[col].values
        for i, v in enumerate(t.total_p50_ms.values):
            ax.text(v + 1.5, i, f"{v:.1f}", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels(ylab)
        ax.set_xlabel("p50 latency (ms)")
        ax.set_title(f"({'ab'[th == 4]}) FP32, {th} thread{'s' if th > 1 else ''}")
        ax.set_xlim(0, max(left) * 1.15)
        style_axes(ax, grid="x")
    axes[0].legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    return save(fig, OUT / "fig2_latency_breakdown")


def fig_conversion(F):
    f = F[F.status == "ok"].copy()
    base = f[f.precision == "fp32"].set_index(["model", "fold"]).macro_f1
    f["d"] = 100 * (f.macro_f1.values - base.reindex(list(zip(f.model, f.fold))).values)
    precs = ["fp16", "int8", "int8full"]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.axhspan(-0.5, 0.5, color=GRID, zorder=0)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    width = 0.26
    for i, m in enumerate(ORDER):
        for j, p in enumerate(precs):
            d = f[(f.model == m) & (f.precision == p)].d.values
            if not len(d):
                continue
            xpos = i + (j - 1) * width
            lab, mk = PREC[p]
            full = p != "int8full"
            ax.scatter(np.full(len(d), xpos), d, marker=mk, s=16, facecolor=color(m) if full else "white",
                       edgecolor=color(m), linewidth=0.9, zorder=3, alpha=0.9)
            ax.plot([xpos - 0.09, xpos + 0.09], [d.mean()] * 2, color=INK2, lw=1.4, zorder=4)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([LABEL[m].replace(" (MobileNetV3-L)", "\n(MobileNetV3-L)") for m in ORDER], fontsize=8)
    ax.set_ylabel("Δ Slice Macro-F1 vs FP32 (pp)")
    ax.text(2.2, 0.62, "±0.5 pp tolerance", ha="left", va="bottom", fontsize=7.5, color=MUTED)
    hs = [plt.Line2D([], [], marker=PREC[p][1], ls="", color=INK2, markerfacecolor=INK2 if p != "int8full" else "white",
                     label=PREC[p][0] + (" (ConvNeXt, post hoc)" if p == "int8full" else "")) for p in precs]
    hs.append(plt.Line2D([], [], color=INK2, lw=1.4, label="Mean of 5 folds"))
    ax.legend(handles=hs, loc="lower right", ncol=2, fontsize=7.5)
    ax.set_title("Accuracy change after conversion (each point = one outer fold)")
    style_axes(ax, grid="y")
    fig.tight_layout()
    return save(fig, OUT / "fig3_conversion")


def main():
    S = pd.read_csv(L4 / "summary_phase4.csv")
    F = pd.read_csv(L4 / "fidelity.csv")
    for p in (fig_pareto(S), fig_breakdown(S), fig_conversion(F)):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
