#!/usr/bin/env python3
"""
make_phase2bc_figures.py - figures of Phase 2B / 2C (English, fig_style.py: PNG 300 DPI + vector PDF) for reports/05_phase2_h2_xai_uncertainty_report.docx

Input : outputs/logs/xai/**/summary.json, outputs/logs/uncertainty/**/{summary.json,unc.npz},
        outputs/logs/<group>/<bb>/main_f<k>_s<s>/preds.npz, checkpoints of fold 1 / seed 0 (figure 8, GPU)
Output: outputs/figures/report_phase2/
  fig5_xai_methods.png       IoU@k of CAM, Grad-CAM, Grad-CAM++, IG per model (fold means, mean +- SD)
  fig6_faithfulness.png      Delta p after removing the tumour vs a same-shape background region; deletion /
                             insertion AUC
  fig7_sanity.png            Spearman correlation with the trained-model map under cascading randomisation
  fig8_xai_examples.png      Grad-CAM, Grad-CAM++, IG of baseline / RRR / H2 (MobileNetV3-Large, fold 1, seed 0)
                             on one test slice per class + the hardest meningioma slice (needs a CUDA GPU)
  fig9_reliability.png       reliability diagrams before / after temperature scaling (all test slices, seeds 0-2)
  fig10_risk_coverage.png    risk-coverage curves, slice and patient level (mean over the 15 runs)
Usage:  python scripts/reporting/make_phase2bc_figures.py [--no-gpu]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.uncertainty.calibration import reliability  # noqa: E402
from src.uncertainty.selective import rc_curve  # noqa: E402
from src.utils.metrics import softmax  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
OUT = ROOT / "outputs" / "figures" / "report_phase2"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import (C, DPI, GRID, INK, INK2, MUTED, OI, TERMS, model_label, save,  # noqa: E402,F401
                       style_axes)

SURFACE = "white"
C_BASE, C_H2, C_RRR, C_ENS, C_EA = C["baseline"], C["h2"], C["rrr"], C["ensemble"], C["ea"]
MODELS = [(model_label("baselines_4090", "mobilenetv3_large"), "baselines_4090", "mobilenetv3_large", C_BASE),
          (model_label("h2", "mobilenetv3_large"), "h2", "mobilenetv3_large", C_H2),
          (model_label("rrr", "mobilenetv3_large"), "rrr", "mobilenetv3_large", C_RRR),
          (model_label("baselines_4090", "efficientnet_b0"), "baselines_4090", "efficientnet_b0", C_BASE),
          (model_label("h2", "efficientnet_b0"), "h2", "efficientnet_b0", C_H2)]
MNAME = {"cam": TERMS["cam"], "gradcam": TERMS["gradcam"], "gradcampp": TERMS["gradcampp"], "ig": TERMS["ig"]}


def style(ax, grid="both"):
    style_axes(ax, grid)


def xai_runs():
    rows = []
    for name, g, bb, c in MODELS:
        for p in sorted((LOGS / "xai" / g / bb).glob("main_f*_s*/summary.json")):
            rows.append({"model": name, "color": c, **json.loads(p.read_text(encoding="utf-8"))})
    df = pd.DataFrame(rows)
    df["dp_tumor"], df["dp_bg"] = df.p_orig - df.p_tumor_removed, df.p_orig - df.p_bg_removed
    return df


def dotrow(ax, df, col, scale=100):
    y = np.arange(len(MODELS))[::-1]
    for yi, (name, *_, c) in zip(y, MODELS):
        fm = df[df.model == name].groupby("fold")[col].mean() * scale
        if fm.empty:
            continue
        ax.scatter(fm.values, np.full(len(fm), yi) + np.linspace(-0.12, 0.12, len(fm)), s=12, color=c, alpha=0.45,
                   lw=0, zorder=2)
        ax.errorbar(fm.mean(), yi, xerr=fm.std(ddof=1), fmt="o", ms=6.5, color=c, mec=SURFACE, mew=1.1,
                    elinewidth=1.3, zorder=3)
        ax.text(fm.mean(), yi + 0.3, f"{fm.mean():.1f}", ha="center", fontsize=7.5, color=INK2)
    ax.axhline(1.5, color=MUTED, lw=0.8, ls="--")
    ax.set_ylim(-0.6, len(MODELS) - 0.25)
    style(ax, "x")
    return y


def fig_methods(df):
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.8), sharey=True)
    for ax, m in zip(axes, MNAME):
        y = dotrow(ax, df, f"{m}_iou")
        ax.set_title(f"{MNAME[m]}\nIoU@k (%)", fontsize=9)
    axes[0].set_yticks(y, [n for n, *_ in MODELS])
    fig.tight_layout()
    save(fig, OUT / "fig5_xai_methods")


def fig_faith(df):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    y = dotrow(axes[0], df, "dp_tumor")
    axes[0].set_title(f"{TERMS['tumor']}\nΔp of true class (pp)", fontsize=9)
    dotrow(axes[1], df, "dp_bg")
    axes[1].set_title(f"{TERMS['control']}\nΔp of true class (pp)", fontsize=9)
    for ax in axes[:2]:
        ax.axvline(0, color=INK2, lw=0.8)
    for yi, (name, *_, c) in zip(y, MODELS):
        g = df[df.model == name].groupby("fold")[["cam_del", "cam_ins", "ig_del", "ig_ins"]].mean() * 100
        for col, mk in (("cam_del", "o"), ("cam_ins", "D"), ("ig_del", "s"), ("ig_ins", "^")):
            axes[2].scatter(g[col].mean(), yi + {"cam_del": .15, "cam_ins": .05, "ig_del": -.05, "ig_ins": -.15}[col],
                            marker=mk, s=34, color=c, edgecolor=SURFACE, lw=0.8, zorder=3)
    axes[2].set_title("Deletion AUC (lower is better) /\nInsertion AUC (higher is better) (%)", fontsize=9)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker=m, ls="", color=INK2, label=lab) for m, lab in
                        (("o", "CAM deletion"), ("D", "CAM insertion"), ("s", "IG deletion"), ("^", "IG insertion"))],
               frameon=False, fontsize=8, loc="lower right", ncol=4, bbox_to_anchor=(0.99, -0.06))
    axes[2].axhline(1.5, color=MUTED, lw=0.8, ls="--")
    style(axes[2], "x")
    axes[0].set_yticks(y, [n for n, *_ in MODELS])
    fig.tight_layout()
    save(fig, OUT / "fig6_faithfulness")


def fig_sanity(df):
    lv = ["head", "top25", "top50", "all"]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.4), sharey=True)
    for ax, m in zip(axes, MNAME):
        for name, _, _, c in MODELS:
            d = df[df.model == name]
            if d.empty:
                continue
            v = [d[f"sanity_{m}_{x}_spearman"].mean() for x in lv]
            ax.plot(range(4), v, marker="o", color=c, lw=1.4, ms=5,
                    ls="-" if "MobileNet" in name else ":", label=name)
        ax.set_xticks(range(4), ["Head", "+Top 25%", "+Top 50%", "All layers"])
        ax.set_title(MNAME[m], fontsize=9)
        ax.axhline(0, color=INK2, lw=0.6)
        style(ax)
    axes[0].set_ylabel("Spearman ρ with the trained-model map")
    h, lab = axes[-1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, lab, frameon=False, fontsize=8, loc="lower center", ncol=5)
    save(fig, OUT / "fig7_sanity")


def fig_examples():
    import torch
    from scripts.experiments.run_phase2b_xai import load
    from src.datasets.h2_data import H2Data
    from src.xai.methods.attributions import METHODS
    from src.xai.metrics.faithfulness import p_true
    data, dev = H2Data("main"), torch.device("cuda")
    test = data.indices(1, "test")
    models = {t: load(g, "mobilenetv3_large", 1, 0, dev) for t, g in (("Baseline", "baselines_4090"),
                                                                       ("RRR", "rrr"), ("MA-CAM (proposed)", "h2"))}
    tum = data.tumor[torch.as_tensor(test, device=dev)].float().flatten(1).mean(1).cpu().numpy()
    pick, names = [], []
    for c, n in enumerate(["Meningioma", "Glioma", "Pituitary"]):
        ii = np.flatnonzero(data.labels_np[test] == c)
        pick.append(test[ii[np.argsort(tum[ii])[len(ii) // 2]]])
        names.append(n)
    men = test[data.labels_np[test] == 0]                     # hardest meningioma: lowest baseline p(true)
    x, y, *_ = data.batch(men)
    pb = p_true(models["Baseline"], x, y).cpu().numpy()
    pick.append(men[int(np.argmin(pb))])
    names.append(f"Hard meningioma\n(baseline p = {pb.min():.2f})")
    x, y, t, _ = data.batch(pick)
    meths = ["gradcam", "gradcampp", "ig"]
    maps = {(mt, mm): METHODS[mm](models[mt], x, y).cpu().numpy() for mt in models for mm in meths}
    xi, ti = x[:, 0].cpu().numpy(), t[:, 0].cpu().numpy()
    cols = [("Image + mask", None, None)] + [(f"{mt}\n{ {'gradcam': 'Grad-CAM', 'gradcampp': 'Grad-CAM++', 'ig': 'IG'}[mm] }",
                                            mt, mm) for mm in meths for mt in models]
    fig, axes = plt.subplots(len(pick), len(cols), figsize=(1.55 * len(cols), 1.7 * len(pick)))
    for r in range(len(pick)):
        for j, (ttl, mt, mm) in enumerate(cols):
            ax = axes[r, j]
            ax.imshow(xi[r], cmap="gray")
            if mt is None:
                ax.contour(ti[r], levels=[0.5], colors=OI["yellow"], linewidths=0.8)
            else:
                m = maps[(mt, mm)][r]
                ax.imshow(m / (m.max() + 1e-8), cmap="inferno", alpha=0.55, vmin=0, vmax=1)
                ax.contour(ti[r], levels=[0.5], colors="white", linewidths=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(ttl, fontsize=7.5, loc="center")
        axes[r, 0].set_ylabel(names[r], fontsize=8, fontweight="bold")
    fig.tight_layout(pad=0.4)
    save(fig, OUT / "fig8_xai_examples")


def pooled(group, bb):
    raw, cal, ys = [], [], []
    for p in sorted((LOGS / "uncertainty" / group / bb).glob("main_f*/unc.npz")):
        z = np.load(p, allow_pickle=True)
        cal.append(z["probs_T"])
        ys.append(z["y"].astype(int))
        tag = p.parent.name
        src = LOGS / "baselines_4090" / bb if group == "ensemble" else LOGS / group / bb
        if group == "ensemble":
            k = tag.split("_f")[1]
            raw.append(np.mean([softmax(np.load(src / f"main_f{k}_s{s}" / "preds.npz", allow_pickle=True)["test_logits"])
                                for s in range(5)], 0))
        else:
            raw.append(softmax(np.load(src / tag / "preds.npz", allow_pickle=True)["test_logits"]))
    return np.concatenate(raw), np.concatenate(cal), np.concatenate(ys)


def fig_reliability():
    sets = [(model_label("baselines_4090", "mobilenetv3_large"), "baselines_4090", "mobilenetv3_large", C_BASE),
            (model_label("h2", "mobilenetv3_large"), "h2", "mobilenetv3_large", C_H2),
            (model_label("rrr", "mobilenetv3_large"), "rrr", "mobilenetv3_large", C_RRR),
            ("Deep Ensemble (5 × MobileNetV3-Large)", "ensemble", "mobilenetv3_large", C_ENS)]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.4), sharey=True)
    for ax, (name, g, bb, c) in zip(axes, sets):
        raw, cal, y = pooled(g, bb)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
        for p, ls, lab in ((raw, ":", "before temperature scaling"), (cal, "-", "after temperature scaling")):
            r = reliability(p, y)
            m = r[:, 3] >= 10
            ax.plot(r[m, 1], r[m, 2], marker="o", ms=4, ls=ls, color=c, lw=1.4, label=lab)
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(0.2, 1.0)
        ax.set_title(name, fontsize=8.5)
        ax.set_xlabel("Confidence")
        style(ax)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    axes[0].set_ylabel("Accuracy")
    fig.tight_layout()
    save(fig, OUT / "fig9_reliability")


def fig_rc():
    systems = [("Baseline (MSP)", "baselines_4090", "msp", C_BASE, "-"),
               ("RRR (MSP)", "rrr", "msp", C_RRR, "-"),
               ("MA-CAM (MSP)", "h2", "msp", C_H2, "-"),
               ("MA-CAM, explanation-aware score", "h2", "conf_xai", C_EA, "-"),
               ("Deep Ensemble, 5 members (MSP)", "ensemble", "msp", C_ENS, "--")]
    grid = np.linspace(0.05, 1, 96)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for lab, g, sc, c, ls in systems:
        curves = {"slice": [], "patient": []}
        for p in sorted((LOGS / "uncertainty" / g / "mobilenetv3_large").glob("main_f*/unc.npz")):
            z = np.load(p, allow_pickle=True)
            pr, y = z["probs_T"], z["y"].astype(int)
            cov, risk = rc_curve(z[sc], pr.argmax(1) == y)
            curves["slice"].append(np.interp(grid, cov, risk))
            df = pd.DataFrame(pr, columns=["a", "b", "c"])
            df["y"], df["pid"], df["s"] = y, z["pid"], z[sc]
            gg = df.groupby("pid")
            pp, py = gg[["a", "b", "c"]].mean().values, gg.y.first().values
            conf = pp.max(1) if sc == "msp" else gg.s.mean().values
            cov, risk = rc_curve(conf, pp.argmax(1) == py)
            curves["patient"].append(np.interp(grid, cov, risk))
        for ax, lv in zip(axes, ("slice", "patient")):
            if curves[lv]:
                ax.plot(grid * 100, np.mean(curves[lv], 0) * 100, color=c, ls=ls, lw=1.6, label=lab)
    for ax, ttl in zip(axes, (TERMS["slice"], TERMS["patient"])):
        ax.set_title(f"{ttl} risk–coverage (mean over runs)")
        ax.set_xlabel("Coverage (%)")
        ax.set_xlim(50, 100)
        style(ax)
    axes[0].set_ylabel("Selective risk (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, OUT / "fig10_risk_coverage")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--only", nargs="*", default=["2b", "2c"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if "2b" in a.only:
        df = xai_runs()
        fig_methods(df)
        fig_faith(df)
        fig_sanity(df)
        if not a.no_gpu:
            fig_examples()
    if "2c" in a.only:
        fig_reliability()
        fig_rc()
    print("figures written to", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
