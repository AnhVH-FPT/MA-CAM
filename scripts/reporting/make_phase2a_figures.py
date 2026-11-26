#!/usr/bin/env python3
"""
make_phase2a_figures.py - figures (English, fig_style.py: PNG 300 DPI + vector PDF) for reports/05_phase2_h2_xai_uncertainty_report.docx

Input : outputs/logs/{baselines_4090,h2,rrr}/<backbone>/main_f<k>_s<seed>/result.json (seeds 0-2),
        outputs/logs/h2_grid/selection.json, best_model.pt of fold 1 / seed 0 (qualitative figure only)
Output: outputs/figures/report_phase2/
  fig1_grid_search.png        H2 lambda x r sweep on validation fold 1 (Macro-F1 vs IoU@k) + RRR sweep
  fig2_xai_paired.png         IoU@k, Pointing Game, EBPG per model: fold means (dots) and mean +- std
  fig3_tradeoff.png           test Macro-F1 vs IoU@k: the 5 Phase 1 baselines, H2 and RRR (one GPU)
  fig4_cam_examples.png       true-class CAM of baseline / H2 / RRR (MobileNetV3-Large, fold 1, seed 0) on
                              one test slice per class (median tumour area of the class), tumour outline in
                              white, cyan cross = hottest pixel (Pointing Game), shared colour bar (needs a GPU)
  fig4b_cam_random.png        same models, 4 test slices per class drawn at random (numpy seed 0), with the
                              Pointing Game hit / miss of each map (revision 26/11/2026; needs a GPU)
Usage:  python scripts/reporting/make_phase2a_figures.py [--no-cam]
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
LOGS = ROOT / "outputs" / "logs"
OUT = ROOT / "outputs" / "figures" / "report_phase2"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import BACKBONE as P1, C, GRID, INK, INK2, MUTED, OI, SEQ, TERMS, model_label, save, style_axes  # noqa: E402

SURFACE = "white"
# models of Phase 2A, fixed colour per method (Baseline blue, H2 vermillion, RRR green; Okabe-Ito)
MODELS = [(model_label("baselines_4090", "mobilenetv3_large"), "baselines_4090", "mobilenetv3_large", C["baseline"]),
          (model_label("h2", "mobilenetv3_large"), "h2", "mobilenetv3_large", C["h2"]),
          (model_label("rrr", "mobilenetv3_large"), "rrr", "mobilenetv3_large", C["rrr"]),
          (model_label("baselines_4090", "efficientnet_b0"), "baselines_4090", "efficientnet_b0", C["baseline"]),
          (model_label("h2", "efficientnet_b0"), "h2", "efficientnet_b0", C["h2"])]


def runs(group, bb):
    rows = []
    for p in sorted((LOGS / group / bb).glob("main_f[1-5]_s[0-2]/result.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"fold": r["config"]["fold"], "seed": r["config"]["seed"], **r["metrics"]["test"]})
    return pd.DataFrame(rows)


def fold_means(df, col):
    return df.groupby("fold")[col].mean() * 100


def style(ax, grid="both"):
    style_axes(ax, grid)


def fig_grid():
    """Lambda x r sweep (validation fold 1): (a) every configuration incl. RRR, (b) zoom on the H2 region.
    Colour = radius r, marker = lambda (shared legends), so no value labels are needed next to the points."""
    from matplotlib.lines import Line2D
    sel = json.loads((LOGS / "h2_grid" / "selection.json").read_text(encoding="utf-8"))
    rp = LOGS / "rrr_grid" / "selection.json"
    rrr = pd.DataFrame(json.loads(rp.read_text(encoding="utf-8"))["rows"]).sort_values("lam") if rp.exists() else None
    rows = pd.DataFrame(sel["rows"])
    ref = sel["lambda0_val_f1"] * 100
    lams = sorted(rows.lam.unique())
    markers = dict(zip(lams, ["o", "s", "^", "D", "v", "P"]))
    radii = sorted(rows.radius.unique())
    rc = dict(zip(radii, SEQ))
    ch = sel["chosen"]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), gridspec_kw={"width_ratios": [1, 1.45]})
    for k, ax in enumerate(axes):
        ax.axhspan(ref - 1.0, 101, color=OI["green"], alpha=0.07, lw=0, zorder=0)
        ax.axhline(ref - 1.0, color=MUTED, lw=0.9, ls="--", zorder=1)
        for _, q in rows.iterrows():
            ax.scatter(q.val_iou * 100, q.val_f1 * 100, marker=markers[q.lam], s=38 if k else 22,
                       color=rc[q.radius], edgecolor="white", lw=0.6, zorder=3)
        if rrr is not None:
            ax.scatter(rrr.val_iou * 100, rrr.val_f1 * 100, marker="x", s=30 if k else 22, color=OI["purple"],
                       lw=1.3, zorder=3)
        ax.scatter([ch["val_iou"] * 100], [ch["val_f1"] * 100], s=230 if k else 120, facecolor="none",
                   edgecolor=INK, lw=1.3, zorder=4)
        ax.set_xlabel("Validation IoU@k, fold 1 (%)")
        style(ax)
    a, b = axes
    a.set_ylabel("Validation Macro-F1, fold 1 (%)")
    a.set_title("(a) All configurations")
    x0, x1 = rows.val_iou.min() * 100 - 2, rows.val_iou.max() * 100 + 1.5
    y0, y1 = min(rows.val_f1.min() * 100, ref - 1.0) - 0.5, rows.val_f1.max() * 100 + 0.6
    if rrr is not None:                       # label each RRR point once, in the panel where it is visible
        for _, q in rrr.iterrows():
            inside = x0 <= q.val_iou * 100 <= x1 and y0 <= q.val_f1 * 100 <= y1
            (b if inside else a).annotate(f"RRR, λ = {q.lam:g}", (q.val_iou * 100, q.val_f1 * 100),
                                          xytext=(7, -3), textcoords="offset points", fontsize=7.5, color=INK2)
    a.set_ylim(None, y1 + 1.5)
    a.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK2, lw=0.8, ls=":", zorder=5))
    b.set_xlim(x0, x1)
    b.set_ylim(y0, y1)
    b.set_title("(b) Zoom on the MA-CAM grid")
    b.text(x1 - 0.2, ref - 1.0 + 0.05, "eligibility: F1(λ = 0) − 1 pt", ha="right", va="bottom", fontsize=7.5,
           color=INK2)
    b.annotate(f"selected: λ = {ch['lam']:g}, r = {ch['radius']} px", (ch["val_iou"] * 100, ch["val_f1"] * 100),
               xytext=(-14, -40), textcoords="offset points", fontsize=8, fontweight="bold", ha="right",
               arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    h_r = [Line2D([], [], marker="o", ls="", color=rc[r], ms=6, label=f"MA-CAM, r = {r} px") for r in radii]
    h_r += [Line2D([], [], marker="x", ls="", color=OI["purple"], ms=6, mew=1.3, label="RRR, r = 30 px")]
    h_l = [Line2D([], [], marker=markers[v], ls="", color=INK2, ms=5.5, label=f"λ = {v:g}") for v in lams]
    leg = b.legend(handles=h_r, loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Color: method / radius",
                   fontsize=7.5, title_fontsize=7.5, alignment="left")
    b.add_artist(leg)
    b.legend(handles=h_l, loc="lower left", bbox_to_anchor=(1.02, 0.0), title="Marker: alignment weight λ",
             fontsize=7.5, title_fontsize=7.5, alignment="left")
    fig.tight_layout()
    save(fig, OUT / "fig1_grid_search")


def fig_xai():
    mets = [("xai_iou", "IoU@k"), ("xai_pg", "Pointing Game"), ("xai_ebpg", "EBPG")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, (m, title) in zip(axes, mets):
        for yi, (name, grp, bb, c) in zip(y, MODELS):
            fm = fold_means(runs(grp, bb), m)
            ax.scatter(fm.values, np.full(len(fm), yi) + np.linspace(-0.12, 0.12, len(fm)), s=14, color=c,
                       alpha=0.45, lw=0, zorder=2)
            ax.errorbar(fm.mean(), yi, xerr=fm.std(ddof=1), fmt="o", ms=7, color=c, mec=SURFACE, mew=1.2,
                        elinewidth=1.4, capsize=0, zorder=3)
            ax.text(fm.mean(), yi + 0.28, f"{fm.mean():.1f}", ha="center", fontsize=7.5, color=INK2)
        ax.set_title(f"{title} (%)")
        style(ax, "x")
        ax.axhline(1.5, color=MUTED, lw=0.8, ls="--")   # MobileNetV3-Large | EfficientNet-B0
        ax.set_ylim(-0.6, len(MODELS) - 0.25)
    axes[0].set_yticks(y, [n for n, *_ in MODELS])
    fig.tight_layout()
    save(fig, OUT / "fig2_xai_paired")


OFF1 = {"convnext_tiny": (0, 9, "center"), "resnet50": (0, 9, "center"), "efficientnet_b0": (8, 4, "left"),
        "mobilenetv3_large": (-8, -4, "right"), "shufflenet_v2_x1_0": (-8, -12, "right")}
OFF2 = {model_label("h2", "efficientnet_b0"): (-12, 10, "right"), model_label("h2", "mobilenetv3_large"): (-12, -18, "right"),
        model_label("rrr", "mobilenetv3_large"): (8, -14, "left")}


def fig_tradeoff():
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for bb, name in P1.items():
        df = runs("baselines_4090", bb)
        if df.empty or "xai_iou" not in df:
            continue
        x, yv = fold_means(df, "xai_iou"), fold_means(df, "slice_macro_f1")
        ax.errorbar(x.mean(), yv.mean(), xerr=x.std(ddof=1), yerr=yv.std(ddof=1), fmt="o", ms=6.5,
                    color=MUTED, mec=SURFACE, mew=1.0, elinewidth=0.9, alpha=0.9, zorder=2)
        dx, dy, ha = OFF1.get(bb, (5, 5, "left"))
        ax.annotate(name, (x.mean(), yv.mean()), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                    color=INK2, ha=ha, bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.4))
    for name, grp, bb, c in MODELS:
        if grp == "baselines_4090":
            continue
        df = runs(grp, bb)
        x, yv = fold_means(df, "xai_iou"), fold_means(df, "slice_macro_f1")
        ax.errorbar(x.mean(), yv.mean(), xerr=x.std(ddof=1), yerr=yv.std(ddof=1), fmt="D", ms=7, color=c,
                    mec=SURFACE, mew=1.0, elinewidth=1.1, zorder=3)
        dx, dy, ha = OFF2[name]
        ax.annotate(name, (x.mean(), yv.mean()), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                    fontweight="bold", ha=ha, bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    ax.set_xlabel("Test IoU@k (%)")
    ax.set_ylabel("Test slice-level Macro-F1 (%)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=MUTED, label="Phase 1 baselines (CE)"),
                       Line2D([], [], marker="D", ls="", color=C["h2"], label="MA-CAM (proposed)"),
                       Line2D([], [], marker="D", ls="", color=C["rrr"], label="RRR")],
              loc="lower right", fontsize=7.5, title="Error bars: ±1 SD over 5 folds", title_fontsize=7.5)
    style(ax)
    fig.tight_layout()
    save(fig, OUT / "fig3_tradeoff")


def _cam_models(data, pick, cols):
    import torch
    from src.models.baselines.backbones import build_model
    from src.models.h2.h2_model import H2Model
    from src.xai.metrics.localization import cam_maps, slice_metrics

    maps, pg = {}, {}
    x, y, t, _ = data.batch(pick)
    for title, grp, meth in cols:
        m = (H2Model("mobilenetv3_large", pretrained=False) if meth == "h2"
             else build_model("mobilenetv3_large", pretrained=False))
        sd = torch.load(ROOT / "outputs" / "checkpoints" / grp / "mobilenetv3_large" / "main_f1_s0" / "best_model.pt",
                        map_location="cpu", weights_only=False)["model_state"]
        m.load_state_dict(sd)
        m = m.to(data.device).eval()
        cam = cam_maps(m, x, y)
        maps[title] = cam.cpu().numpy()
        pg[title] = slice_metrics(cam, t)["pg"]
    return x[:, 0].cpu().numpy(), t[:, 0].cpu().numpy(), maps, pg


def _overlay(ax, img, cam, tumor, hit=None):
    cm = cam / (cam.max() + 1e-8)                       # each map scaled to its own maximum
    ax.imshow(img, cmap="gray")
    im = ax.imshow(cm, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
    ax.contour(tumor, levels=[0.5], colors="white", linewidths=0.9)
    r, c = np.unravel_index(np.argmax(cam), cam.shape)
    ax.plot(c, r, marker="+", color=OI["sky"], ms=9, mew=1.6)
    if hit is not None:
        ax.text(4, 14, "hit" if hit else "miss", color="white", fontsize=7, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc=OI["green"] if hit else OI["vermillion"], ec="none"))
    return im


def _clean(axes):
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)


COLS = [("Baseline", "baselines_4090", "ce"), ("MA-CAM (proposed)", "h2", "h2"), ("RRR", "rrr", "rrr")]
NAMES = ["Meningioma", "Glioma", "Pituitary"]


def fig_cam():
    import torch
    from src.datasets.h2_data import H2Data

    data = H2Data("main")
    test = data.indices(1, "test")
    tum = data.tumor[torch.as_tensor(test, device=data.device)].float().flatten(1).mean(1).cpu().numpy()
    pick = []
    for c in range(3):                       # per class: the test slice with the median tumour area
        ii = np.flatnonzero(data.labels_np[test] == c)
        pick.append(test[ii[np.argsort(tum[ii])[len(ii) // 2]]])
    x, t, maps, _ = _cam_models(data, pick, COLS)
    fig, axes = plt.subplots(3, 4, figsize=(8.4, 6.6))
    for r in range(3):
        axes[r, 0].imshow(x[r], cmap="gray")
        axes[r, 0].contour(t[r], levels=[0.5], colors=OI["yellow"], linewidths=1.0)
        axes[r, 0].set_ylabel(NAMES[r], fontweight="bold")
        for j, (title, *_) in enumerate(COLS, start=1):
            im = _overlay(axes[r, j], x[r], maps[title][r], t[r])
    for j, ttl in enumerate(["Image + tumor mask", "Baseline", "MA-CAM (proposed)", "RRR"]):
        axes[0, j].set_title(ttl, loc="center")
    _clean(axes)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    cax = fig.add_axes((0.94, 0.25, 0.015, 0.5))
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("CAM / its maximum", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    save(fig, OUT / "fig4_cam_examples")


def fig_cam_random(n_per_class=4):
    from src.datasets.h2_data import H2Data

    data = H2Data("main")
    test = np.asarray(data.indices(1, "test"))
    rng = np.random.default_rng(0)
    pick = []
    for c in range(3):
        ii = np.flatnonzero(data.labels_np[test] == c)
        pick += list(test[np.sort(rng.choice(ii, n_per_class, replace=False))])
    cols = [c for c in COLS if c[0] != "RRR"]
    x, t, maps, pg = _cam_models(data, pick, cols)
    n = len(pick)
    per_row = n // 2                    # two blocks of 6 slices, each block: one row per model
    nr = 2 * len(cols)
    fig, axes = plt.subplots(nr, per_row, figsize=(1.32 * per_row, 1.4 * nr + 0.2))
    for j in range(n):
        blk, col = divmod(j, per_row)
        for i, (title, *_) in enumerate(cols):
            ax = axes[blk * len(cols) + i, col]
            im = _overlay(ax, x[j], maps[title][j], t[j], hit=bool(pg[title][j]))
        axes[blk * len(cols), col].set_title(NAMES[j // n_per_class], fontsize=7)
    for blk in range(2):
        for i, (title, *_) in enumerate(cols):
            axes[blk * len(cols) + i, 0].set_ylabel(title.replace(" (proposed)", ""), fontsize=8, fontweight="bold")
    _clean(axes)
    fig.tight_layout(rect=(0, 0, 0.94, 1), w_pad=0.1, h_pad=0.3)
    cax = fig.add_axes((0.945, 0.3, 0.012, 0.4))
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6)
    save(fig, OUT / "fig4b_cam_random")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cam", action="store_true", help="skip the GPU figure 4")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_grid()
    fig_xai()
    fig_tradeoff()
    if not a.no_cam:
        fig_cam()
        fig_cam_random()
    print("figures written to", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
