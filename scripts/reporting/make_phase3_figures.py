#!/usr/bin/env python3
"""
make_phase3_figures.py - figures of Phase 3 / 3b for reports/06_phase3_ablation_error_report.docx
(English, publication style of fig_style.py: PNG 300 DPI + vector PDF)
Input : outputs/logs/phase3/*.csv (summarize_phase3.py), outputs/logs/phase3b/runs.csv (summarize_phase3b.py)
Output: outputs/figures/report_phase3/
  fig1_ablation      paired differences (mean over the 15 (fold, seed) pairs, 95 % t-interval) of Macro-F1 and
                     IoU@k for each ablation against its reference configuration
  fig2_rootpid       Macro-F1 and IoU@k of Baseline / H2 under the cvind folds and the PID-root folds
  fig3_rim           Delta p of the true class after tumor-core inpainting, peritumoral rim deletion (8-30 px) and
                     tumor + rim deletion, each next to its matched background control
  fig4_postproc      AURC and failure AUROC of the post-processing configurations A5-A9
  fig5_errors        slice error rate by class x tumor-size tertile, A1 vs A3
  fig6_external      Phase 3b on the STRICT (leak-free) external images: Macro-F1 Figshare test -> external,
                     box Pointing Game (CAM / Grad-CAM / Grad-CAM++), no-tumour detection AUROC (MSP)
  fig7_leakage       strict overlap audit: flip-aware NCC to the nearest Figshare slice (no-tumour null vs the
                     pHash-eligible tumour images) and randomly drawn leaked pairs (external image / Figshare twin)
  fig8_external_xai  CAM and Grad-CAM++ of Baseline and MA-CAM (proposed) on randomly drawn strict box images (GPU output of
                     scripts/experiments/run_phase3b_strict_xai.py)
The result tables keep Vietnamese row keys (report language); they are mapped to English labels here.
Usage:  python scripts/reporting/make_phase3_figures.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import C, INK2, MUTED, OI, TERMS, model_color, save, style_axes  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "outputs" / "logs" / "phase3"
OUT = ROOT / "outputs" / "figures" / "report_phase3"
PAIRS = [("A0", "A1", "A0 original head − A1"), ("A2", "A1", "A2 (r = 0 px) − A1"),
         ("A3", "A2", "A3 (r = 30 px) − A2 (r = 0 px)"), ("A3_nowarmup", "A3", "No λ warm-up − A3"),
         ("A3_cam8", "A3", "8×8 CAM only − A3"), ("A4", "A3", "A4 RRR − A3")]
PP_LABEL = {"A5": "A5: MSP after temperature scaling", "A6": "A6: LR, confidence + 5 explanation features",
            "A7": "A7: LR, 3 confidence features", "A8": "A8: A6 without CAM stability",
            "A9m": "A9: MC dropout, mean MSP", "A9i": "A9: MC dropout, −mutual information"}
SIZE = {"small": "small", "medium": "medium", "large": "large"}


def disp(name: str) -> str:
    """'H2 MobileNetV3-Large' -> 'MA-CAM (proposed) – MobileNetV3-Large' (table keys -> figure labels)."""
    m, bb = name.split(" ", 1)
    return f"{'MA-CAM (proposed)' if m == 'H2' else m} – {bb}"


def pp_label(key: str) -> str:
    a = key.split(" | ")[1]
    return PP_LABEL["A9i" if "mutual" in key else "A9m" if a == "A9" else a]


def ci(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
    return d.mean(), h


def fig_ablation(R):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, (col, title) in zip(axes, (("slice_macro_f1", "Δ Slice-level Macro-F1 (pp)"),
                                       ("xai_iou", "Δ CAM IoU@k (pp)"))):
        for i, (a, b, lab) in enumerate(PAIRS):
            m = R[R.config_id == a].merge(R[R.config_id == b], on=["fold", "seed"], suffixes=("_a", "_b"))
            if m.empty:
                continue
            mu, h = ci(100 * (m[f"{col}_a"] - m[f"{col}_b"]))
            c = C["rrr"] if a == "A4" else C["baseline"] if a == "A0" else C["h2"]
            ax.errorbar(mu, i, xerr=h, fmt="o", color=c, ms=6, capsize=3, lw=1.4)
            ax.annotate(f"{mu:+.2f}", (mu, i), xytext=(0, 7), textcoords="offset points", ha="center",
                        fontsize=7.5, color=INK2, bbox=dict(fc="white", ec="none", pad=0.3))
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(range(len(PAIRS)), [p[2] for p in PAIRS])
        ax.set_ylim(len(PAIRS) - 0.5, -0.8)
        ax.set_title(title)
        style_axes(ax, "x")
    fig.tight_layout()
    save(fig, OUT / "fig1_ablation")


def fig_rootpid(R):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
    groups = [("A1", "Baseline, cvind folds", C["baseline"]), ("A3", "MA-CAM, cvind folds", C["h2"]),
              ("A1_root", "Baseline, PID-root folds", C["baseline"]), ("A3_root", "MA-CAM, PID-root folds", C["h2"])]
    for ax, (col, title) in zip(axes, (("slice_macro_f1", "Slice-level Macro-F1 (%)"), ("xai_iou", "CAM IoU@k (%)"))):
        for i, (cid, lab, c) in enumerate(groups):
            g = R[R.config_id == cid]
            if g.empty:
                continue
            mk = "s" if "root" in cid else "o"
            pf = 100 * g.groupby("fold")[col].mean()
            ax.scatter(pf, np.full(len(pf), i), color=c, alpha=0.45, s=18, edgecolor="none", marker=mk)
            ax.errorbar(pf.mean(), i, xerr=pf.std(ddof=1), fmt=mk, color=c, ms=7, capsize=3, lw=1.4)
            ax.annotate(f"{pf.mean():.1f}", (pf.mean(), i), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=7.5, color=INK2)
        ax.set_yticks(range(len(groups)), [g[1] for g in groups])
        ax.set_ylim(len(groups) - 0.5, -0.8)
        ax.set_title(title)
        style_axes(ax, "x")
    axes[1].tick_params(labelleft=False)
    fig.tight_layout()
    save(fig, OUT / "fig2_rootpid")


def fig_rim(D):
    models = list(D.model.unique())
    kinds = [("dp_tumor", TERMS["tumor"]), ("dp_rim", TERMS["rim"]), ("dp_tr", TERMS["tumor_rim"])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, (q, title) in zip(axes, kinds):
        for i, mname in enumerate(models):
            g = D[D.model == mname]
            pf = 100 * g.groupby("fold")[[q, f"{q}_ctrl"]].mean()
            c = model_color(mname)
            ax.errorbar(pf[q].mean(), i - 0.12, xerr=pf[q].std(ddof=1), fmt="o", color=c, ms=6, capsize=3, lw=1.4)
            ax.errorbar(pf[f"{q}_ctrl"].mean(), i + 0.14, xerr=pf[f"{q}_ctrl"].std(ddof=1), fmt="o", mfc="white",
                        color=MUTED, ms=5, capsize=2, lw=1)
            ax.annotate(f"{pf[q].mean():.1f}", (pf[q].mean(), i - 0.12), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7.5, color=INK2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(range(len(models)), [disp(m) for m in models])
        ax.set_ylim(len(models) - 0.5, -0.8)
        ax.set_title(f"{title}\nΔp of true class (pp)", fontsize=9)
        style_axes(ax, "x")
    axes[0].plot([], [], "o", color=INK2, label="Deleted region")
    axes[0].plot([], [], "o", mfc="white", color=MUTED, label=TERMS["control"])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, OUT / "fig3_rim")


def fig_postproc(P):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    keys = list(dict.fromkeys(P.key))
    for ax, (col, title, scale) in zip(axes, (("aurc", "AURC (%), lower is better", 100),
                                              ("failure_auroc", "Failure-detection AUROC, higher is better", 1))):
        for mname, c, off in (("H2 MobileNetV3-Large", C["h2"], -0.12), ("Baseline MobileNetV3-Large", C["baseline"], 0.12)):
            g = P[P.model == mname]
            for i, k in enumerate(keys):
                pf = scale * g[g.key == k].groupby("fold")[col].mean()
                if pf.empty:
                    continue
                ax.errorbar(pf.mean(), i + off, xerr=pf.std(ddof=1), fmt="o", color=c, ms=5, capsize=2, lw=1.2,
                            label=disp(mname) if i == 0 else None)
        ax.set_yticks(range(len(keys)), [pp_label(f"x | {k}") for k in keys])
        ax.set_ylim(len(keys) - 0.5, -0.6)
        ax.set_title(title)
        style_axes(ax, "x")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, OUT / "fig4_postproc")


def fig_errors(A):
    g = A[A.group_type == "class × size"].copy()
    cls = ["Meningioma", "Glioma", "Pituitary"]
    sizes = ["small", "medium", "large"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
    for ax, c in zip(axes, cls):
        for mname, col, off, lab in (("A1 Baseline MobileNetV3-Large", C["baseline"], -0.18, "Baseline (A1)"),
                                     ("A3 H2 MobileNetV3-Large", C["h2"], 0.18, "MA-CAM (A3)")):
            v = [100 * g[(g.model == mname) & (g.group_value == f"{c} / {s}")].error_rate.mean() for s in sizes]
            ax.bar(np.arange(3) + off, v, width=0.34, color=col, label=lab if c == cls[0] else None)
        n = [int(g[(g.model == "A1 Baseline MobileNetV3-Large") & (g.group_value == f"{c} / {s}")].n.iloc[0])
             for s in sizes]
        ax.set_xticks(range(3), [f"{SIZE[s]} tumor\n(n = {k:,})" for s, k in zip(sizes, n)], fontsize=7.5)
        ax.set_title(c)
        style_axes(ax, "y")
    axes[0].set_ylabel("Slice-level error rate (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, OUT / "fig5_errors")


def fig_external(X):
    """Phase 3b, strict (leak-free) external images: Macro-F1, box Pointing Game and no-tumour AUROC."""
    models = list(dict.fromkeys(X.model))
    maps = [("box_cam_pg_strict", TERMS["cam"], "o", None), ("box_gradcam_pg_strict", TERMS["gradcam"], "s", "white"),
            ("box_gradcampp_pg_strict", TERMS["gradcampp"], "^", "white")]
    maps = [m for m in maps if m[0] in X]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for i, mname in enumerate(models):
        g = X[X.model == mname].groupby("fold").mean(numeric_only=True)
        c = model_color(mname)
        a, b, lk = 100 * g.fig_macro_f1.mean(), 100 * g.nick_strict_macro_f1.mean(), 100 * g.nick_tumour_macro_f1.mean()
        axes[0].plot([a, b], [i, i], color=c, lw=1.4)
        axes[0].plot(a, i, "o", mfc="white", color=c, ms=6)
        axes[0].plot(b, i, "o", color=c, ms=6)
        axes[0].plot(lk, i, "x", color=MUTED, ms=5)
        axes[0].annotate(f"{b:.1f}", (b, i), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5,
                         color=INK2)
        for j, (q, _, mk, fc) in enumerate(maps):
            v = 100 * g[q]
            off = (j - (len(maps) - 1) / 2) * 0.2
            axes[1].errorbar(v.mean(), i + off, xerr=v.std(ddof=1), fmt=mk, color=c if j == 0 else MUTED,
                             mfc=fc if fc else c if j == 0 else MUTED, ms=5, capsize=2, lw=1.1)
            if j == 0:
                axes[1].annotate(f"{v.mean():.1f}", (v.mean(), i + off), xytext=(0, 6), textcoords="offset points",
                                 ha="center", fontsize=7.5, color=INK2)
        v = g.ood_auroc_msp_strict
        axes[2].errorbar(v.mean(), i, xerr=v.std(ddof=1), fmt="o", color=c, ms=6, capsize=3, lw=1.4)
        axes[2].annotate(f"{v.mean():.2f}", (v.mean(), i), xytext=(0, 7), textcoords="offset points", ha="center",
                         fontsize=7.5, color=INK2)
    n_t, n_b = int(X.nick_strict_n.iloc[0]), int(X.box_strict_n.iloc[0])
    titles = (f"Slice Macro-F1 (%): ○ Figshare test → ● external\n(leak-free, n = {n_t}; × = before leak removal)",
              f"Box Pointing Game (%), true class\n(leak-free box images, n = {n_b})",
              f"No-tumor vs tumor AUROC (MSP)\n(leak-free tumor images, n = {n_t})")
    for ax, t in zip(axes, titles):
        ax.set_yticks(range(len(models)), [disp(m) for m in models])
        ax.set_ylim(len(models) - 0.5, -0.8)
        ax.set_title(t, fontsize=9)
        style_axes(ax, "x")
    axes[2].axvline(0.5, color=MUTED, lw=0.8, ls="--")
    for q, lab, mk, fc in maps:
        axes[1].plot([], [], mk, color=INK2 if fc is None else MUTED, mfc=INK2 if fc is None else "white", label=lab)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=len(maps), fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, OUT / "fig6_external")


def fig_leakage():
    """Strict overlap audit: NCC histograms and randomly drawn leaked pairs."""
    A = pd.read_csv(ROOT / "data" / "processed" / "external" / "ext_strict.csv")
    aud = json.loads((ROOT / "outputs" / "logs" / "eda" / "external_strict_audit.json").read_text(encoding="utf-8"))
    ez = np.load(ROOT / "data" / "processed" / "external" / "ext_256.npz")
    fz = np.load(ROOT / "data" / "processed" / "h2_256.npz")
    pos = {int(v): i for i, v in enumerate(fz["slice_id"])}
    thr = aud["threshold"]
    fig = plt.figure(figsize=(12, 4.8))
    gs = fig.add_gridspec(2, 5, width_ratios=[2.2, 1, 1, 1, 1], hspace=0.45, wspace=0.15)
    ax = fig.add_subplot(gs[:, 0])
    bins = np.linspace(0.3, 1.0, 71)
    for sub, lab, col in (("nick_notumour", "No-tumor images (null: cannot be Figshare)", MUTED),
                          ("nick_tumour", "Tumor images passing the pHash audit", C["h2"])):
        v = A.ncc_max[A.subset == sub]
        ax.hist(v, bins=bins, color=col, alpha=0.75, label=f"{lab}, n = {len(v):,}", density=True)
    ax.axvline(thr, color=INK2, lw=1, ls="--")
    ax.annotate(f"threshold {thr:.3f}\n(null p99)", (thr, ax.get_ylim()[1] * 0.6), xytext=(-6, 0),
                textcoords="offset points", ha="right", fontsize=7.5, color=INK2)
    ax.set_xlabel("Max NCC to any Figshare slice (original or flipped)")
    ax.set_ylabel("Density")
    ax.set_title(f"(a) {100 * aud['nick_tumour']['frac_leak']:.0f}% of the pHash-eligible Nickparvar\n"
                 "tumor images are Figshare copies", fontsize=8.5)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    style_axes(ax, "y")
    rng = np.random.default_rng(0)
    lk = A[(A.subset == "nick_tumour") & A.leak & ~A.aug_file]
    pick = lk.iloc[rng.choice(len(lk), 4, replace=False)]
    for j, r in enumerate(pick.itertuples()):
        for row, (img, t) in enumerate(((ez["image"][r.idx], Path(r.rel_path).name),
                                        (fz["image"][pos[int(r.figshare_slice_id)]],
                                         f"Figshare {int(r.figshare_slice_id)}"
                                         f"{' (flipped)' if r.match_flipped else ''}"))):
            a = fig.add_subplot(gs[row, j + 1])
            a.imshow(img, cmap="gray")
            a.set_title(t + (f"\nNCC = {r.ncc_max:.3f}" if row == 0 else ""), fontsize=7)
            a.axis("off")
    fig.text(0.66, 0.015, "(b) Randomly drawn leaked pairs (numpy seed 0): external image (top), Figshare twin "
             "(bottom)", ha="center", fontsize=8)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.12)
    save(fig, OUT / "fig7_leakage")


def fig_external_xai():
    """CAM and Grad-CAM++ on randomly drawn leak-free box images (fold 1, seed 0, MobileNetV3-Large)."""
    z = np.load(ROOT / "outputs" / "logs" / "phase3b" / "strict_xai" / "examples.npz", allow_pickle=True)
    names = ["Meningioma", "Glioma", "Pituitary"]
    cols = [("baseline_gradcampp", f"Baseline\n{TERMS['gradcampp']}"), ("h2_gradcampp", f"MA-CAM (proposed)\n{TERMS['gradcampp']}"),
            ("baseline_cam", f"Baseline\n{TERMS['cam']}"), ("h2_cam", f"MA-CAM (proposed)\n{TERMS['cam']}")]
    n = len(z["label"])
    fig, axes = plt.subplots(n, 5, figsize=(9.5, 1.95 * n))
    for i in range(n):
        img, box = z["image"][i], z["box"][i]
        axes[i, 0].imshow(img, cmap="gray")
        axes[i, 0].contour(box, levels=[0.5], colors=[OI["yellow"]], linewidths=1.2)
        axes[i, 0].set_ylabel(f"{names[z['label'][i]]}\n{Path(str(z['rel_path'][i])).name[:18]}", fontsize=7)
        for j, (key, title) in enumerate(cols, start=1):
            m = z[key][i]
            m = m / m.max() if m.max() > 0 else m
            axes[i, j].imshow(img, cmap="gray")
            axes[i, j].imshow(m, cmap="magma", alpha=0.55, vmin=0, vmax=1)
            axes[i, j].contour(box, levels=[0.5], colors=[OI["yellow"]], linewidths=0.9)
            yy, xx = np.unravel_index(np.argmax(m), m.shape)
            axes[i, j].plot(xx, yy, "+", color="white", ms=7, mew=1.5)
            tag = key.split("_")[0]
            pr, pb = int(z[f"{tag}_pred"][i]), float(z[f"{tag}_prob"][i])
            axes[i, j].set_xlabel(f"pred {names[pr]} ({100 * pb:.0f}%)", fontsize=6.5,
                                  color=INK2 if pr == z["label"][i] else C["h2"])
            if i == 0:
                axes[i, j].set_title(title, fontsize=8)
        if i == 0:
            axes[i, 0].set_title("Input + box", fontsize=8)
    for a in axes.flat:
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    save(fig, OUT / "fig8_external_xai")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p3b = ROOT / "outputs" / "logs" / "phase3b" / "runs.csv"
    if p3b.exists():
        fig_external(pd.read_csv(p3b))
    if (ROOT / "data" / "processed" / "external" / "ext_strict.csv").exists():
        fig_leakage()
    if (ROOT / "outputs" / "logs" / "phase3b" / "strict_xai" / "examples.npz").exists():
        fig_external_xai()
    R = pd.read_csv(LOGS / "ablation_runs.csv")
    fig_ablation(R)
    fig_rootpid(R)
    if (LOGS / "rim_runs.csv").exists():
        fig_rim(pd.read_csv(LOGS / "rim_runs.csv"))
    if (LOGS / "postproc_runs.csv").exists():
        fig_postproc(pd.read_csv(LOGS / "postproc_runs.csv"))
    fig_errors(pd.read_csv(LOGS / "error_analysis.csv"))
    print(f"figures written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
