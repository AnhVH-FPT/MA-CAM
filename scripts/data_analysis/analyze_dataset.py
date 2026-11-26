#!/usr/bin/env python3
"""
analyze_dataset.py - exploratory analysis of the Figshare brain tumour dataset (1512427).

Reads data/raw/figshare_1512427 (READ-ONLY: 4 zips of MATLAB v7.3 .mat + cvind.mat) and writes
  outputs/logs/eda/slice_metadata.csv     one row per slice (shape, intensity stats, mask stats, PID, fold)
  outputs/logs/eda/patient_summary.csv    one row per patient
  outputs/logs/eda/near_duplicates.csv    cross-patient near-duplicate pairs (possible leakage)
  outputs/logs/eda/summary.json           headline numbers used in reports/03_*
  outputs/figures/report_03/*.png         figures for reports/03_dataset_analysis_and_preprocessing.docx
                                          (English, PNG 300 DPI + vector PDF, scripts/reporting/fig_style.py)

Usage: python scripts/data_analysis/analyze_dataset.py
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "figshare_1512427"
LOG = ROOT / "outputs" / "logs" / "eda"
FIG = ROOT / "outputs" / "figures" / "report_03"

CLASSES = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}
sys.path.insert(0, str(ROOT / "scripts" / "reporting"))
from fig_style import C as _C, GRID, INK, INK2, OI, save  # noqa: E402  (publication style, English only)

CCOL = {k: _C[k] for k in ("Meningioma", "Glioma", "Pituitary")}
SURFACE = "white"


def style(ax, title=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)


# ----------------------------------------------------------------------------- load
def load_all():
    with h5py.File(RAW / "cvind.mat", "r") as f:
        cv = np.array(f["cvind"]).ravel().astype(int)
    rows, thumbs, samples = [], {}, {}
    for z in sorted(RAW.glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if not name.endswith(".mat"):
                    continue
                idx = int(Path(name).stem)
                with h5py.File(io.BytesIO(zf.read(name)), "r") as f:
                    cj = f["cjdata"]
                    img = np.array(cj["image"]).T          # MATLAB column-major -> row-major
                    mask = np.array(cj["tumorMask"]).T.astype(bool)
                    label = int(np.array(cj["label"]).ravel()[0])
                    pid = "".join(chr(int(c)) for c in np.array(cj["PID"]).ravel())
                    border = np.array(cj["tumorBorder"]).ravel()
                h, w = img.shape
                imgf = img.astype(np.float64)
                p = np.percentile(imgf, [0.5, 50, 99.5])
                ys, xs = np.nonzero(mask)
                area = mask.mean()
                fg = imgf > (imgf.max() * 0.05)            # crude head/foreground mask
                rows.append({
                    "slice_id": idx, "pid": pid, "label": label, "cls": CLASSES[label], "fold": int(cv[idx - 1]),
                    "h": h, "w": w, "dtype": str(img.dtype), "min": imgf.min(), "max": imgf.max(),
                    "p005": p[0], "p50": p[1], "p995": p[2], "mean": imgf.mean(),
                    "mask_shape_ok": mask.shape == img.shape, "mask_area_frac": area,
                    "mask_px": int(mask.sum()), "border_pts": len(border) // 2,
                    "cy": ys.mean() / h if len(ys) else np.nan, "cx": xs.mean() / w if len(xs) else np.nan,
                    "bb_h": (ys.max() - ys.min() + 1) / h if len(ys) else np.nan,
                    "bb_w": (xs.max() - xs.min() + 1) / w if len(xs) else np.nan,
                    "tumor_mean": imgf[mask].mean() if mask.any() else np.nan,
                    "bg_mean": imgf[~mask & fg].mean() if (~mask & fg).any() else np.nan,
                    "fg_frac": fg.mean(),
                })
                # 32x32 thumbnail of the percentile-normalised slice (for near-duplicate search)
                lo, hi = p[0], p[2]
                norm = np.clip((imgf - lo) / max(hi - lo, 1e-6), 0, 1)
                thumbs[idx] = np.asarray(Image.fromarray((norm * 255).astype(np.uint8)).resize((32, 32),
                                                                                              Image.BILINEAR),
                                         dtype=np.float32).ravel()
                if label not in samples or len(samples[label]) < 4:
                    samples.setdefault(label, []).append((idx, norm, mask, pid))
    df = pd.DataFrame(rows).sort_values("slice_id").reset_index(drop=True)
    return df, thumbs, samples


# ----------------------------------------------------------------------------- analyses
def near_duplicates(df, thumbs, thr=0.985):
    ids = df["slice_id"].to_numpy()
    X = np.stack([thumbs[i] for i in ids])
    X = X - X.mean(1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    S = X @ X.T
    pid = df["pid"].to_numpy()
    iu = np.triu_indices(len(ids), 1)
    sims = S[iu]
    same = pid[iu[0]] == pid[iu[1]]
    keep = (sims >= thr) & ~same
    pairs = pd.DataFrame({"slice_a": ids[iu[0][keep]], "slice_b": ids[iu[1][keep]], "cosine": sims[keep]})
    pairs["pid_a"] = pid[iu[0][keep]]
    pairs["pid_b"] = pid[iu[1][keep]]
    pairs["label_a"] = df["label"].to_numpy()[iu[0][keep]]
    pairs["label_b"] = df["label"].to_numpy()[iu[1][keep]]
    fold = df["fold"].to_numpy()
    pairs["cross_fold"] = fold[iu[0][keep]] != fold[iu[1][keep]]
    # similarity of slices within vs across patients (sampled) for the figure
    rng = np.random.default_rng(0)
    pick = rng.choice(len(sims), size=min(200_000, len(sims)), replace=False)
    return pairs.sort_values("cosine", ascending=False), sims[pick], same[pick]


def patient_table(df):
    g = df.groupby("pid")
    pt = pd.DataFrame({
        "n_slices": g.size(), "n_labels": g["label"].nunique(), "label": g["label"].first(),
        "cls": g["cls"].first(), "fold": g["fold"].first(), "n_folds": g["fold"].nunique(),
        "shape_512": g["h"].apply(lambda s: (s == 512).mean()),
    }).reset_index()
    return pt


# ----------------------------------------------------------------------------- figures
def fig_samples(samples):
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.6))
    for r, lab in enumerate((1, 2, 3)):
        for c in range(4):
            ax = axes[r, c]
            idx, norm, mask, pid = samples[lab][c]
            ax.imshow(norm, cmap="gray")
            ax.contour(mask, levels=[0.5], colors=[CCOL[CLASSES[lab]]], linewidths=1.6)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"#{idx} · PID {pid} · {norm.shape[0]}×{norm.shape[1]}", fontsize=8.5, color=INK2)
            if c == 0:
                ax.set_ylabel(CLASSES[lab], fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, FIG / "fig1_samples")


def fig_distribution(df, pt):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    # (a) slices per class & patients per class
    cls = list(CCOL)
    n_sl = [int((df.cls == c).sum()) for c in cls]
    n_pt = [int((pt.cls == c).sum()) for c in cls]
    x = np.arange(3)
    ax = axes[0]
    ax.bar(x, n_sl, 0.55, color=[CCOL[c] for c in cls])
    ax.set_xticks(x, cls)
    for i, (v, p) in enumerate(zip(n_sl, n_pt)):
        ax.text(i, v + 25, f"{v} slices\n{p} patients", ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, max(n_sl) * 1.22)
    style(ax, "(a) Slices (and patients) per class")
    ax.set_ylabel("Slices")
    # (b) slices per patient histogram
    ax = axes[1]
    bins = np.arange(0, pt.n_slices.max() + 3, 2)
    bottom = np.zeros(len(bins) - 1)
    for c in cls:
        h, _ = np.histogram(pt.loc[pt.cls == c, "n_slices"], bins=bins)
        ax.bar(bins[:-1], h, width=1.8, bottom=bottom, align="edge", color=CCOL[c], label=c,
               edgecolor=SURFACE, lw=0.6)
        bottom += h
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlabel("Slices per patient")
    ax.set_ylabel("Patients")
    style(ax, "(b) Slices per patient")
    # (c) per-fold class composition (slices)
    ax = axes[2]
    folds = sorted(df.fold.unique())
    bottom = np.zeros(len(folds))
    for c in cls:
        v = np.array([((df.fold == f) & (df.cls == c)).mean() / (df.fold == f).mean() for f in folds])
        ax.bar(folds, v, bottom=bottom, color=CCOL[c], label=c, edgecolor=SURFACE, lw=1)
        for f, vv, bb in zip(folds, v, bottom):
            ax.text(f, bb + vv / 2, f"{vv:.0%}", ha="center", va="center", fontsize=8.5, color=INK)
        bottom += v
    ax.set_xticks(folds, [f"Fold {f}" for f in folds])
    ax.set_ylabel("Share of slices in the fold")
    style(ax, "(c) Class mix per cvind.mat fold")
    fig.tight_layout()
    save(fig, FIG / "fig2_distribution")


def fig_intensity(df):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    ax = axes[0]
    for c in CCOL:
        ax.hist(df.loc[df.cls == c, "p995"], bins=40, alpha=0.55, color=CCOL[c], label=c)
    ax.set_xlabel("99.5th intensity percentile of the slice (raw units)")
    ax.set_ylabel("Slices")
    ax.legend(frameon=False, fontsize=9)
    style(ax, "(a) Raw intensity scale varies across slices")
    ax = axes[1]
    ratio = df["max"] / df["p995"]
    ax.hist(np.clip(ratio, 1, 6), bins=40, color=OI["purple"])
    ax.set_xlabel("max / P99.5 (clipped at 6)")
    ax.set_ylabel("Slices")
    style(ax, "(b) Bright outliers above P99.5")
    ax = axes[2]
    for c in CCOL:
        d = df[df.cls == c]
        ax.hist((d.tumor_mean / d.bg_mean).clip(0, 4), bins=40, alpha=0.55, color=CCOL[c], label=c)
    ax.axvline(1, color=INK2, lw=1, ls="--")
    ax.set_xlabel("Mean intensity: tumor / non-tumor head tissue")
    ax.set_ylabel("Slices")
    ax.legend(frameon=False, fontsize=9)
    style(ax, "(c) Tumor contrast by class")
    fig.tight_layout()
    save(fig, FIG / "fig3_intensity")


def fig_mask(df):
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.0), gridspec_kw={"width_ratios": [1.3, 1, 1, 1]})
    ax = axes[0]
    data = [df.loc[df.cls == c, "mask_area_frac"] * 100 for c in CCOL]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=True,
                    flierprops=dict(markersize=2, alpha=0.4))
    for patch, c in zip(bp["boxes"], CCOL):
        patch.set_facecolor(CCOL[c]); patch.set_alpha(0.75); patch.set_edgecolor(CCOL[c])
    for med in bp["medians"]:
        med.set_color(INK)
    ax.set_xticks([1, 2, 3], list(CCOL))
    ax.set_ylabel("Tumor mask area (% of image)")
    style(ax, "(a) Tumor size")
    for k, c in enumerate(CCOL):
        ax2 = axes[k + 1]
        d = df[df.cls == c]
        H, xe, ye = np.histogram2d(d.cy, d.cx, bins=24, range=[[0, 1], [0, 1]])
        ax2.imshow(H, origin="upper", extent=[0, 1, 1, 0], cmap="Blues" if c == "Meningioma" else
                   ("Oranges" if c == "Glioma" else "Greens"))
        ax2.set_title(f"({'bcd'[k]}) Tumor centroid – {c}", loc="left", fontsize=10.5, fontweight="bold")
        ax2.set_xticks([0, 0.5, 1]); ax2.set_yticks([0, 0.5, 1])
        ax2.set_xlabel("x / width"); ax2.set_ylabel("y / height")
    fig.tight_layout()
    save(fig, FIG / "fig4_mask_size_location")


def fig_similarity(sims, same):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    bins = np.linspace(-0.2, 1, 61)
    ax.hist(sims[~same], bins=bins, density=True, alpha=0.6, color="#9e9e9e", label="Different patients")
    ax.hist(sims[same], bins=bins, density=True, alpha=0.75, color=OI["blue"], label="Same patient")
    ax.set_xlabel("Cosine similarity between two slices (32×32 thumbnails)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    style(ax, "Slices of one patient are more alike: leakage under slice-wise splits")
    fig.tight_layout()
    save(fig, FIG / "fig5_similarity")


def pid_stems(pt):
    """Group PIDs that share the same stem once a trailing letter suffix is removed
    (e.g. MR024780B / MR024780E). Hypothesis: possibly the same patient in different series."""
    pt = pt.copy()
    pt["stem"] = pt.pid.str.replace(r"[A-Za-z]+$", "", regex=True)
    g = pt.groupby("stem").agg(n_pids=("pid", "size"), pids=("pid", lambda s: ";".join(sorted(s))),
                               folds=("fold", lambda s: ";".join(map(str, sorted(set(s))))),
                               n_folds=("fold", "nunique"), labels=("cls", lambda s: ";".join(sorted(set(s)))),
                               n_slices=("n_slices", "sum")).reset_index()
    return pt, g[g.n_pids > 1].sort_values("n_slices", ascending=False)


def fig_dup_pairs(pairs):
    """Show cross-patient near-duplicate pairs side by side (re-reads the slices)."""
    need = set(pairs.slice_a) | set(pairs.slice_b)
    imgs = {}
    for z in sorted(RAW.glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if name.endswith(".mat") and int(Path(name).stem) in need:
                    with h5py.File(io.BytesIO(zf.read(name)), "r") as f:
                        im = np.array(f["cjdata"]["image"]).T.astype(np.float64)
                        mk = np.array(f["cjdata"]["tumorMask"]).T.astype(bool)
                    lo, hi = np.percentile(im, [0.5, 99.5])
                    imgs[int(Path(name).stem)] = (np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1), mk)
    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(6.4, 3.2 * n))
    axes = np.atleast_2d(axes)
    for r, row in enumerate(pairs.itertuples()):
        for c, (sid, pid) in enumerate(((row.slice_a, row.pid_a), (row.slice_b, row.pid_b))):
            im, mk = imgs[sid]
            ax = axes[r, c]
            ax.imshow(im, cmap="gray")
            ax.contour(mk, levels=[0.5], colors=[CCOL["Glioma"]], linewidths=1.2)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"#{sid} · PID {pid}", fontsize=9, color=INK2)
        axes[r, 0].set_ylabel(f"cos = {row.cosine:.3f}", fontsize=9.5, color=INK)
    fig.tight_layout()
    save(fig, FIG / "fig6_near_duplicate_pairs")


def shortcut_baselines(df):
    """How much of the label is predictable from trivial, non-pathological cues?
    Gradient boosting on a few scalar features, evaluated on the official cvind.mat folds."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, f1_score
    sets = {
        "raw_intensity_scale (p0.5, p50, p99.5, max, mean)": ["p005", "p50", "p995", "max", "mean"],
        "image_size (h)": ["h"],
        "head_foreground_fraction": ["fg_frac"],
        "tumour_location_only (cx, cy)": ["cx", "cy"],
        "tumour_size_location (cx, cy, area, bbox)": ["cx", "cy", "mask_area_frac", "bb_h", "bb_w"],
    }
    out = {}
    y = df["label"].to_numpy()
    for name, cols in sets.items():
        pred = np.zeros_like(y)
        for f in sorted(df.fold.unique()):
            tr, te = df.fold != f, df.fold == f
            m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
            m.fit(df.loc[tr, cols], y[tr])
            pred[te.to_numpy()] = m.predict(df.loc[te, cols])
        out[name] = {"acc": round(float(accuracy_score(y, pred)), 4),
                     "macro_f1": round(float(f1_score(y, pred, average="macro")), 4)}
    out["majority_class"] = {"acc": round(float((y == 2).mean()), 4)}
    return out


def fig_preprocessing(sample_id=None):
    """Illustrate the proposed preprocessing chain on one real slice."""
    target = sample_id
    for z in sorted(RAW.glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.endswith(".mat")]
            name = next((n for n in names if target is None or int(Path(n).stem) == target), None)
            if name:
                with h5py.File(io.BytesIO(zf.read(name)), "r") as f:
                    img = np.array(f["cjdata"]["image"]).T.astype(np.float32)
                    mask = np.array(f["cjdata"]["tumorMask"]).T.astype(bool)
                    sid = int(Path(name).stem)
                break
    lo, hi = np.percentile(img, [0.5, 99.5])
    norm = np.clip((img - lo) / (hi - lo), 0, 1)
    fg = norm > 0.08
    ys, xs = np.nonzero(fg)
    pad = 8
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
    crop, mcrop = norm[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    s = max(crop.shape)
    sq = np.zeros((s, s), np.float32); msq = np.zeros((s, s), bool)
    oy, ox = (s - crop.shape[0]) // 2, (s - crop.shape[1]) // 2
    sq[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    msq[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = mcrop
    res = np.asarray(Image.fromarray((sq * 255).astype(np.uint8)).resize((256, 256), Image.BILINEAR)) / 255.0
    mres = np.asarray(Image.fromarray(msq.astype(np.uint8) * 255).resize((256, 256), Image.NEAREST)) > 127
    aug_img = Image.fromarray((res * 255).astype(np.uint8)).rotate(8, resample=Image.BILINEAR,
                                                                  translate=(12, -8))
    aug = (np.asarray(aug_img) / 255.0) ** 1.15
    maug = np.asarray(Image.fromarray(mres.astype(np.uint8) * 255).rotate(8, resample=Image.NEAREST,
                                                                         translate=(12, -8))) > 127
    panels = [
        (img, None, f"1. Raw int16 ({img.shape[0]}×{img.shape[1]})\nrange [{img.min():.0f}, {img.max():.0f}]"),
        (norm, None, "2. Clip to P0.5–P99.5,\nrescale to [0, 1] per slice"),
        (sq, msq, "3. Crop to the head box\n+ square padding (FOV)"),
        (res, mres, "4. Resize to 256×256\n(image bilinear, mask nearest)"),
        (aug, maug, "5. Training augmentation:\nrotation, shift, gamma"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8))
    for ax, (im, mk, t) in zip(axes, panels):
        ax.imshow(im, cmap="gray")
        if mk is not None:
            ax.contour(mk, levels=[0.5], colors=[OI["vermillion"]], linewidths=1.2)
        ax.set_title(t, fontsize=9.5, color=INK)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    save(fig, FIG / "fig7_preprocessing_chain")


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df, thumbs, samples = load_all()
    pt = patient_table(df)
    pairs, sims, same = near_duplicates(df, thumbs)
    df.to_csv(LOG / "slice_metadata.csv", index=False)
    pt.to_csv(LOG / "patient_summary.csv", index=False)
    pairs.to_csv(LOG / "near_duplicates.csv", index=False)

    fig_samples(samples)
    fig_distribution(df, pt)
    fig_intensity(df)
    fig_mask(df)
    fig_similarity(sims, same)
    if len(pairs):
        fig_dup_pairs(pairs)
    fig_preprocessing(sample_id=int(df.loc[(df.cls == "Pituitary") & (df.h == 512)].iloc[0].slice_id))
    pt_stem, stems = pid_stems(pt)
    stems.to_csv(LOG / "pid_stem_groups.csv", index=False)

    s = {
        "n_slices": len(df), "n_patients": int(df.pid.nunique()),
        "slices_per_class": df.cls.value_counts().to_dict(),
        "patients_per_class": pt.cls.value_counts().to_dict(),
        "patients_with_multiple_labels": int((pt.n_labels > 1).sum()),
        "patients_in_multiple_folds": int((pt.n_folds > 1).sum()),
        "slices_per_patient": pt.n_slices.describe().round(2).to_dict(),
        "slices_per_patient_by_class": pt.groupby("cls").n_slices.mean().round(2).to_dict(),
        "image_shapes": df.groupby(["h", "w"]).size().rename("n").reset_index().to_dict("records"),
        "shape_by_class": df.groupby(["cls", "h"]).size().unstack(fill_value=0).to_dict(),
        "patients_mixed_shapes": int(((pt.shape_512 > 0) & (pt.shape_512 < 1)).sum()),
        "dtypes": df.dtype.value_counts().to_dict(),
        "raw_max_range": [float(df["max"].min()), float(df["max"].max())],
        "p995_range": [float(df.p995.min()), float(df.p995.max())],
        "p995_median": float(df.p995.median()),
        "slices_max_gt_2x_p995": int((df["max"] > 2 * df.p995).sum()),
        "mask_shape_mismatch": int((~df.mask_shape_ok).sum()),
        "empty_masks": int((df.mask_px == 0).sum()),
        "mask_area_pct_median_by_class": (df.groupby("cls").mask_area_frac.median() * 100).round(2).to_dict(),
        "mask_area_pct_q10_q90": [round(float(df.mask_area_frac.quantile(q) * 100), 2) for q in (0.1, 0.9)],
        "tumor_centroid_median_by_class": df.groupby("cls")[["cx", "cy"]].median().round(3).to_dict("index"),
        "tumor_contrast_median_by_class": (df.tumor_mean / df.bg_mean).groupby(df.cls).median().round(2).to_dict(),
        "fold_slices": df.fold.value_counts().sort_index().to_dict(),
        "fold_patients": pt.fold.value_counts().sort_index().to_dict(),
        "near_dup_threshold": 0.985,
        "near_dup_pairs_cross_patient": len(pairs),
        "near_dup_pairs_cross_patient_diff_label": int((pairs.label_a != pairs.label_b).sum()),
        "near_dup_pairs_cross_fold": int(pairs.cross_fold.sum()),
        "near_dup_patients_involved": int(len(set(pairs.pid_a) | set(pairs.pid_b))),
        "pid_with_letter_suffix": int(pt.pid.str.contains(r"[A-Za-z]$").sum()),
        "pid_stem_groups_multi": len(stems),
        "pid_stem_groups_cross_fold": int((stems.n_folds > 1).sum()),
        "pid_stem_groups_pids": int(stems.n_pids.sum()),
        "pid_stem_groups_slices": int(stems.n_slices.sum()),
        "pid_stem_groups_labels": sorted(set(";".join(stems.labels).split(";"))) if len(stems) else [],
        "n_stems": int(pt_stem.stem.nunique()),
        "patients_256px": df.loc[df.h == 256, "pid"].unique().tolist(),
        "patients_1_slice": int((pt.n_slices == 1).sum()),
        "shortcut_baselines_cvind_folds": shortcut_baselines(df),
        "p995_median_by_class": df.groupby("cls").p995.median().to_dict(),
        "similarity_median_same_patient": float(np.median(sims[same])),
        "similarity_median_diff_patient": float(np.median(sims[~same])),
    }
    (LOG / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(s, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
