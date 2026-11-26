#!/usr/bin/env python3
"""
make_revision_figures.py - method illustration added in the VJCS revision (26/11/2026; English, fig_style.py).

  fig_refs_deletions  one Figshare test slice (fold 1, the pituitary slice with the median tumour area, as in Fig. 3)
                      row 1: what a CAM is compared with - image + tumour mask, class-location prior (mean training
                             mask of the class, outer folds 2-5, pooled to 8 x 8), oracle 8 x 8 map of the true mask,
                             true-class CAM of the Baseline and of MA-CAM (MobileNetV3-Large, fold 1, seed 0), with the
                             Pointing Game hit / miss of each map
                      row 2: the regions deleted in the faithfulness test, after harmonic inpainting - tumour core,
                             rim (8-30 px), tumour + rim, and the matched background control of the rim
Output: outputs/figures/report_revision/fig_refs_deletions.{png,pdf}; copy the PDF to
        latex/Fig02_refs_deletions.pdf (flat manuscript folder). Needs a GPU (CAM of two checkpoints) and the region cache of
        scripts/experiments/run_phase3_inference.py.
Usage:  python scripts/reporting/make_revision_figures.py
"""
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import OI, save  # noqa: E402
from make_phase2a_figures import _cam_models, _clean, _overlay  # noqa: E402

OUT = ROOT / "outputs" / "figures" / "report_revision"


def _up8(m):
    """[H,W] float -> area-pooled to 8 x 8 and bilinearly upsampled like a CAM."""
    g = F.adaptive_avg_pool2d(torch.as_tensor(m, dtype=torch.float32)[None, None], (8, 8))
    return F.interpolate(g, size=m.shape, mode="bilinear", align_corners=False)[0, 0].numpy()


def fig_refs_deletions():
    import scripts.experiments.run_phase3_inference as p3
    from src.datasets.h2_data import H2Data
    from src.xai.metrics.faithfulness import harmonic_inpaint
    from src.xai.metrics.localization import slice_metrics

    data = H2Data("main")
    test = np.asarray(data.indices(1, "test"))
    tum = data.tumor[torch.as_tensor(test, device=data.device)].float().flatten(1).mean(1).cpu().numpy()
    ii = np.flatnonzero(data.labels_np[test] == 2)                       # pituitary
    pick = int(test[ii[np.argsort(tum[ii])[len(ii) // 2]]])

    cols = [("Baseline", "baselines_4090", "ce"), ("MA-CAM", "h2", "h2")]
    x, t, maps, pg = _cam_models(data, [pick], cols)
    img, tumor = x[0], t[0] > 0.5

    # class-location prior: mean pituitary mask of the training folds of outer fold 1 (folds 2-5)
    train = np.flatnonzero((data.meta["fold"].values != 1) & (data.labels_np == 2))
    prior = data.tumor[torch.as_tensor(train, device=data.device)].float().mean(0).cpu().numpy()
    refs = {"Class-location prior": _up8(prior), r"Oracle $8\times8$ map": _up8(tumor.astype(np.float32))}
    tt = torch.as_tensor(tumor)[None, None]
    ref_pg = {k: float(slice_metrics(torch.as_tensor(v)[None], tt)["pg"][0]) for k, v in refs.items()}

    # deletion regions (same regions and seeds as the paper)
    p3.build_regions()
    reg = p3.Regions(data)
    xb, _, tb, _ = data.batch([pick])
    regions = {"Tumor core deleted": tb.bool(),
               "Rim (8-30 px) deleted": reg.get([pick], "rim", xb.device),
               "Tumor + rim deleted": reg.get([pick], "tr", xb.device),
               "Matched control (rim)": reg.get([pick], "rim_ctrl", xb.device)}
    filled = {k: (harmonic_inpaint(xb, r)[0, 0].cpu().numpy(), r[0, 0].cpu().numpy()) for k, r in regions.items()}

    fig, axes = plt.subplots(2, 5, figsize=(8.6, 3.75))
    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].contour(tumor, levels=[0.5], colors=OI["yellow"], linewidths=1.0)
    axes[0, 0].set_title("Image + tumor mask", fontsize=8)
    for j, (name, m) in enumerate(refs.items(), start=1):
        _overlay(axes[0, j], img, m, tumor, hit=bool(ref_pg[name]))
        axes[0, j].set_title(name, fontsize=8)
    for j, (title, *_) in enumerate(cols, start=3):
        im = _overlay(axes[0, j], img, maps[title][0], tumor, hit=bool(pg[title][0]))
        axes[0, j].set_title(f"{title} CAM", fontsize=8)
    axes[1, 0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title("Original", fontsize=8)
    for j, (name, (f, r)) in enumerate(filled.items(), start=1):
        axes[1, j].imshow(f, cmap="gray", vmin=0, vmax=1)
        axes[1, j].contour(r, levels=[0.5], colors=OI["sky"], linewidths=0.8)
        axes[1, j].contour(tumor, levels=[0.5], colors=OI["yellow"], linewidths=0.6, linestyles="dotted")
        axes[1, j].set_title(name, fontsize=8)
    axes[0, 0].set_ylabel("(a) References", fontsize=8, fontweight="bold")
    axes[1, 0].set_ylabel("(b) Deletions", fontsize=8, fontweight="bold")
    _clean(axes)
    fig.tight_layout(rect=(0, 0, 0.95, 1), w_pad=0.2, h_pad=0.4)
    cax = fig.add_axes((0.955, 0.56, 0.01, 0.36))
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6)
    save(fig, OUT / "fig_refs_deletions")
    if (ROOT / "latex").is_dir():                                   # manuscript folder (not in the code release)
        shutil.copy(OUT / "fig_refs_deletions.pdf", ROOT / "latex" / "Fig02_refs_deletions.pdf")
    print("slice_id", int(data.slice_id[pick]), "PG", {k: float(v[0]) for k, v in pg.items()}, ref_pg, flush=True)


if __name__ == "__main__":
    fig_refs_deletions()
