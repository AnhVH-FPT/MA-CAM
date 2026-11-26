#!/usr/bin/env python3
"""
stats_cluster.py - patient-cluster re-analysis of the paired comparisons in the manuscript (post hoc, 25/11/2026).

Why: the Wilcoxon tests of the reports pair (fold, seed) runs, but the seeds of one fold share the same test slices
and patients, so those pairs are not independent and the p-values are optimistic. Here the unit of resampling is the
PATIENT (every patient is in exactly one outer test fold, so the five test folds together cover all 233 patients):
  * per test slice, the metric difference A - B is averaged over seeds (both arms use the same seeds);
  * effect = slice-weighted mean difference over all test slices (pooled over folds), in percentage points;
  * 95 % CI: patient-cluster bootstrap (10,000 resamples of patients with replacement);
  * p: patient-level sign-flip permutation test (10,000 random flips of the per-patient sums), two-sided;
  * Macro-F1: for every resample, Macro-F1 of each arm is computed per seed on the pooled resampled slices and the
    difference is averaged over seeds; non-inferiority uses the one-sided 95 % bootstrap lower bound vs -2 pp;
  * retention (annotation budget): ratio of the PG gains (budget - Baseline) / (full masks - Baseline), same
    resamples;
  * Holm correction over all p-values of each family (RTX 4090 / RTX 5090) separately.
Data: RTX 4090 per-slice CAM metrics outputs/logs/xai/<group>/<bb>/main_f<k>_s<s>/xai.npz; RTX 5090 per-slice CAM
metrics outputs/logs/slice_cam/ (run_slice_cam.py); logits from preds.npz of each run.
Output: outputs/logs/stats_cluster/cluster_tests.csv
Usage:  python scripts/experiments/stats_cluster.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LOGS = ROOT / "outputs" / "logs"
OUT = LOGS / "stats_cluster"
NB = 10000
FOLDS = (1, 2, 3, 4, 5)
MB, EB, RN = "mobilenetv3_large", "efficientnet_b0", "resnet50"


# ------------------------------------------------------------------ loading
def run(group, bb, seed, tag_fmt="main_f{k}_s{s}", source="4090"):
    """-> DataFrame over all test slices (5 folds) with slice_id, pid, y, pred, pg, iou for one arm and seed."""
    parts = []
    for k in FOLDS:
        tag = tag_fmt.format(k=k, s=seed)
        z = np.load(LOGS / group / bb / tag / "preds.npz", allow_pickle=True)
        if source == "4090":
            x = np.load(LOGS / "xai" / group / bb / tag / "xai.npz", allow_pickle=True)
            pg, iou, sid = x["cam_pg"], x["cam_iou"], x["slice_id"]
        else:
            x = np.load(LOGS / "slice_cam" / group / bb / f"{tag}.npz", allow_pickle=True)
            pg, iou, sid = x["pg"], x["iou"], x["slice_id"]
        assert np.array_equal(sid, z["test_slice_id"]), (group, bb, tag)
        parts.append(pd.DataFrame({"slice_id": sid, "pid": z["test_pid"], "y": z["test_y"].astype(int),
                                   "pred": z["test_logits"].argmax(1), "pg": pg, "iou": iou}))
    return pd.concat(parts).set_index("slice_id").sort_index()


def arm(group, bb, seeds, **kw):
    return [run(group, bb, s, **kw) for s in seeds]


# ------------------------------------------------------------------ resampling machinery
class Cluster:
    def __init__(self, pids):
        self.codes, self.uniq = pd.factorize(pids)
        self.P = len(self.uniq)
        rng = np.random.default_rng(20261125)
        self.W = rng.multinomial(self.P, np.full(self.P, 1 / self.P), size=NB).astype(np.float64)  # [NB, P]
        self.flip = rng.choice([-1.0, 1.0], size=(NB, self.P))
        self.n = np.bincount(self.codes, minlength=self.P).astype(np.float64)

    def psum(self, v):
        return np.bincount(self.codes, weights=v, minlength=self.P)


def mean_diff(cl, d):
    """d: per-slice difference (already averaged over seeds) -> effect, CI, permutation p."""
    s = cl.psum(d)
    eff = s.sum() / cl.n.sum()
    boot = (cl.W @ s) / (cl.W @ cl.n)
    perm = (cl.flip @ s) / cl.n.sum()
    p = (1 + np.sum(np.abs(perm) >= abs(eff) - 1e-12)) / (NB + 1)
    return eff, np.percentile(boot, 2.5), np.percentile(boot, 97.5), np.percentile(boot, 5), p, boot


def macro_f1_diff(cl, A, B):
    """Per-seed Macro-F1 difference on resampled patients, averaged over seeds."""
    def conf(df):  # per-patient 3x3 confusion counts -> [P, 9]
        c = np.zeros((cl.P, 9))
        np.add.at(c, (cl.codes, df.y.values * 3 + df.pred.values), 1.0)
        return c

    def f1(C):  # C [..., 9] -> macro F1
        C = C.reshape(*C.shape[:-1], 3, 3)
        tp = np.diagonal(C, axis1=-2, axis2=-1)
        prec = tp / np.maximum(C.sum(-2), 1e-12)
        rec = tp / np.maximum(C.sum(-1), 1e-12)
        return np.mean(2 * prec * rec / np.maximum(prec + rec, 1e-12), axis=-1)

    obs, boots = [], []
    for a, b in zip(A, B):
        ca, cb = conf(a), conf(b)
        obs.append(f1(ca.sum(0)) - f1(cb.sum(0)))
        boots.append(f1(cl.W @ ca) - f1(cl.W @ cb))
    for a in A:  # sanity: the confusion-based F1 equals sklearn's on the pooled slices
        assert abs(f1(conf(a).sum(0)) - f1_score(a.y, a.pred, average="macro")) < 1e-9
    boot = np.mean(boots, axis=0)
    return float(np.mean(obs)), np.percentile(boot, 2.5), np.percentile(boot, 97.5), np.percentile(boot, 5)


ROWS = []


def compare(family, name, A, B, metrics=("pg", "iou", "f1")):
    assert all(a.index.equals(A[0].index) for a in A + B)
    cl = Cluster(A[0].pid.values)
    out = {}
    for m in metrics:
        if m == "f1":
            e, lo, hi, lo1, = macro_f1_diff(cl, A, B)
            ROWS.append(dict(family=family, comparison=name, metric="slice Macro-F1", n_patients=cl.P,
                             n_slices=len(A[0]), seeds=len(A), effect_pp=100 * e, ci_low=100 * lo, ci_high=100 * hi,
                             ni_lower_95=100 * lo1, noninferior=bool(100 * lo1 > -2), p_perm=np.nan))
            continue
        d = np.mean([a[m].values for a in A], 0) - np.mean([b[m].values for b in B], 0)
        e, lo, hi, lo1, p, boot = mean_diff(cl, d)
        out[m] = boot
        ROWS.append(dict(family=family, comparison=name, metric={"pg": "CAM Pointing Game", "iou": "CAM IoU@k"}[m],
                         n_patients=cl.P, n_slices=len(A[0]), seeds=len(A), effect_pp=100 * e, ci_low=100 * lo,
                         ci_high=100 * hi, ni_lower_95=np.nan, noninferior=np.nan, p_perm=p,
                         ci90_low=100 * lo1, ci90_high=100 * np.percentile(boot, 95)))  # TOST (revision 26/11/2026)
    return out


def retention(family, name, BUD, FULL, BASE):
    cl = Cluster(BASE[0].pid.values)
    mean = lambda X: np.mean([x.pg.values for x in X], 0)  # noqa: E731
    g_b, g_f = cl.psum(mean(BUD) - mean(BASE)), cl.psum(mean(FULL) - mean(BASE))
    ratio = g_b.sum() / g_f.sum()
    boot = (cl.W @ g_b) / (cl.W @ g_f)
    ROWS.append(dict(family=family, comparison=name, metric="PG gain retention", n_patients=cl.P,
                     n_slices=len(BASE[0]), seeds=len(BASE), effect_pp=100 * ratio,
                     ci_low=100 * np.percentile(boot, 2.5), ci_high=100 * np.percentile(boot, 97.5),
                     ni_lower_95=np.nan, noninferior=np.nan, p_perm=np.nan))


def holm(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    idx = np.argsort(p[ok])
    pv = p[ok][idx]
    m = len(pv)
    adj = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * pv))
    tmp = np.empty(m)
    tmp[idx] = adj
    q[ok] = tmp
    return q


def main():
    S3 = (0, 1, 2)
    # ---------------- RTX 4090 (main comparison, seeds 0-2)
    F = "RTX 4090"
    base_m, mac_m, rrr_m = arm("baselines_4090", MB, S3), arm("h2", MB, S3), arm("rrr", MB, S3)
    base_e, mac_e = arm("baselines_4090", EB, S3), arm("h2", EB, S3)
    compare(F, "MA-CAM vs Baseline (MobileNetV3-L)", mac_m, base_m)
    compare(F, "MA-CAM vs Baseline (EfficientNet-B0)", mac_e, base_e)
    compare(F, "RRR vs Baseline (MobileNetV3-L)", rrr_m, base_m)
    compare(F, "MA-CAM vs RRR (MobileNetV3-L)", mac_m, rrr_m, metrics=("pg",))
    # ---------------- RTX 5090 (seeds 0-4 unless stated)
    F = "RTX 5090"
    S5, S10 = range(5), range(10)
    kw = dict(source="5090")
    b10, m10 = arm("x5090_baseline", MB, S10, **kw), arm("x5090_macam", MB, S10, **kw)
    compare(F, "E1: MA-CAM vs Baseline, seeds 0-9", m10, b10)
    b5, m5 = b10[:5], m10[:5]
    budgets = {}
    for f in ("01", "05", "10", "25", "50"):
        budgets[f] = arm("x5090_mask", MB, S5, tag_fmt="main_f{k}_s{s}_m" + f, **kw)
        compare(F, f"E2/E8: masks {int(f)}% vs Baseline", budgets[f], b5, metrics=("pg",))
        retention(F, f"E2/E8: masks {int(f)}%", budgets[f], m5, b5)
    for f in ("10", "25"):
        compare(F, f"E2: masks {int(f)}% vs all masks", budgets[f], m5, metrics=("pg",))
    box100 = arm("x5090_box", MB, S5, tag_fmt="main_f{k}_s{s}_b100", **kw)
    box25 = arm("x5090_box", MB, S5, tag_fmt="main_f{k}_s{s}_b25", **kw)
    compare(F, "E6: boxes 100% vs Baseline", box100, b5, metrics=("pg", "f1"))
    compare(F, "E6: boxes 100% vs masks 100%", box100, m5, metrics=("pg",))
    compare(F, "E6: boxes 25% vs masks 25%", box25, budgets["25"], metrics=("pg",))
    retention(F, "E6: boxes 100%", box100, m5, b5)
    retention(F, "E6: boxes 25%", box25, m5, b5)
    shift = arm("x5090_shift", MB, S5, **kw)
    compare(F, "E7: shifted masks vs Baseline", shift, b5, metrics=("pg", "f1"))
    seg = arm("x5090_seg", MB, S5, **kw)
    compare(F, "E3: MA-CAM vs multi-task segmentation", m5, seg)
    compare(F, "E3: multi-task segmentation vs Baseline", seg, b5, metrics=("pg",))
    retention(F, "E3: multi-task segmentation", seg, m5, b5)
    compare(F, "E4: MA-CAM vs Baseline (ResNet-50)", arm("x5090_macam", RN, S5, **kw), arm("x5090_baseline", RN, S5, **kw))
    if (LOGS / "slice_cam" / "x5090s512_macam").exists():
        for bb, lab in ((MB, "MobileNetV3-L"), (RN, "ResNet-50")):
            compare(F, f"E9 (512 px): MA-CAM vs Baseline ({lab})", arm("x5090s512_macam", bb, S3, **kw),
                    arm("x5090s512_baseline", bb, S3, **kw))
    R = pd.DataFrame(ROWS)
    R["p_holm"] = np.nan
    for fam in R.family.unique():
        i = R.family == fam
        R.loc[i, "p_holm"] = holm(R.loc[i, "p_perm"].values)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "cluster_tests.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(R.drop(columns=["family"]).round(4).to_string())
    print("wrote", (OUT / "cluster_tests.csv").relative_to(ROOT))


if __name__ == "__main__":
    main()
