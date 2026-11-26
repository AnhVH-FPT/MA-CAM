#!/usr/bin/env python3
"""
stats_phase3_patient.py - slice-level McNemar and patient-level bootstrap for the Phase 3 comparisons that
the paper reports (same procedure as Phase 2A, summarize_phase2a.mcnemar / patient_bootstrap):

  A3 (H2) vs A1 (Baseline)              cvind folds        h2 / baselines_4090
  A2 (H2, r = 0) vs A1 (Baseline)       cvind folds        phase3 A2 / baselines_4090
  A3_root vs A1_root                    PID-root folds     phase3_rootpid
For each seed (0-2) the test predictions of the 5 folds are pooled (every slice exactly once), then
  * exact McNemar test on slice correctness, Holm over the 9 tests (3 comparisons x 3 seeds);
  * 2000 patient-resampling bootstrap, 95 % CI of a - b for slice Macro-F1, patient accuracy, patient Macro-F1
    (patient prediction = mean slice probability).
Non-inferiority (final audit 20/11/2026; margin declared AFTER the CIs above were seen, reported as such):
  H2 is non-inferior to the baseline if the one-sided 97.5 % lower bound of the patient-bootstrap difference
  a - b exceeds -delta. Primary: slice Macro-F1, delta = 2 pp (below the 3-pp tolerance pre-registered for gate
  G1 in plan 02), one-sided bootstrap p = P*(diff <= -delta), Holm over the 9 primary tests (3 comparisons x
  3 seeds), alpha = 0.025. Secondary (no Holm): patient accuracy / patient Macro-F1 at delta = 2 pp, and every
  metric at delta = 1 pp. Comparisons: A3 vs A1, A3_root vs A1_root, H2 vs Baseline EfficientNet-B0 (cvind).
Output: outputs/logs/phase3/mcnemar_bootstrap_phase3.csv, noninferiority_phase3.csv + rows in sheet Stats_Tests.
Usage:  python scripts/experiments/stats_phase3_patient.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments.summarize_phase2a import mcnemar, patient_bootstrap  # noqa: E402
from scripts.experiments.summarize_phase3 import holm  # noqa: E402
from src.utils.excel_logger import MasterExcelLogger  # noqa: E402
from src.utils.metrics import softmax  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
BB, EB = "mobilenetv3_large", "efficientnet_b0"
RUN = {"A1": ("baselines_4090", "main_f{k}_s{s}", BB), "A3": ("h2", "main_f{k}_s{s}", BB),
       "A2": ("phase3", "main_f{k}_s{s}_A2", BB), "A1_root": ("phase3_rootpid", "root_f{k}_s{s}_A1_root", BB),
       "A3_root": ("phase3_rootpid", "root_f{k}_s{s}_A3_root", BB),
       "Baseline_EffB0": ("baselines_4090", "main_f{k}_s{s}", EB), "H2_EffB0": ("h2", "main_f{k}_s{s}", EB)}
COMPARISONS = [("A3", "A1", "cvind"), ("A2", "A1", "cvind"), ("A3_root", "A1_root", "PID-root")]
NI_COMPARISONS = [("A3", "A1", "cvind"), ("A3_root", "A1_root", "PID-root"), ("H2_EffB0", "Baseline_EffB0", "cvind")]
NI_PRIMARY, NI_MARGINS, NI_ALPHA = ("slice_macro_f1", 0.02), (0.02, 0.01), 0.025


def pooled(cid, seed):
    grp, tag, bb = RUN[cid]
    rows = []
    for k in range(1, 6):
        z = np.load(LOGS / grp / bb / tag.format(k=k, s=seed) / "preds.npz", allow_pickle=True)
        p = softmax(z["test_logits"])
        rows.append(pd.DataFrame({"slice_id": z["test_slice_id"], "pid": z["test_pid"], "y": z["test_y"],
                                  **{f"p{c}": p[:, c] for c in range(3)}}))
    return pd.concat(rows).sort_values("slice_id").reset_index(drop=True)


def main():
    rows = []
    for a, b, folds in COMPARISONS:
        for s in range(3):
            pa, pb = pooled(a, s), pooled(b, s)
            mc = mcnemar(pa, pb)
            bs = patient_bootstrap(pa, pb)
            comp = f"Phase 3: {a} vs {b} ({folds} folds)"
            rows.append({"comparison": comp, "metric": f"slice correctness (seed {s})",
                         "test": "McNemar exact, pooled test slices", "n_pairs": len(pa),
                         "statistic": mc["n_a_right_b_wrong"] - mc["n_a_wrong_b_right"], "p_value": mc["p_value"],
                         "effect": mc["effect"],
                         "note": f"{a} right & {b} wrong: {mc['n_a_right_b_wrong']}; "
                                 f"{a} wrong & {b} right: {mc['n_a_wrong_b_right']}"})
            for m, (pt, lo, hi) in bs.items():
                rows.append({"comparison": comp, "metric": f"{m} (seed {s})",
                             "test": "patient bootstrap 2000x, 95 % CI of a - b", "n_pairs": int(pa.pid.nunique()),
                             "effect": pt, "ci_low": lo, "ci_high": hi,
                             "note": "CI excludes 0" if lo > 0 or hi < 0 else "CI includes 0"})
            print(f"{comp} seed {s}: McNemar {mc['n_a_right_b_wrong']}/{mc['n_a_wrong_b_right']} p = {mc['p_value']:.3g}"
                  f" | patient acc {100 * bs['patient_acc'][0]:+.2f} [{100 * bs['patient_acc'][1]:+.2f}; "
                  f"{100 * bs['patient_acc'][2]:+.2f}] | slice F1 {100 * bs['slice_macro_f1'][0]:+.2f} "
                  f"[{100 * bs['slice_macro_f1'][1]:+.2f}; {100 * bs['slice_macro_f1'][2]:+.2f}]", flush=True)
    df = pd.DataFrame(rows)
    mcn = df.test.str.startswith("McNemar")
    df.loc[mcn, "p_holm"] = holm(df.loc[mcn, "p_value"].values)
    df.loc[mcn, "note"] = df.loc[mcn, "note"] + f"; Holm over {int(mcn.sum())} McNemar tests"
    df.to_csv(LOGS / "phase3" / "mcnemar_bootstrap_phase3.csv", index=False)
    ni = noninferiority()
    ni.to_csv(LOGS / "phase3" / "noninferiority_phase3.csv", index=False)
    MasterExcelLogger().upsert("Stats_Tests", df.to_dict("records") + ni.drop(columns=["decision"]).to_dict("records"))
    print("==== done", flush=True)


def noninferiority():
    rows = []
    for a, b, folds in NI_COMPARISONS:
        for s in range(3):
            _, boots = patient_bootstrap(pooled(a, s), pooled(b, s), return_boots=True)
            for m, d in boots.items():
                for delta in NI_MARGINS:
                    lo = float(np.percentile(d, 100 * NI_ALPHA))
                    p = float((1 + (d <= -delta).sum()) / (len(d) + 1))
                    rows.append({"comparison": f"Non-inferiority: {a} vs {b} ({folds} folds)",
                                 "metric": f"{m} (seed {s}, delta {100 * delta:.0f} pp)",
                                 "test": "non-inferiority, patient bootstrap 2000x, one-sided",
                                 "n_pairs": 233, "effect": float(np.mean(d)), "ci_low": lo, "p_value": p,
                                 "primary": (m, delta) == NI_PRIMARY})
    df = pd.DataFrame(rows)
    pr = df.primary
    df.loc[pr, "p_holm"] = holm(df.loc[pr, "p_value"].values)
    df["decision"] = np.where(df.ci_low > -df.metric.str.extract(r"delta (\d+)")[0].astype(float) / 100,
                              "non-inferior", "not shown")
    df["note"] = np.where(pr, f"primary; Holm over {int(pr.sum())}; lower bound = one-sided 97.5 % bootstrap; "
                              "margin declared post hoc (20/11/2026)",
                          "secondary, no multiplicity correction; margin declared post hoc")
    df["note"] = df["note"] + "; " + df["decision"]
    for r in df[pr].itertuples():
        print(f"NI {r.comparison} {r.metric}: lower {100 * r.ci_low:+.2f} pp, p {r.p_value:.3g}, "
              f"p Holm {r.p_holm:.3g} -> {r.decision}", flush=True)
    return df


if __name__ == "__main__":
    main()
