#!/usr/bin/env python3
"""
check_pipeline_integrity.py - end-to-end consistency check of Phases 1-3 (data -> splits -> training -> XAI ->
uncertainty -> Phase 3 -> workbook). Read-only except the verdict: outputs/logs/phase3/integrity.json and sheet
Data_Audit (stage "integrity_phase1_3").

Checks
  D1  h2_256.npz labels == split CSV labels (0 Meningioma, 1 Glioma, 2 Pituitary), external index uses the same ids
  D2  main folds: test PIDs = outer fold; train / val / cal / test disjoint by PID AND by PID root (inner split)
  D3  PID-root folds: no PID root shared between test and train / val / cal
  P1  every Phase-2 reference run (A1 = baselines_4090, A3 = h2, A4 = rrr; 15 each) has result.json, preds.npz and
      best_model.pt; its test slice ids equal the split of its fold
  P2  Phase 2B / 2C cover exactly those runs (same slice ids as preds.npz)
  P3  Phase 3 repro gate passed (A1 and A3 retrained on the 4090: identical test logits)
  P4  Phase 3 runs: complete, deterministic, same recipe as A1 / A3 except the ablated field
  X1  workbook rows (Baselines_4090, H2_Main) equal the result.json metrics
  X2  external pHash test pool contains no Figshare copy, judged by the flip-aware NCC audit
      (audit_external_strict.py; FAILS since 20/11/2026: the pHash missed flipped copies)
  X3  strict external pool (eligible_strict) is clean: NCC <= null threshold, no augmented file, tumour labels
Usage:  python scripts/experiments/check_pipeline_integrity.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.excel_logger import MasterExcelLogger  # noqa: E402

LOGS, CKPT, PROC = ROOT / "outputs" / "logs", ROOT / "outputs" / "checkpoints", ROOT / "data" / "processed"
BB = "mobilenetv3_large"
RES = []


def check(cid, ok, value, expected, note=""):
    RES.append({"stage": "integrity_phase1_3", "check": cid, "value": str(value), "expected": str(expected),
                "passed": bool(ok), "note": note})
    print(f"  [{'PASS' if ok else 'FAIL'}] {cid}: {value}" + (f"  ({note})" if note else ""), flush=True)


def roles(df, k):
    return {r: df[df[f"role_f{k}"] == r] for r in ("train", "val", "cal", "test")}


def main():
    z = np.load(PROC / "h2_256.npz")
    inner = pd.read_csv(PROC / "inner_splits.csv", dtype={"pid": str, "pid_root": str})
    rootf = pd.read_csv(PROC / "root_pid_5cv.csv", dtype={"pid": str, "pid_root": str})
    lab = dict(zip(z["slice_id"].tolist(), z["label"].tolist()))
    mism = int((inner.slice_id.map(lab) != inner.label).sum())
    cmap = inner.groupby("label").class_name.first().to_dict()
    check("D1 labels npz vs CSV", mism == 0 and cmap == {0: "Meningioma", 1: "Glioma", 2: "Pituitary"},
          f"{mism} mismatches, map {cmap}", "0, {0: Meningioma, 1: Glioma, 2: Pituitary}")
    ext_bad = 0
    for n in ("nickparvar", "sorour_bbox"):
        p = PROC / "external" / f"{n}_index.csv"
        if p.exists():
            e = pd.read_csv(p)
            want = e.class_name.map({"meningioma": 0, "glioma": 1, "pituitary": 2}).fillna(-1).astype(int)
            ext_bad += int((e.label != want).sum())
    check("D1b external label ids", ext_bad == 0, f"{ext_bad} mismatches", 0)

    leaks = []
    for k in range(1, 6):
        r = roles(inner, k)
        if set(r["test"].pid) != set(inner[inner.fold == k].pid):
            leaks.append(f"f{k} test != outer fold")
        for a in ("train", "val", "cal", "test"):
            for b in ("train", "val", "cal", "test"):
                if a < b:
                    if set(r[a].pid) & set(r[b].pid):
                        leaks.append(f"f{k} PID {a}/{b}")
                    if a != "test" and b != "test" and set(r[a].pid_root) & set(r[b].pid_root):
                        leaks.append(f"f{k} root {a}/{b}")
    check("D2 main folds disjoint (PID; PID root inside training folds)", not leaks, leaks or "none", "none",
          "PID roots may cross the cvind test fold by design of the published protocol; see D3")
    leaks = []
    for k in range(1, 6):
        r = roles(rootf, k)
        for a in ("train", "val", "cal"):
            if set(r[a].pid_root) & set(r["test"].pid_root):
                leaks.append(f"f{k} root {a}/test")
    check("D3 PID-root folds: test roots unseen", not leaks, leaks or "none", "none")

    from src.datasets.h2_data import H2Data
    data = H2Data("main", device="cpu", load_masks=False)
    miss, bad_ids, cov2b, cov2c = [], [], 0, 0
    for g in ("baselines_4090", "h2", "rrr"):
        for k in range(1, 6):
            for s in range(3):
                t = f"main_f{k}_s{s}"
                lg, ck = LOGS / g / BB / t, CKPT / g / BB / t
                if not ((lg / "result.json").exists() and (lg / "preds.npz").exists() and (ck / "best_model.pt").exists()):
                    miss.append(f"{g}/{t}")
                    continue
                pr = np.load(lg / "preds.npz", allow_pickle=True)
                if not np.array_equal(pr["test_slice_id"], data.slice_id[data.indices(k, "test")]):
                    bad_ids.append(f"{g}/{t}")
                xa = LOGS / "xai" / g / BB / t / "xai.npz"
                un = LOGS / "uncertainty" / g / BB / t / "unc.npz"
                cov2b += xa.exists() and np.array_equal(np.load(xa)["slice_id"], pr["test_slice_id"])
                cov2c += un.exists() and np.array_equal(np.load(un, allow_pickle=True)["slice_id"], pr["test_slice_id"])
    check("P1 Phase-2 reference runs complete, test ids = split", not miss and not bad_ids,
          f"missing {len(miss)}, wrong ids {len(bad_ids)}", "0, 0", ", ".join((miss + bad_ids)[:5]))
    check("P2 Phase 2B / 2C cover the 45 MobileNetV3 runs with the same slices", cov2b == 45 and cov2c == 45,
          f"2B {cov2b}/45, 2C {cov2c}/45", "45/45")

    rg = LOGS / "phase3" / "repro_gate.json"
    rep = json.loads(rg.read_text()) if rg.exists() else {}
    check("P3 repro gate (A1, A3 retrained on the 4090)", rep.get("passed") is True,
          [(r["reference"], r["max_abs_logit_diff"]) for r in rep.get("runs", [])] or "missing",
          "max |logit diff| = 0", f"torch {rep.get('torch')}, cuDNN {rep.get('cudnn')}, {rep.get('gpu')}")

    ref = {"ce": json.loads((LOGS / "baselines_4090" / BB / "main_f1_s0" / "result.json").read_text())["config"],
           "h2": json.loads((LOGS / "h2" / BB / "main_f1_s0" / "result.json").read_text())["config"]}
    allowed = {"A0": {"head"}, "A2": {"radius"}, "A3_nowarmup": {"lam_warmup_epochs"}, "A3_cam8": {"cam_levels"},
               "A1_root": {"protocol"}, "A3_root": {"protocol"}}
    ignore = {"fold", "seed", "group", "variant", "out_root", "head", "cam_levels"}
    n_ok, n_tot, diffs = 0, 0, []
    for cid, extra in allowed.items():
        grp, proto = ("phase3_rootpid", "root") if cid.endswith("root") else ("phase3", "main")
        for k in range(1, 6):
            for s in range(3):
                n_tot += 1
                p = LOGS / grp / BB / f"{proto}_f{k}_s{s}_{cid}" / "result.json"
                if not p.exists():
                    continue
                c = json.loads(p.read_text())["config"]
                base = ref["h2" if c["method"] == "h2" else "ce"]
                d = {f for f in c if f not in ignore | extra and c.get(f) != base.get(f)}
                d |= {f for f in extra if f in ("head", "cam_levels") and c.get(f) == base.get(f, {"head": "cam", "cam_levels": "8+16"}[f])}
                if d or not c["deterministic"]:
                    diffs.append(f"{cid} f{k}s{s}: {sorted(d)}")
                else:
                    n_ok += 1
    check("P4 Phase 3 runs complete and same recipe except the ablated field", n_ok == n_tot and not diffs,
          f"{n_ok}/{n_tot} ok", f"{n_tot}/{n_tot}", "; ".join(diffs[:4]))

    xl = pd.read_excel(ROOT / "outputs" / "H2_master_results.xlsx", sheet_name=None)
    bad = 0
    for sheet, grp in (("Baselines_4090", "baselines_4090"), ("H2_Main", "h2")):
        df = xl[sheet]
        for _, r in df.iterrows():
            rid = str(r.get("run_id", ""))
            p = LOGS / rid / "result.json"
            if not rid.startswith(grp) or not p.exists() or "test_slice_macro_f1" not in df:
                continue
            v = json.loads(p.read_text())["metrics"]["test"]["slice_macro_f1"]
            bad += abs(float(r["test_slice_macro_f1"]) - v) > 1e-9
    check("X1 workbook rows = result.json", bad == 0, f"{bad} mismatching rows", 0)

    ok_ext = True
    for n in ("nickparvar", "sorour_bbox"):
        p = PROC / "external" / f"{n}_index.csv"
        if p.exists():
            e = pd.read_csv(p)
            el = e[e.eligible_external_test]
            ok_ext &= not el.dup_figshare.any() and (el.label >= 0).all()
    strict = PROC / "external" / "ext_strict.csv"
    if strict.exists():
        # the pHash pool is judged against the flip-aware NCC audit (final audit 20/11/2026)
        s = pd.read_csv(strict)
        n_leak = int(s.leak.sum())
        check("X2 external pHash pool free of Figshare copies (judged by flip-aware NCC)", ok_ext and n_leak == 0,
              f"{n_leak} flipped / augmented Figshare copies among {int((s.subset != 'nick_notumour').sum())} "
              "tumour images; results are reported on the strict pool (X3)", 0)
        aud = json.loads((LOGS / "eda" / "external_strict_audit.json").read_text(encoding="utf-8"))
        st = s[s.eligible_strict & (s.subset != "nick_notumour")]
        ok = bool((st.ncc_max <= aud["threshold"]).all() and not st.aug_file.any() and (st.label >= 0).all())
        check("X3 strict external pool clean (NCC <= null p99, no aug files, tumour labels)", ok,
              f"{len(st)} tumour images, max NCC {st.ncc_max.max():.3f} <= {aud['threshold']:.3f}", True)
    else:
        check("X2 external test pool clean", ok_ext, ok_ext, True)

    n_fail = sum(not r["passed"] for r in RES)
    (LOGS / "phase3").mkdir(parents=True, exist_ok=True)
    (LOGS / "phase3" / "integrity.json").write_text(json.dumps({"n_checks": len(RES), "n_failed": n_fail, "checks": RES},
                                                               indent=1, ensure_ascii=False), encoding="utf-8")
    MasterExcelLogger().upsert("Data_Audit", RES)
    print(f"==== {len(RES) - n_fail}/{len(RES)} checks passed", flush=True)


if __name__ == "__main__":
    main()
