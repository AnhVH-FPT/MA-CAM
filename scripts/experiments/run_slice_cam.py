#!/usr/bin/env python3
"""
run_slice_cam.py - per-slice CAM localization of the RTX 5090 runs (E1-E4, E6-E9), inference only, for the
patient-cluster re-analysis of the manuscript (stats_cluster.py). The RTX 4090 runs already store per-slice values
in outputs/logs/xai/<group>/<bb>/<tag>/xai.npz; the 5090 runs stored only run means, so their true-class CAM is
recomputed here from best_model.pt on the Figshare test slices of each run (same code path as the trainer:
src/xai/metrics/localization.cam_maps + slice_metrics; PG tolerance scales with the input size).

Output: outputs/logs/slice_cam/<group>/<backbone>/<tag>.npz with slice_id, pid, y, pg, iou, ebpg (resumable).
Every run is checked against the run mean in its result.json (|difference| printed; GPU kernels differ from the
RTX 5090, so small differences in tie-breaking are expected).
Usage:
  python -u scripts/experiments/run_slice_cam.py                 # 256 px runs
  H2_SIZE=512 python -u scripts/experiments/run_slice_cam.py --e9  # 512 px runs (E9)
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments.run_x5090 import cfg_of, jobs, select_seg  # noqa: E402
from scripts.experiments.run_x5090_eval import load  # noqa: E402
from src.datasets.h2_data import H2Data  # noqa: E402
from src.utils.progress import Progress  # noqa: E402
from src.xai.metrics.localization import cam_maps, slice_metrics  # noqa: E402

OUT = ROOT / "outputs" / "logs" / "slice_cam"


def run_one(cfg, data, dev, bs):
    out = OUT / cfg.group / cfg.backbone / f"{cfg.tag}.npz"
    if out.exists():
        return None
    model = load(cfg, dev)
    idx = data.indices(cfg.fold, "test")
    acc = {"pg": [], "iou": [], "ebpg": []}
    with torch.no_grad():
        for b0 in range(0, len(idx), bs):
            x, y, t, _ = data.batch(idx[b0:b0 + bs])
            m = slice_metrics(cam_maps(model, x, y), t)
            for q in acc:
                acc[q].append(np.asarray(m[q]))
    z = np.load(cfg.preds_path, allow_pickle=True)
    res = {q: np.concatenate(v).astype(np.float32) for q, v in acc.items()}
    assert np.array_equal(np.asarray(data.slice_id)[idx], z["test_slice_id"]), "test slice order differs from preds.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, slice_id=z["test_slice_id"], pid=z["test_pid"], y=z["test_y"], **res)
    ref = json.loads(cfg.log_path.read_text(encoding="utf-8"))["metrics"]["test"]["xai_pg"]
    del model
    return cfg.run_id, float(res["pg"].mean()), float(ref)


def main():
    e9 = "--e9" in sys.argv
    dev = torch.device("cuda")
    data = H2Data("main")
    if e9:
        todo = [cfg_of(j) for j in jobs("e9")]
        bs = 16
    else:
        todo = [cfg_of(j) for st in ("e1a", "e1b", "resnet", "mask", "box", "shift", "lowmask") for j in jobs(st)]
        todo += [cfg_of(j) for j in jobs("seg", select_seg(None, None))]
        bs = 32
    todo = [c for c in todo if c.log_path.exists()]
    done = sum((OUT / c.group / c.backbone / f"{c.tag}.npz").exists() for c in todo)
    bar = Progress(len(todo), already_done=done)
    print(f"==== slice CAM: {len(todo)} runs ({done} done), input {data.image.shape[-1]} px", flush=True)
    worst = 0.0
    for c in todo:
        r = run_one(c, data, dev, bs)
        gc.collect()
        torch.cuda.empty_cache()
        if r:
            worst = max(worst, abs(r[1] - r[2]))
            print(f"   {r[0]}: PG {r[1]:.4f} (result.json {r[2]:.4f})", flush=True)
            bar.step(r[0])
    print(f"==== done; largest |PG - result.json| in this pass: {worst:.4f}", flush=True)


if __name__ == "__main__":
    main()
