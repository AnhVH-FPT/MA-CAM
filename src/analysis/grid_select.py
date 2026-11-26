"""
grid_select.py - selection rule of the H2 grid search (plan section 6.2).

Among all configurations whose validation Macro-F1 is at most `tol_pp` percentage points below the
lambda = 0 reference, pick the one with the highest validation IoU@k (ties: higher EBPG, then smaller
lambda, then smaller radius). The lambda = 0 reference itself is always eligible.
"""


def select(rows: list[dict], ref_f1: float, tol_pp: float = 1.0) -> dict:
    """rows: dicts with lam, radius, val_f1, val_iou, val_ebpg -> the chosen row (eligible flags added)."""
    for r in rows:
        r["delta_f1_pp"] = (r["val_f1"] - ref_f1) * 100
        r["eligible"] = r["delta_f1_pp"] >= -tol_pp - 1e-9
    ok = [r for r in rows if r["eligible"]]
    return max(ok, key=lambda r: (round(r["val_iou"], 6), round(r["val_ebpg"], 6), -r["lam"], -r["radius"]))
