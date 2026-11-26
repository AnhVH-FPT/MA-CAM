"""
excel_logger.py - single results workbook for the whole H2 study: outputs/H2_master_results.xlsx

Sheets (created with their header row on first use):
  Data_Audit, Baselines, Baselines_4090, Grid_Search, H2_Main, XAI, Uncertainty,
  Ablation_A0_A9, Error_Analysis, CPU_Deployment, Stats_Tests

MasterExcelLogger.upsert(sheet, rows, key) replaces rows with the same key and appends new ones;
unknown columns are appended to the header. Writes are atomic: the workbook is saved to a
temporary file in outputs/ and then moved over the old file with os.replace, so a crash or power
cut during saving never corrupts the workbook. If the workbook is locked (open in Excel), the rows
are queued in outputs/logs/excel_pending.jsonl and flushed on the next successful write.
"""
import json
import os
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

from src.utils.checkpoint_manager import file_lock

ROOT = Path(__file__).resolve().parents[2]
XLSX = ROOT / "outputs" / "H2_master_results.xlsx"
PENDING = ROOT / "outputs" / "logs" / "excel_pending.jsonl"

_RUN = ["run_id", "backbone", "protocol", "fold", "seed"]
_CLS = ["test_slice_acc", "test_slice_macro_f1", "test_slice_bal_acc", "test_slice_auc", "test_slice_ece",
        "test_slice_brier", "test_slice_aurc", "test_patient_acc", "test_patient_macro_f1", "test_patient_bal_acc",
        "test_patient_auc"]
SHEETS = {
    "Data_Audit": (["stage", "check"], ["stage", "check", "value", "expected", "passed", "note", "timestamp"]),
    "Baselines": (["run_id"], _RUN + ["best_epoch", "epochs_run", "train_minutes", "val_slice_macro_f1"] + _CLS
                  + ["timestamp"]),
    "Baselines_4090": (["run_id"], _RUN + ["best_epoch", "epochs_run", "train_minutes", "val_slice_macro_f1"]
                       + _CLS + ["test_xai_iou", "test_xai_dice", "test_xai_pg", "test_xai_ebpg", "timestamp"]),
    "Grid_Search": (["run_id"], ["run_id", "method", "backbone", "fold", "seed", "lambda", "radius_px",
                                 "best_epoch", "val_slice_macro_f1", "delta_f1_vs_lambda0_pp", "val_iou",
                                 "val_dice", "val_pointing_game", "val_ebpg", "eligible", "selected", "note",
                                 "timestamp"]),
    "H2_Main": (["run_id"], _RUN + ["method", "lambda", "radius_px", "best_epoch", "epochs_run", "train_minutes",
                                    "val_slice_macro_f1"] + _CLS + ["test_xai_iou", "test_xai_dice", "test_xai_pg",
                                                                    "test_xai_ebpg", "timestamp"]),
    "XAI": (["run_id", "method"], ["run_id", "group", "backbone", "fold", "seed", "method", "iou_topk", "dice_topk",
                                   "pointing_game", "ebpg", "iou_thr05", "dice_thr05", "deletion_auc",
                                   "insertion_auc", "p_orig", "dp_tumor", "dp_background", "acc_after_tumor_removal",
                                   "sanity_spearman_head", "sanity_spearman_top25", "sanity_spearman_top50",
                                   "sanity_spearman_all", "sanity_ssim_all", "timestamp"]),
    "Uncertainty": (["run_id", "score", "level"], ["run_id", "group", "backbone", "fold", "seed", "score", "level",
                                                   "temperature", "ece_before", "ece_after", "nll_before",
                                                   "nll_after", "brier_before", "brier_after", "cp05_coverage",
                                                   "cp05_avg_set_size", "cp10_coverage", "cp10_avg_set_size", "aurc",
                                                   "eaurc", "failure_auroc", "f1_cov80", "f1_cov90", "f1_cov95",
                                                   "acc_cov80", "acc_cov90", "acc_cov95", "timestamp"]),
    "Ablation_A0_A9": (["config_id", "fold", "seed"], ["config_id", "description", "run_id", "fold", "seed",
                                                       "test_slice_macro_f1", "test_slice_acc", "test_iou",
                                                       "test_pointing_game", "test_slice_ece", "aurc", "timestamp"]),
    "Error_Analysis": (["model", "group_type", "group_value"], ["model", "group_type", "group_value", "n",
                                                                "error_rate", "mean_iou", "pointing_game",
                                                                "rejected_rate", "note", "timestamp"]),
    "CPU_Deployment": (["model", "precision", "threads", "cpu"],["model", "precision", "threads", "params_m", "gflops",
                                                           "size_mb", "latency_p50_ms", "latency_p95_ms",
                                                           "peak_ram_mb", "macro_f1", "ece", "cpu",
                                                           "onnxruntime", "timestamp"]),
    "Stats_Tests": (["comparison", "metric", "test"], ["comparison", "metric", "test", "n_pairs", "statistic",
                                                       "p_value", "p_holm", "effect", "ci_low", "ci_high", "note",
                                                       "timestamp"]),
}
HEADER_FILL = PatternFill("solid", fgColor="1F3864")
LEGACY_EMPTY = ("XAI_Faithfulness", "Uncertainty_Selective")   # renamed to XAI / Uncertainty (Phase 2, 20/11/2026)


class MasterExcelLogger:
    def __init__(self, path: Path = XLSX, pending: Path = PENDING):
        self.path, self.pending = Path(path), Path(pending)

    # ------------------------------------------------------------------ public API
    def upsert(self, sheet: str, rows: list[dict], key: list[str] | None = None, replace: bool = False):
        """replace=True drops every existing data row of the sheet first (full rewrite of a results table)."""
        if sheet not in SHEETS:
            raise KeyError(f"unknown sheet {sheet}; expected one of {list(SHEETS)}")
        ts = datetime.now().isoformat(timespec="seconds")
        rows = [{**r, "timestamp": r.get("timestamp", ts)} for r in rows]
        with file_lock(self.path):
            return self._upsert_locked(sheet, rows, key, replace)

    def _upsert_locked(self, sheet, rows, key, replace=False):
        queue = self._read_pending() + [{"sheet": sheet, "key": key or SHEETS[sheet][0], "rows": rows, "replace": replace}]
        try:
            wb = self._open()
            for item in queue:
                self._merge(wb, item["sheet"], item["rows"], item["key"], item.get("replace", False))
            self._save(wb)
        except PermissionError:
            self._write_pending(queue)
            print(f"  [excel] {self.path.name} is locked (open in Excel?); {len(rows)} row(s) queued in "
                  f"{self.pending.relative_to(ROOT)}")
            return False
        if self.pending.exists():
            self.pending.unlink()
        return True

    def log_audit(self, rows: list[dict]):
        return self.upsert("Data_Audit", rows)

    def ensure(self):
        self._save(self._open())

    # ------------------------------------------------------------------ internals
    def _open(self):
        if self.path.exists():
            wb = load_workbook(self.path)
        else:
            wb = Workbook()
            wb.remove(wb.active)
        for name in LEGACY_EMPTY:
            if name in wb.sheetnames and wb[name].max_row <= 1:
                wb.remove(wb[name])
        for name, (_, cols) in SHEETS.items():
            if name not in wb.sheetnames:
                ws = wb.create_sheet(name)
                ws.append(cols)
                self._style(ws)
            elif wb[name].max_row <= 1 and [c.value for c in wb[name][1]] != cols:   # empty sheet, old header
                ws = wb[name]
                ws.delete_rows(1, ws.max_row)
                ws.append(cols)
                self._style(ws)
        wb._sheets.sort(key=lambda s: list(SHEETS).index(s.title) if s.title in SHEETS else 99)
        return wb

    def _merge(self, wb, sheet, rows, key, replace=False):
        ws = wb[sheet]
        header = [c.value for c in ws[1]]
        for r in rows:
            for k in r:
                if k not in header:
                    header.insert(len(header) - 1 if header and header[-1] == "timestamp" else len(header), k)
        old = [dict(zip([c.value for c in ws[1]], v)) for v in ws.iter_rows(min_row=2, values_only=True)]
        if replace:
            old = []
        index = {tuple(str(o.get(k)) for k in key): i for i, o in enumerate(old)}
        for r in rows:
            r = {k: self._cell(v) for k, v in r.items()}
            kk = tuple(str(r.get(k)) for k in key)
            if kk in index:
                old[index[kk]] = r
            else:
                index[kk] = len(old)
                old.append(r)
        ws.delete_rows(1, ws.max_row)
        ws.append(header)
        for o in old:
            ws.append([o.get(h) for h in header])
        self._style(ws)

    @staticmethod
    def _cell(v):
        if hasattr(v, "item"):          # numpy scalar
            v = v.item()
        if isinstance(v, (list, tuple, dict)):
            v = json.dumps(v, ensure_ascii=False)
        return v

    @staticmethod
    def _style(ws):
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = HEADER_FILL
            c.alignment = Alignment(vertical="center", wrap_text=True)
        ws.freeze_panes = "A2"
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
            for c in col[1:]:
                if isinstance(c.value, float):
                    c.number_format = "0.0000"

    def _save(self, wb):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.stem}.tmp.xlsx")
        wb.save(tmp)
        try:
            os.replace(tmp, self.path)   # atomic on the same volume; PermissionError if locked
        except PermissionError:
            tmp.unlink(missing_ok=True)
            raise

    def _read_pending(self) -> list[dict]:
        if not self.pending.exists():
            return []
        return [json.loads(line) for line in self.pending.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _write_pending(self, queue: list[dict]):
        self.pending.parent.mkdir(parents=True, exist_ok=True)
        self.pending.write_text("\n".join(json.dumps(q, ensure_ascii=False, default=str) for q in queue) + "\n",
                                encoding="utf-8")
