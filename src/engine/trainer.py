"""
trainer.py - one crash-safe training run (backbone x protocol x outer fold x seed) with the common
recipe of the H2 plan (section 5.3). Every model in the study is trained by this file.

Recipe: ImageNet weights, grey slice repeated to 3 channels; AdamW lr 3e-4, weight decay 1e-4 (none on
biases / norm parameters); 3 warm-up epochs (linear, per step) then cosine decay over <= 60 epochs;
early stopping on validation Macro-F1 with patience 10 (ties broken by lower validation loss);
batch 32; AMP with bfloat16 autocast (default; same exponent range as float32, so no loss scaling -
the GradScaler is kept, disabled, and is active only with amp_dtype='float16'. On the RTX 4060 Laptop
float16 + channels_last was ~5x slower than bfloat16); label smoothing 0.05; class- and patient-balanced
sampling; anatomical GPU augmentation (src/datasets/augment.py).

Crash safety (src/utils/checkpoint_manager.py):
  * the run is registered in outputs/logs/run_registry.csv (PENDING -> RUNNING -> COMPLETED);
  * after EVERY epoch last_checkpoint.pt stores model / optimizer / scheduler / scaler / sampler
    states, best metric, patience counter, history and all RNG states; best_model.pt is written
    whenever validation Macro-F1 improves;
  * fit() on a COMPLETED run returns the saved result without training; on a RUNNING run it restores
    last_checkpoint.pt and continues with the next epoch. With deterministic=True the resumed run is
    bit-identical to an uninterrupted one (verified by scripts/experiments/sanity_resume.py).

Training objectives (cfg.method; src/models/h2/align_loss.py):
  "ce"   cross-entropy only (baselines)
  "h2"   CE + lambda_t * L_align on the true-class CAM at 8x8 and 16x16 (H2Model, mask dilated by r px)
  "rrr"  CE + lambda_t * input-gradient penalty outside the dilated mask (Right for the Right Reasons)
  "seg"  CE + lambda_t * (BCE + Dice) of an auxiliary segmentation decoder (multi-task control, amendment 02c E3;
         src/models/baselines/seg_multitask.py)
  mask_fraction < 1 (h2 only, amendment 02c E2): tumorMask is "available" for a fixed random subset of the
  training PATIENTS only (nested across fractions for a given fold and seed, drawn with its own generator so the
  training RNG stream is unchanged); L_align is averaged over the slices of those patients in each batch.
  lambda_t ramps linearly from 0 to lam over lam_warmup_epochs. After training, the true-class CAM of the
  best model is scored against tumorMask on val / cal / test (src/xai/metrics/localization.py).

Outputs (out_root defaults to <project>/outputs):
  checkpoints/<group>/<backbone>/<protocol>_f<k>_s<seed>/{last_checkpoint.pt, best_model.pt}
  logs/<group>/<backbone>/<protocol>_f<k>_s<seed>/result.json  config, history, metrics (val / cal / test)
  logs/<group>/<backbone>/<protocol>_f<k>_s<seed>/preds.npz    logits, labels, slice_id, pid of val / cal / test
                                                               (reused by calibration / abstention, no re-inference)
"""
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.datasets.augment import augment
from src.datasets.h2_data import BalancedSampler, H2Data
from src.models.baselines.backbones import build_model
from src.models.baselines.seg_multitask import SegMultiTask, seg_dice, seg_loss
from src.models.h2.align_loss import dilate, double_differentiable, h2_align_loss, ramp, rrr_penalty
from src.models.h2.h2_model import H2Model
from src.utils.checkpoint_manager import (COMPLETED, RUNNING, CheckpointManager, RunRegistry, atomic_savez,
                                          atomic_write_text, capture_rng, now, restore_rng)
from src.utils.metrics import evaluate
from src.utils.progress import epoch_line
from src.utils.seed import set_seed
from src.xai.metrics.localization import evaluate_localization

ROOT = Path(__file__).resolve().parents[2]


class SimulatedCrash(RuntimeError):
    """Raised on purpose by crash_after_epoch (tests only)."""


@dataclass
class TrainConfig:
    backbone: str
    fold: int
    seed: int
    protocol: str = "main"            # "main" = cvind folds, "root" = PID-root folds
    group: str = "baselines"
    epochs: int = 60
    warmup_epochs: int = 3
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    patience: int = 10
    label_smoothing: float = 0.05
    dropout: float = 0.2
    balanced_sampler: bool = True
    augment: bool = True
    amp: bool = True
    amp_dtype: str = "bfloat16"     # "bfloat16" (default) or "float16" (+ GradScaler)
    pretrained: bool = True
    deterministic: bool = False
    keep_last_checkpoint: bool = False
    out_root: str = str(ROOT / "outputs")
    crash_after_epoch: int | None = None   # tests only: raise SimulatedCrash after saving this epoch
    method: str = "ce"                # "ce" (baseline) | "h2" (CAM alignment) | "rrr" (input-gradient control)
    lam: float = 0.0                  # weight of L_align (h2) or of the RRR penalty (rrr)
    radius: int = 0                   # dilation radius of tumorMask in pixels of the 256 x 256 input
    lam_warmup_epochs: int = 5        # lambda ramps linearly from 0 over these epochs
    variant: str = ""                 # appended to the run tag (grid-search configurations)
    head: str = "cam"                 # "cam" (shared linear CAM head) | "orig" (torchvision head, ablation A0)
    cam_levels: str = "8+16"          # H2 alignment on both CAM depths | "8" (ablation: main 8x8 CAM only)
    mask_fraction: float = 1.0        # share of training patients whose tumorMask is used (h2 only; 02c E2)
    mask_kind: str = "tumor"          # training alignment target: "tumor" | "box" | "shift" (h2 only; 02d E6/E7)

    @property
    def tag(self) -> str:
        return f"{self.protocol}_f{self.fold}_s{self.seed}" + (f"_{self.variant}" if self.variant else "")

    @property
    def run_id(self) -> str:
        return f"{self.group}/{self.backbone}/{self.tag}"

    @property
    def run_dir(self) -> Path:
        return Path(self.out_root) / "checkpoints" / self.group / self.backbone / self.tag

    @property
    def log_dir(self) -> Path:
        return Path(self.out_root) / "logs" / self.group / self.backbone / self.tag

    @property
    def log_path(self) -> Path:
        return self.log_dir / "result.json"

    @property
    def preds_path(self) -> Path:
        return self.log_dir / "preds.npz"

    @property
    def registry_path(self) -> Path:
        return Path(self.out_root) / "logs" / "run_registry.csv"


def param_groups(model, weight_decay):
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def warmup_cosine(warmup_steps: int, total_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))
    return f


class Trainer:
    def __init__(self, cfg: TrainConfig, data: H2Data | None = None):
        self.cfg = cfg
        self.data = data if data is not None else H2Data(cfg.protocol)
        assert self.data.protocol == cfg.protocol, "data protocol differs from config"
        self.registry = RunRegistry(cfg.registry_path)
        self.ckpt = CheckpointManager(cfg.run_dir)
        self.dev = self.data.device
        self.amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.amp_dtype]

    # ------------------------------------------------------------------ helpers
    @torch.no_grad()
    def predict(self, model, idx, batch_size: int = 128) -> np.ndarray:
        model.eval()
        out = []
        for s in range(0, len(idx), batch_size):
            x, *_ = self.data.batch(idx[s:s + batch_size])
            with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.cfg.amp):
                out.append(model(x.contiguous(memory_format=torch.channels_last)).float())
        return torch.cat(out).cpu().numpy()

    def _log(self, msg):
        print(f"  [{self.cfg.run_id}] {msg}", flush=True)

    def _mask_availability(self, train_idx) -> torch.Tensor:
        """Bool [n_slices] on the device: True for the slices of the training patients whose mask is used.
        Patients are drawn from a generator seeded by (fold, seed) only, so the subsets are nested across
        mask fractions and independent of the training RNG."""
        cfg, data = self.cfg, self.data
        pids = np.unique(data.pid[train_idx])
        order = np.random.default_rng([20261121, cfg.fold, cfg.seed]).permutation(len(pids))
        keep = set(pids[order[:max(1, math.ceil(cfg.mask_fraction * len(pids)))]])
        sel = np.isin(data.pid, list(keep)) & np.isin(np.arange(len(data.pid)), train_idx)
        self.mask_patients = (len(keep), len(pids))
        return torch.as_tensor(sel, device=self.dev)

    # ------------------------------------------------------------------ main entry
    def fit(self, verbose: bool = True) -> dict:
        cfg, data, reg = self.cfg, self.data, self.registry
        reg.register(cfg.run_id, group=cfg.group, backbone=cfg.backbone, protocol=cfg.protocol, fold=cfg.fold,
                     seed=cfg.seed, run_dir=str(cfg.run_dir))
        if reg.status(cfg.run_id) == COMPLETED and cfg.log_path.exists() and cfg.preds_path.exists():
            self._log("COMPLETED earlier - skipped")
            return json.loads(cfg.log_path.read_text(encoding="utf-8"))

        set_seed(cfg.seed, cfg.deterministic)
        idx = {r: data.indices(cfg.fold, r) for r in ("train", "val", "cal", "test")}
        if cfg.method not in ("ce", "h2", "rrr", "seg"):
            raise ValueError(f"unknown method {cfg.method!r}")
        if cfg.mask_fraction < 1.0 and cfg.method != "h2":
            raise ValueError("mask_fraction < 1 is only defined for method='h2'")
        avail = self._mask_availability(idx["train"]) if cfg.mask_fraction < 1.0 else None
        alt = None
        if cfg.mask_kind != "tumor":
            if cfg.method != "h2":
                raise ValueError("mask_kind other than 'tumor' is only defined for method='h2'")
            cache = data.__dict__.setdefault("_alt_masks", {})
            if cfg.mask_kind not in cache:
                from src.datasets.mask_variants import build
                cache[cfg.mask_kind] = build(data, cfg.mask_kind)
            alt, self.mask_variant_stats = cache[cfg.mask_kind]
        if cfg.head != "cam" and cfg.method != "ce":
            raise ValueError("head='orig' is only defined for method='ce' (ablation A0)")
        if cfg.method == "h2":
            model = H2Model(cfg.backbone, dropout=cfg.dropout, pretrained=cfg.pretrained)
        elif cfg.method == "seg":
            model = SegMultiTask(cfg.backbone, dropout=cfg.dropout, pretrained=cfg.pretrained)
        else:
            model = build_model(cfg.backbone, dropout=cfg.dropout, pretrained=cfg.pretrained, head=cfg.head)
        if cfg.method == "rrr":
            model = double_differentiable(model)
        model = model.to(self.dev).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr)
        sampler = BalancedSampler(idx["train"], data.labels_np, data.pid, seed=cfg.seed,
                                  balanced=cfg.balanced_sampler)
        steps = sampler.steps_per_epoch(cfg.batch_size)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(cfg.warmup_epochs * steps, cfg.epochs * steps))
        scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and cfg.amp_dtype == "float16")
        st = {"epoch": 0, "best_metric": -1.0, "best_val_loss": float("inf"), "best_epoch": 0,
              "patience_counter": 0, "stopped": False, "history": [], "train_seconds": 0.0, "resume_events": []}

        last = self.ckpt.load_last()
        if last is not None:
            model.load_state_dict(last["model_state"])
            opt.load_state_dict(last["optimizer_state"])
            sched.load_state_dict(last["scheduler_state"])
            scaler.load_state_dict(last["scaler_state"])
            sampler.load_state_dict(last["sampler_state"])
            st = last["train_state"]
            st["resume_events"].append({"from_epoch": st["epoch"], "at": now()})
            restore_rng(last["rng_state"])            # last: nothing may draw random numbers after this
            self._log(f"resumed from last_checkpoint.pt (epoch {st['epoch']} done, "
                      f"best F1 {st['best_metric']:.4f} @ {st['best_epoch']}, patience {st['patience_counter']})")
        reg.update(cfg.run_id, status=RUNNING, **({"started_at": now()} if last is None else {}))

        labels = data.labels_np
        t_run = time.time() - st["train_seconds"]
        for ep in range(st["epoch"] + 1, cfg.epochs + 1):
            if st["stopped"]:
                break
            t0 = time.time()
            model.train()
            loss_sum, n, reg_sum = 0.0, 0, 0.0
            for i, b in enumerate(sampler.epoch(cfg.batch_size)):
                x, y, t, _ = data.batch(b)
                if alt is not None:                # 02d: replace the alignment target (evaluation keeps tumorMask)
                    t = alt[torch.as_tensor(b, device=self.dev)].unsqueeze(1)
                if cfg.augment:
                    x, t, _ = augment(x, t)        # same warp for the mask; no extra random numbers drawn
                lam_t = ramp(cfg.lam, (ep - 1) * steps + i, cfg.lam_warmup_epochs * steps)
                if cfg.method == "rrr":
                    x = x.requires_grad_(True)
                with torch.autocast("cuda", dtype=self.amp_dtype, enabled=cfg.amp):
                    out = model(x.contiguous(memory_format=torch.channels_last), **(
                        {"return_maps": True} if cfg.method in ("h2", "seg") else {}))
                if cfg.method == "h2":
                    logits, aux_logits, f8, f16 = out
                    loss = (F.cross_entropy(logits.float(), y, label_smoothing=cfg.label_smoothing)
                            + F.cross_entropy(aux_logits.float(), y, label_smoothing=cfg.label_smoothing))
                    w = None if avail is None else avail[torch.as_tensor(b, device=self.dev)]
                    if cfg.lam > 0 and (w is None or bool(w.any())):
                        reg_loss = h2_align_loss(*model.cams(f8, f16, y), dilate(t, cfg.radius), levels=cfg.cam_levels,
                                                 weight=w)
                        loss = loss + lam_t * reg_loss
                        reg_sum += reg_loss.item() * len(b)
                elif cfg.method == "seg":
                    logits, seg_logits = out
                    loss = F.cross_entropy(logits.float(), y, label_smoothing=cfg.label_smoothing)
                    if cfg.lam > 0:
                        reg_loss = seg_loss(seg_logits, t)
                        loss = loss + lam_t * reg_loss
                        reg_sum += reg_loss.item() * len(b)
                else:
                    logits = out
                    loss = F.cross_entropy(logits.float(), y, label_smoothing=cfg.label_smoothing)
                    if cfg.method == "rrr" and cfg.lam > 0:
                        reg_loss = rrr_penalty(logits, x, dilate(t, cfg.radius))
                        loss = loss + lam_t * reg_loss
                        reg_sum += reg_loss.item() * len(b)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                loss_sum += loss.item() * len(b)
                n += len(b)

            val_logits = self.predict(model, idx["val"])
            yv = labels[idx["val"]]
            vloss = float(F.cross_entropy(torch.from_numpy(val_logits), torch.from_numpy(yv)).item())
            vm = evaluate(val_logits, yv, data.pid[idx["val"]])
            f1 = vm["slice_macro_f1"]
            improved = f1 > st["best_metric"] or (f1 == st["best_metric"] and vloss < st["best_val_loss"])
            if improved:
                st.update(best_metric=f1, best_val_loss=vloss, best_epoch=ep, patience_counter=0)
                self.ckpt.save_best(model.state_dict(), {"epoch": ep, "val_macro_f1": f1, "config": asdict(cfg)})
            else:
                st["patience_counter"] += 1
            sec = time.time() - t0
            st["train_seconds"] += sec
            st["history"].append({"epoch": ep, "train_loss": loss_sum / max(n, 1), "train_reg": reg_sum / max(n, 1),
                                  "val_loss": vloss,
                                  "val_macro_f1": f1, "val_acc": vm["slice_acc"],
                                  "lr": opt.param_groups[0]["lr"], "seconds": sec})
            st["epoch"] = ep
            st["stopped"] = st["patience_counter"] >= cfg.patience
            self.ckpt.save_last({"epoch": ep, "model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                                 "scheduler_state": sched.state_dict(), "scaler_state": scaler.state_dict(),
                                 "sampler_state": sampler.state_dict(), "best_metric": st["best_metric"],
                                 "patience_counter": st["patience_counter"], "train_state": st,
                                 "rng_state": capture_rng(), "config": asdict(cfg)})
            reg.update(cfg.run_id, epoch=ep, best_epoch=st["best_epoch"], best_val_macro_f1=f"{st['best_metric']:.6f}")
            if verbose:
                self._log(f"ep {ep:2d}  loss {loss_sum / max(n, 1):.4f}  val_loss {vloss:.4f}  val_F1 {f1:.4f}  "
                          f"{sec:.1f}s{'  *best' if improved else ''}")
            epoch_line(cfg.run_id, ep, cfg.epochs, t_run)
            if cfg.crash_after_epoch == ep:
                raise SimulatedCrash(f"simulated crash after epoch {ep}")
            if st["stopped"]:
                self._log(f"early stop at epoch {ep} (best {st['best_epoch']})")
                break

        return self._finish(model, idx, st)

    def _finish(self, model, idx, st) -> dict:
        cfg, data = self.cfg, self.data
        model.load_state_dict(self.ckpt.load_best()["model_state"])
        result = {"run_id": cfg.run_id, "config": asdict(cfg), "best_epoch": st["best_epoch"],
                  "epochs_run": st["epoch"], "train_minutes": st["train_seconds"] / 60,
                  "resume_events": st["resume_events"], "history": st["history"], "metrics": {}}
        if hasattr(self, "mask_variant_stats"):
            result["mask_variant_stats"] = self.mask_variant_stats
        if hasattr(self, "mask_patients"):
            result["mask_patients_used_total"] = list(self.mask_patients)
        preds = {}
        for role in ("val", "cal", "test"):
            lg = self.predict(model, idx[role])
            y = data.labels_np[idx[role]]
            result["metrics"][role] = evaluate(lg, y, data.pid[idx[role]])
            if data.tumor is not None:
                result["metrics"][role].update(evaluate_localization(model, data, idx[role], self.amp_dtype))
                if cfg.method == "seg":
                    result["metrics"][role]["seg_dice"] = seg_dice(model, data, idx[role], self.amp_dtype)
            preds.update({f"{role}_logits": lg.astype(np.float32), f"{role}_y": y.astype(np.int8),
                          f"{role}_slice_id": data.slice_id[idx[role]].astype(np.int32),
                          f"{role}_pid": data.pid[idx[role]].astype(str)})
        atomic_savez(cfg.preds_path, **preds)
        atomic_write_text(json.dumps(result, indent=1), cfg.log_path)
        self.registry.update(cfg.run_id, status=COMPLETED, finished_at=now())
        if not cfg.keep_last_checkpoint:
            self.ckpt.remove_last()
        m = result["metrics"]["test"]
        self._log(f"COMPLETED  best ep {st['best_epoch']}/{st['epoch']}  test acc {m['slice_acc']:.4f}  "
                  f"F1 {m['slice_macro_f1']:.4f}  AUC {m['slice_auc']:.4f}  ECE {m['slice_ece']:.4f}  "
                  f"patient acc {m['patient_acc']:.4f}" + (f"  IoU {m['xai_iou']:.3f}  EBPG {m['xai_ebpg']:.3f}"
                                                            if "xai_iou" in m else ""))
        return result


def excel_row(result: dict) -> dict:
    """Flatten a finished run into one row of the Baselines / H2_Main sheets."""
    c, m = result["config"], result["metrics"]
    row = {"run_id": result["run_id"], "backbone": c["backbone"], "protocol": c["protocol"], "fold": c["fold"],
           "seed": c["seed"], "method": c.get("method", "ce"), "lambda": c.get("lam", 0.0),
           "radius_px": c.get("radius", 0), "best_epoch": result["best_epoch"], "epochs_run": result["epochs_run"],
           "train_minutes": round(result["train_minutes"], 2), "val_slice_macro_f1": m["val"]["slice_macro_f1"]}
    row.update({f"test_{k}": v for k, v in m["test"].items()})
    return row
