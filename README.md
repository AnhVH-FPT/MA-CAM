# MA-CAM: Mask-Aligned Class Activation Maps for Brain Tumor MRI

[![arXiv](https://img.shields.io/badge/arXiv-2612.16849-b31b1b.svg)](https://arxiv.org/abs/2612.16849)
[![Hugging Face Papers](https://img.shields.io/badge/%F0%9F%A4%97%20Paper-2612.16849-yellow.svg)](https://huggingface.co/papers/2612.16849)

Code for the paper

> Ha Anh Vu, *Mask-Aligned Class Activation Maps for Brain Tumor MRI: A Controlled Evaluation of Localization, Annotation Cost, and Reliability*, arXiv:2612.16849, 2026 ([arXiv](https://arxiv.org/abs/2612.16849) · [PDF](https://arxiv.org/pdf/2612.16849) · [Hugging Face](https://huggingface.co/papers/2612.16849)). Submitted to the Vietnam Journal of Computer Science.

MA-CAM is a training loss for CNN classifiers that end in global average pooling. In such a classifier the class activation map (CAM) of class *y* is exactly `W_y^T F`, so it can be trained directly: MA-CAM penalizes the share of positive true-class CAM energy that falls outside the dilated tumor mask, at two resolutions (8×8 and 16×16). Inference needs no mask and no extra pass.

The repository contains everything needed to reproduce the study on the Figshare brain tumor dataset (Cheng et al., 3,064 T1-CE slices, 233 patients):

- preprocessing, patient-wise folds and PID-root splits;
- the five baselines, MA-CAM, RRR, the Deep Ensemble and the multi-task segmentation control, all trained by one training loop;
- localization metrics (IoU@k, Pointing Game, EBPG), Grad-CAM, Grad-CAM++, Integrated Gradients, causal deletions with matched background controls and the parameter-randomization test;
- calibration, conformal prediction, selective prediction and Learn-then-Test;
- the overlap audit of two Kaggle datasets against Figshare and the external test on the leakage-free images;
- ONNX export, FP16/INT8 conversion and end-to-end CPU latency;
- the run-level and patient-level statistical tests.

> **Naming.** The method was called "H2" during development. Code, groups and paths still use `h2` (for example `src/models/h2/`, `outputs/logs/h2/`); it is the same method as MA-CAM in the paper.

## Repository layout

```
src/
  datasets/       .mat reader, folds, preprocessing, PID-root splits, augmentation, mask variants (box / shift)
  models/         CAM head, backbones, multi-task segmentation model, MA-CAM alignment loss and RRR (models/h2/)
  engine/         trainer.py: the single training loop (TrainConfig + Trainer.fit), crash-safe and resumable
  xai/            attribution methods and localization / faithfulness metrics
  uncertainty/    temperature scaling, split conformal, selective prediction, risk features
  utils/          seeding, checkpoints, metrics, progress bar, results workbook
scripts/
  data_analysis/  dataset analysis and the overlap audit of the external sets
  experiments/    training grids, inference, summaries and statistical tests (one script per study phase)
  deployment/     ONNX export, FP16 / INT8 conversion and CPU latency (run_phase4.py)
  reporting/      figure scripts (fig_style.py: one publication style for all figures)
data/processed/   fold assignments and split files shipped with the code (see below); images are not included
outputs/          created by the scripts: checkpoints/, logs/, figures/, tables/
```

Files shipped in `data/processed/`:

| File | Content |
|---|---|
| `folds_5cv.csv` | the five official patient-wise folds (`cvind.mat`) for all 3,064 slices |
| `inner_splits.csv` | train / validation / calibration roles inside each outer fold, grouped by PID root |
| `root_pid_5cv.csv` | the PID-root sensitivity folds (no PID root crosses any split) |
| `external/nickparvar_index.csv`, `external/sorour_bbox_index.csv` | first (perceptual-hash) audit of the two Kaggle sets |
| `external/ext_strict.csv` | the overlap audit of both Kaggle sets; `eligible_strict = True` marks the 373 + 159 leakage-free tumor images and the 1,565 no-tumor images |

`outputs/tables/paper/*.csv`, `outputs/logs/stats_cluster/cluster_tests.csv` and `outputs/logs/revision_vjcs/*.csv` hold the numbers reported in the paper (`TableS4_all_statistical_tests.csv` lists every run-level test). The hyperparameter selections are in `outputs/logs/h2_grid/selection.json` (MA-CAM), `outputs/logs/rrr_grid/selection.json` (RRR) and `outputs/logs/x5090_seg/seg_selection.json` (multi-task control).

## Installation

Python 3.11 or later. Install the CUDA build of PyTorch first, then the remaining packages:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

The paper's models were trained with PyTorch 2.14 / cuDNN 9.24 (RTX 4090) and PyTorch 2.14.1 / cuDNN 9.24 (RTX 5090), in bfloat16 with deterministic kernels.

## Data

The images are not redistributed. Download them into `data/raw/`:

| Dataset | Source | Expected location |
|---|---|---|
| Figshare brain tumor dataset (Cheng et al.) | <https://doi.org/10.6084/m9.figshare.1512427> | `data/raw/figshare_1512427/` (the four `brainTumorDataPublic_*.zip` files and `cvind.mat`) |
| Brain Tumor MRI Dataset (Nickparvar), external test only | <https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset> | `data/raw/kaggle_nickparvar/{Training,Testing}/<class>/*.jpg` |
| MRI for Brain Tumor with Bounding Boxes (Sorour), external test only | <https://www.kaggle.com/datasets/ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes> | `data/raw/kaggle_sorour_bbox/{Train,Val}/<Class>/{images,labels}/` |

Never train on the two Kaggle sets: most of their tumor images are flipped or augmented copies of Figshare slices. Use only the rows with `eligible_strict = True` in `ext_strict.csv`.

## Reproducing the study

Run every command from the repository root. Every training script is resumable: if a run crashes, the same command continues from the last epoch and skips finished runs. Long jobs print one progress line per run with the elapsed time and an ETA.

**1. Data preparation**

```bash
python -m src.datasets.prepare_folds        # unzip the .mat files, write data/processed/folds_5cv.csv
python -m src.datasets.preprocess_h2        # per-slice normalization, head crop, 256 x 256 cache (h2_256.npz)
python -m src.datasets.splits_h2            # inner train/val/cal splits and PID-root folds
python scripts/data_analysis/analyze_dataset.py          # dataset statistics, intensity shortcut
python scripts/experiments/sanity_resume.py              # crash/resume test of the trainer (must report 0 difference)
```

**2. Backbones, MA-CAM and comparators (paper Secs. 4.1-4.2; one GPU for all paired runs)**

```bash
python scripts/experiments/run_phase2a.py --stages baselines ensemble phase1_rest
python scripts/experiments/run_phase2a.py --stages grid rrr_grid main      # lambda/r selection, then 5 folds x 3 seeds
python scripts/experiments/summarize_baselines.py
python scripts/experiments/summarize_phase2a.py
```

**3. Explanation methods, faithfulness and uncertainty (Secs. 4.2, 4.4 and 4.9; inference only)**

```bash
python scripts/experiments/run_phase2b_xai.py
python scripts/experiments/run_phase2c_uncertainty.py
python scripts/experiments/run_risk_control.py           # Learn-then-Test
python scripts/experiments/summarize_phase2.py
```

**4. Ablations and PID-root folds (Sec. 4.3)**

```bash
python -u scripts/experiments/run_phase3.py              # reproducibility gate first, then A0, A2 and variants
python -u scripts/experiments/run_phase3_inference.py
python scripts/experiments/summarize_phase3.py
python scripts/experiments/stats_phase3_patient.py       # McNemar per seed, patient bootstrap, non-inferiority
```

`run_phase3.py` first retrains one Baseline and one MA-CAM run and compares their logits with the earlier runs; it stops if they differ. On a different GPU or software stack, retrain all paired arms on the same machine instead of reusing earlier runs.

**5. External test and overlap audit (Sec. 4.8)**

```bash
python -u scripts/data_analysis/audit_external_datasets.py   # perceptual-hash audit -> *_index.csv
python -u scripts/experiments/run_phase3b_external.py --prepare   # preprocess the external images -> ext_256.npz
python scripts/data_analysis/audit_external_strict.py         # flip-aware NCC audit -> ext_strict.csv
python -u scripts/experiments/run_phase3b_external.py --infer
python -u scripts/experiments/run_phase3b_strict_xai.py
python scripts/experiments/summarize_phase3b.py
```

**6. Extended experiments E1-E9 (Secs. 4.5-4.6; run on one GPU, compared only within that GPU)**

```bash
python -u scripts/experiments/run_x5090.py --stages e1a seggrid seg mask resnet e1b box shift lowmask   # E1-E8
H2_SIZE=512 python -m src.datasets.preprocess_h2                     # 512 x 512 cache for E9
H2_SIZE=512 python -u scripts/experiments/run_x5090.py --stages e9
python -u scripts/experiments/run_x5090_eval.py                      # Grad-CAM, Grad-CAM++, IG, external set
python scripts/experiments/summarize_x5090.py
```

**7. Patient-level re-analysis (Sec. 4.7)**

```bash
python -u scripts/experiments/run_slice_cam.py
H2_SIZE=512 python -u scripts/experiments/run_slice_cam.py --e9
python scripts/experiments/stats_cluster.py              # -> outputs/logs/stats_cluster/cluster_tests.csv
```

**7b. Reference maps, box targets, non-inferiority sensitivity, equivalence and external detail (Table 4 and Secs. 3.7, 3.8, 4.3, 4.5 and 4.8; post hoc, no training; the complete tables are the CSV files in `outputs/logs/revision_vjcs/`)**

```bash
python scripts/experiments/stats_cluster.py              # run first: adds the 90 % intervals used by the TOST
python -u scripts/experiments/revision_vjcs_analyses.py  # -> outputs/logs/revision_vjcs/*.csv
python scripts/reporting/make_phase2a_figures.py         # Figs. 4 and 5: CAM examples, twelve random slices (GPU + checkpoints)
python scripts/reporting/make_revision_figures.py        # Fig. 3: reference maps and deletion regions (GPU + checkpoints)
```

**7c. Predicted-class and contrastive maps, deletions without dilation (A2) and cross-fitted abstention (Secs. 4.2, 4.4 and 4.9; post hoc, no training; complete tables in `outputs/logs/revision_vjcs/`)**

```bash
python -u scripts/experiments/revision_vjcs_p1.py predcam rim_a2   # GPU inference on the stored checkpoints
python -u scripts/experiments/revision_vjcs_p1.py abstain          # CPU, reads outputs/logs/uncertainty/
```

**8. CPU deployment (Sec. 4.9; CPU only, machine idle and on AC power)**

```bash
python -u scripts/deployment/run_phase4.py --all         # INT8 recipe, ONNX export, fidelity, latency
python scripts/deployment/run_phase4.py --summarize
```

**Figures.** The `scripts/reporting/make_*_figures.py` scripts draw the figures from the logs above.

## Notes on reproducibility

- Exact results depend on the GPU and software stack. With the same code and seeds, an RTX 4090 and an RTX 5090 gave different single-run results (fold-1, seed-0 Macro-F1 changed by +0.75 and +4.73 points). For this reason, the paper compares runs only within one GPU and reports each GPU in separate tables.
- `lambda = 0.3` and `r = 30 px` were selected once, on fold 1 and seed 0 (`outputs/logs/h2_grid/selection.json`), and then frozen for all folds, seeds and backbones.
- The tumor mask is never an input at inference. It is used only in the alignment loss, only for training patients, and for evaluation.
- Script docstrings refer to the internal planning documents of the study (analysis plan and amendments, `reports/*.docx`). These documents are not part of this repository; the paper describes what each of them fixed.
- `src/utils/excel_logger.py` collects run results in `outputs/H2_master_results.xlsx`. Close the workbook while a grid is running; rows that cannot be written are queued in `outputs/logs/excel_pending.jsonl`.

## Citation

If you use this code, please cite the paper (the journal reference will be added after publication):

```bibtex
@misc{vu2026macam,
  author        = {Vu, Ha Anh},
  title         = {Mask-Aligned Class Activation Maps for Brain Tumor {MRI}: A Controlled Evaluation of Localization, Annotation Cost, and Reliability},
  year          = {2026},
  eprint        = {2612.16849},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.16849}
}
```

Please also cite the dataset: J. Cheng et al., "Enhanced performance of brain tumor classification via tumor region augmentation and partition," *PLoS ONE* 10(10): e0140381, 2015.
