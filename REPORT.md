# PWMF-ResMiniNet GOTOV Reproduction — Paper Tables Only (D119b)

Clean, verified reproduction of **only the paper's GOTOV experiments** from:
> Sakka et al., *"PWMF-ResMiniNet: A Novel Lightweight Deep Learning and Fusion Framework Combining Precision-Weighted Integration of Multiple CNNs for Wearable Sensor-Based Human Activity Recognition,"* *IEEE Access* 13, 209534–209555 (2025), DOI `10.1109/ACCESS.2025.3642079`.

All non-paper additions (`equal` fusion, unbalanced `ResMiniNet`, 4-model `ResMiniNet`, `best_val`/`ep100` extras) have been stripped from the active pipeline, notebook, and tables. The original author notebook (`gotov_har_demo_ts_imaging_and_cnn_models_fusion.ipynb`, SHA-256 `e96497c725231e02aa2a572ef68624729671a549d1da3195d66d6a2569270ac6`) remains untouched.

- **Cleaned notebook (paper tables only):** [pwmf_gotov_clean.ipynb](pwmf_gotov_clean.ipynb)
- **Paper-only scripts:** [reproduce.py](reproduce.py) (Tables 1 & 3), [reproduce_resmininet.py](reproduce_resmininet.py) (Tables 5–8 & complexity), [build_paper_tables.py](build_paper_tables.py)
- **Data & verification:** [paper_tables.json](outputs/paper_tables.json), [paper_tables.csv](outputs/paper_tables.csv), [complexity_audit.json](outputs/complexity_audit.json), [paper_tables_verification.json](paper_tables_verification.json), [manifest.json](manifest.json)

---

## Setup & Fixes vs. Original Notebook

- **Dataset & split:** `data/GOTOV_Human_Physical_Activity_and_Energy_Expenditure_Dataset_on.zip` (`Activity_Measurements.zip`, 20 participants: `12 train / 4 val / 4 test`, `4,812 / 1,673 / 1,359` non-overlapping 500-sample windows, `168 / 55 / 52` mixed-label windows skipped, 16 classes, 100% label/user alignment across `ankle`, `wrist`, `chest`).
- **Environment:** Python `3.12.14`, PyTorch `2.7.1+cu128`, NVIDIA GeForce RTX 5070 Laptop GPU, NumPy `2.3.5`, SciPy `1.18.1`, scikit-learn `1.7.2`, `seed = 42`.
- **Bugs fixed:** Local ZIP loading (no `gdown`/Kaggle paths); fixed `global_normalize` (train-only min/max, `[-1, 1]` on all splits, no in-place mutation, returns transformed val); native GPU GADF (`sin(φ_i − φ_j)`, no `pyts` per-window rescaling canceling global channels); `us_ers` typo; per-sensor class weights & DataLoaders (no overwritten `y_train_tensor` or `model_chest_b`); `torch.no_grad()` validation and PyTorch 2.7 `ReduceLROnPlateau` compatibility.
- **Preserved per paper Sec. III-B / Cell 29:** Per-participant `RobustScaler` on `(x, y, z, SignalMag)` (includes val/test recordings).

---

## Table 1 — Single-Modal Base Models (`SimpleCNNResidual`, `125,056` params, 100 epochs)

| Model | Repro Acc | Repro P | Repro R | Repro Macro F1 | Paper Macro F1 | Δ F1 (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `Ankle` | 74.61% | 62.79% | 64.38% | 61.92% | 65.55% | -3.63 |
| `Ankle-balanced` | 79.99% | 83.60% | 82.66% | **82.57%** | **77.13%** | +5.44 |
| `Wrist` | 75.50% | 66.00% | 66.11% | 65.10% | 62.99% | +2.11 |
| `Wrist-balanced` | 78.00% | 77.96% | 79.41% | 77.83% | 73.51% | +4.32 |
| `Chest` | 59.23% | 45.32% | 49.69% | 45.91% | 50.96% | -5.05 |
| `Chest-balanced` | 62.18% | 60.04% | 63.38% | 60.10% | 54.59% | +5.51 |

## Table 3 — Base PWMF Configurations (Cell 87–89: softmax val precision on raw logits)

| Configuration | Repro Acc | Repro P | Repro R | Repro Macro F1 | Paper Macro F1 | Δ F1 (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `PWMF-all` (6 models) | 89.26% | 89.76% | 87.13% | 86.75% | 83.39% | +3.36 |
| `PWMF-all-not-b` (3 unbalanced) | 87.05% | 82.01% | 75.48% | 75.52% | 76.00% | -0.48 |
| `PWMF-all-b` (3 balanced) | 89.26% | 89.84% | 87.71% | 87.51% | 82.38% | +5.13 |
| **`PWMF-2a-2w` (4 ankle/wrist)** | **93.89%** | **95.12%** | **94.60%** | **94.74%** | **93.08%** | +1.66 |

---

## Parameters & FLOPs Audit (`FlopCounterMode` + Closed-Form Analytical)

| Model | Params | Input | MACs | Exact FLOPs (`2×MACs`) | Paper Printed (Tables 5, 6, 12) |
|---|---:|---|---:|---:|---:|
| `SimpleCNNResidual` (Cell 43) | **125,056** | `64×64` | 75.749 M | **151.499 M** | 8.131 M |
| `SimpleCNNResidual` (Cell 43) | **125,056** | `16×16` | 4.135 M | 8.270 M | — |
| `ResMiniNet` (Fig. 20, per modality) | **30,416** | `64×64` | 29.623 M | **59.247 M** | 3.769 M |
| `ResMiniNet` (Fig. 20, per modality) | **30,416** | `16×16` | 1.852 M | 3.705 M | — |
| `PWMF-ResMiniNet-a-w-b` (2 balanced) | **60,832** | `64×64` | 59.247 M | 118.493 M | 3.769 M (per model) |

- **Parameters match exactly:** `125,056` (`base`), `30,416` (`ResMiniNet`, **`-75.68%`**), `60,832` (`PWMF-ResMiniNet-a-w-b`).
- **FLOPs reduction @ `64×64`:** **`-60.89%`** (`151.499 M → 59.247 M`), matching *"over 50%"* (p. 209546).
- **Table 5/6/12 printed FLOPs discrepancy (`8.131 M` / `3.769 M`):** On the paper's `8×64×64` input (p. 209545: *"downsampling from 64×64 to 32×32"*), `ResMiniNet` Block 1 alone (`Conv2d(8→16, k=5, s=2, p=2)` → `32×32`) requires `3,276,800` MACs = **`6.554 M` FLOPs** before Blocks 2–3 run. At `16×16` input, `FlopCounterMode` yields `8.270 M` (`SimpleCNNResidual`) and `3.705 M` (`ResMiniNet`; `3.768 M` with pre-interpolation `1×1` proj + BN), closely matching printed Tables 5–6.

---

## Tables 5 & 6 — Lightweight `ResMiniNet` (75 epochs, Table 10) vs. Base (100 epochs)

| Table | Model | Params | Exact FLOPs @ `64×64` | Repro Macro F1 | Paper Macro F1 | Δ F1 (pp) |
|---|---|---:|---:|---:|---:|---:|
| Table 5 | `Ankle-base-b` | 125,056 | 151.499 M | 82.57% | 77.13% | +5.44 |
| Table 5 | **`Ankle-ResMiniNet-b`** | **30,416** | **59.247 M** | **74.80%** | **75.85%** | -1.05 |
| Table 6 | `Wrist-base-b` | 125,056 | 151.499 M | 77.83% | 73.51% | +4.32 |
| Table 6 | **`Wrist-ResMiniNet-b`** | **30,416** | **59.247 M** | **75.54%** | **71.28%** | +4.26 |

## Table 7 — `PWMF-2a-2w` vs. `PWMF-ResMiniNet-a-w-b`

| Model | Repro P | Repro R | Repro Macro F1 | Paper Macro F1 | Δ F1 (pp) |
|---|---:|---:|---:|---:|---:|
| `PWMF-2a-2w` (4 base models) | 95.12% | 94.60% | **94.74%** | **93.08%** | +1.66 |
| **`PWMF-ResMiniNet-a-w-b` (2 balanced)** | **90.22%** | **90.82%** | **90.11%** | **90.18%** | **-0.07** |

## Table 8 — Precision vs. Recall vs. F1 Weighting (`ResMiniNet-a-w-b`)

| Model | Repro P | Repro R | Repro Macro F1 | Paper Macro F1 | Δ F1 (pp) |
|---|---:|---:|---:|---:|---:|
| `PWMF-ResMiniNet-a-w-b` | 90.22% | 90.82% | 90.11% | 90.18% | -0.07 |
| `RWMF-ResMiniNet-a-w-b` | 90.37% | 90.96% | 90.20% | 89.53% | +0.67 |
| `FWMF-ResMiniNet-a-w-b` | 90.23% | 90.84% | 90.09% | 89.46% | +0.63 |

---

## Verification Summary (Same-Agent)

- [paper_tables_verification.json](paper_tables_verification.json): **PASS** — original notebook SHA-256 unchanged (`e96497c725231e02...`), all **15 unique paper rows / 20,385 test decisions** independently recomputed via pure-Python `Counter` & scalar loops (`max_metric_err = 1.11e-16`, `max_weight_err = 1.11e-16`), `max_flop_err = 0` vs. `FlopCounterMode`.
- Checkpoint replays: `ankle_model_b_final.pt` (`max_logit_err = 1.91e-06`, 64 windows) and `ankle_resmininet_b_ep75.pt` (`max_logit_err = 0.00e+00`, 512 windows at matching `bs=512`).
- Single seed (`42`), single 20-participant split (4 test users), same-agent review (not independent human review). Outside the active D116 manuscript.
