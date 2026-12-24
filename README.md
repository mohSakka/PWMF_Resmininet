# PWMF-ResMiniNet — Clean Paper-Only GOTOV Reproduction

Clean, self-contained reproduction of the GOTOV experiments (Tables 1, 3, 5, 6, 7, and 8) and exact parameter/FLOPs audit from:

> Mohammad Sakka, Osama Orabi, Yazan Alnakri, and Mohammad Reza Bahrami,  
> *"PWMF-ResMiniNet: A Novel Lightweight Deep Learning and Fusion Framework Combining Precision-Weighted Integration of Multiple CNNs for Wearable Sensor-Based Human Activity Recognition,"*  
> *IEEE Access*, vol. 13, pp. 209534–209555, 2025. DOI: `10.1109/ACCESS.2025.3642079`.

Only the paper's GOTOV tables are included (no non-paper baselines or extra fusion variants).

## Repository Contents

- `pwmf_gotov_clean.ipynb` — Cleaned, self-contained notebook with pre-populated verified outputs (11 cells, AST-validated).
- `reproduce.py` — Trains the 6 base `SimpleCNNResidual` models (Table 1, `125,056` params, 100 epochs) and evaluates the 4 Table 3 PWMF configurations (`PWMF-all`, `PWMF-all-not-b`, `PWMF-all-b`, `PWMF-2a-2w`).
- `reproduce_resmininet.py` — Implements the exact Fig. 20 lightweight `ResMiniNet` (`30,416` params/modality, 75 epochs per Table 10), performs the `FlopCounterMode` + analytical complexity audit, and evaluates Tables 5–8 (`PWMF`, `RWMF`, `FWMF`).
- `build_paper_tables.py` — Assembles Tables 1, 3, 5–8 from saved logits and independently verifies all 15 unique rows, softmax weights, FLOPs, and 20,385 test decisions via pure-Python `Counter` and scalar loops.
- `build_notebook.py` — Generates and AST-validates `pwmf_gotov_clean.ipynb`.
- `checkpoints/` — Saved paper-only weights (6 base `SimpleCNNResidual` final checkpoints + 2 balanced `ResMiniNet` epoch-75 checkpoints).
- `outputs/` — Saved logits (`predictions.npz`, `resmininet_predictions.npz`), `paper_pwmf_preds.npz`, `paper_tables.json`, `paper_tables.csv`, and `complexity_audit.json`.
- `REPORT.md` — Detailed reproduction report, bug fixes vs. original notebook, and mathematical FLOPs audit.

## Setup

```bash
pip install -r requirements.txt
```

To retrain from raw data, place the GOTOV archive at `data/GOTOV_Human_Physical_Activity_and_Energy_Expenditure_Dataset_on.zip` (or set the `GOTOV_ZIP` environment variable). Raw dataset files are not included in this repository.

## Reproducing & Verifying

Verify all 15 paper rows and FLOPs immediately from the saved logits (no GPU or raw dataset required):

```bash
python build_paper_tables.py
```

Retrain from scratch on raw GOTOV data:

```bash
python reproduce.py
python reproduce_resmininet.py
python build_paper_tables.py
python build_notebook.py
```

## Summary of Results (GOTOV, 20 Participants: 12 Train / 4 Val / 4 Test, Seed 42)

| Table | Model / Fusion | Params | Exact FLOPs @ `64×64` | Repro F1 | Paper F1 | Δ F1 |
|---|---|---:|---:|---:|---:|---:|
| Table 1 | `Ankle` | 125,056 | 151.499 M | 61.92% | 65.55% | -3.63 |
| Table 1 | `Ankle-balanced` | 125,056 | 151.499 M | **82.57%** | **77.13%** | +5.44 |
| Table 1 | `Wrist` | 125,056 | 151.499 M | 65.10% | 62.99% | +2.11 |
| Table 1 | `Wrist-balanced` | 125,056 | 151.499 M | 77.83% | 73.51% | +4.32 |
| Table 1 | `Chest` | 125,056 | 151.499 M | 45.91% | 50.96% | -5.05 |
| Table 1 | `Chest-balanced` | 125,056 | 151.499 M | 60.10% | 54.59% | +5.51 |
| Table 3 | `PWMF-all` | — | — | 86.75% | 83.39% | +3.36 |
| Table 3 | `PWMF-all-not-b` | — | — | 75.52% | 76.00% | -0.48 |
| Table 3 | `PWMF-all-b` | — | — | 87.51% | 82.38% | +5.13 |
| Table 3 / 7 | `PWMF-2a-2w` | — | — | **94.74%** | **93.08%** | +1.66 |
| Table 5 | `Ankle-ResMiniNet-b` | **30,416** | **59.247 M** | **74.80%** | **75.85%** | -1.05 |
| Table 6 | `Wrist-ResMiniNet-b` | **30,416** | **59.247 M** | **75.54%** | **71.28%** | +4.26 |
| Table 7 / 8 | `PWMF-ResMiniNet-a-w-b` | **60,832** | 118.493 M *(2×59.247 M)* | **90.11%** | **90.18%** | **-0.07** |
| Table 8 | `RWMF-ResMiniNet-a-w-b` | **60,832** | 118.493 M | 90.20% | 89.53% | +0.67 |
| Table 8 | `FWMF-ResMiniNet-a-w-b` | **60,832** | 118.493 M | 90.09% | 89.46% | +0.63 |

### Note on Parameters & FLOPs

- **Parameters match the paper exactly:** `125,056` (`SimpleCNNResidual`), `30,416` (`ResMiniNet`, **`-75.68%`**), and `60,832` (`PWMF-ResMiniNet-a-w-b`).
- **FLOPs audit:** On the paper's `8×64×64` input (Section V-E, p. 209545), exact `FlopCounterMode` (`2×MACs`) gives **`151.499 M`** (`SimpleCNNResidual`) and **`59.247 M`** (`ResMiniNet`, **`-60.89%`**, consistent with *"over 50%"* on p. 209546). Tables 5, 6, and 12 print `8.131 M` / `3.769 M`, which are incompatible with `64×64` input (Block 1 alone requires `6.554 M` FLOPs) and closely match `16×16` input (`8.270 M` / `3.705 M`). See `REPORT.md` for full layer-by-layer proof.

### Key Fixes vs. Original Draft Notebook

- Fixed `global_normalize` (train-only min/max, identical `[-1, 1]` scaling on all splits, no in-place mutation, returns transformed validation split).
- Replaced `pyts` default per-window rescaling with exact native GPU GADF (`sin(φ_i − φ_j)`) so global channels retain amplitude information.
- Fixed `us_ers` typo, per-sensor class weights and DataLoaders, `torch.no_grad()` validation, and PyTorch 2.7 `ReduceLROnPlateau` compatibility.
- Per-participant `RobustScaler` on `(x, y, z, SignalMag)` is preserved to match the paper (Section III-B).
