"""Clean reproduction of the supplied PWMF-ResMiniNet GOTOV notebook (D119).

Original notebook (preserved untouched):
    gotov_har_demo_ts_imaging_and_cnn_models_fusion.ipynb
    SHA-256: e96497c725231e02aa2a572ef68624729671a549d1da3195d66d6a2569270ac6

Scope (owner-confirmed):
    - GOTOV 20-participant split (12 train / 4 val / 4 test) from Cell 35.
    - Keep per-participant RobustScaler on (x, y, z, SignalMag) as in Cell 29.
    - Fix global_normalize (train-only min/max, [-1, 1] on all splits, no mutation,
      return transformed val) and native GADF (no per-window rescaling on global channels).
    - Fix Cell 33 typo (us_ers -> users), Cell 40/54-56 class_weights/loader/variable bugs,
      and Cell 45 validation loop / no_grad / PyTorch 2.7 ReduceLROnPlateau compatibility.
    - Train 6 SimpleCNNResidual base models (Table 1: ankle/wrist/chest x unbalanced/balanced, 100 epochs).
    - Evaluate ONLY the 4 Table 3 PWMF configurations (PWMF-all, PWMF-all-not-b, PWMF-all-b, PWMF-2a-2w).
    - Save immutable checkpoints, logits, predictions, weights, histories, and summaries.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import io
import json
import math
import os
import platform
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import log_softmax, softmax
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder, RobustScaler
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Constants & provenance
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT
CKPT_DIR = OUT_DIR / "checkpoints"
RESULTS_DIR = OUT_DIR / "outputs"

ZIP_PATH = Path(os.environ.get("GOTOV_ZIP", REPO_ROOT / "data" / "GOTOV_Human_Physical_Activity_and_Energy_Expenditure_Dataset_on.zip"))
ORIG_NB_PATH = REPO_ROOT / "gotov_har_demo_ts_imaging_and_cnn_models_fusion.ipynb"
EXPECTED_ORIG_NB_SHA256 = "e96497c725231e02aa2a572ef68624729671a549d1da3195d66d6a2569270ac6"

SEED = 42
SENSORS = ["ankle", "wrist", "chest"]
TRAIN_USERS = [
    "GOTOV06", "GOTOV16", "GOTOV17", "GOTOV18", "GOTOV20", "GOTOV24",
    "GOTOV26", "GOTOV27", "GOTOV09", "GOTOV10", "GOTOV11", "GOTOV14",
]
VAL_USERS = ["GOTOV05", "GOTOV07", "GOTOV15", "GOTOV21"]
TEST_USERS = ["GOTOV08", "GOTOV13", "GOTOV22", "GOTOV36"]
EXPECTED_WINDOW_COUNTS = {"train": (4812, 168), "val": (1673, 55), "test": (1359, 52)}

WINDOW_SIZE = 500
IMG_SIZE = 64
EPOCHS = 100
LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
SCHED_PATIENCE = 5
SCHED_FACTOR = 0.1
SCHED_MIN_LR = 1e-4
BATCH_SIZES = {"ankle": 512, "wrist": 512, "chest": 256}
GADF_BATCH_SIZE = 64

# Exact paper Table 3 PWMF configurations only (no non-paper baselines)
ENSEMBLES = {
    "PWMF-all": [
        "ankle_model", "ankle_model_b",
        "wrist_model", "wrist_model_b",
        "chest_model", "chest_model_b",
    ],
    "PWMF-all-not-b": ["ankle_model", "wrist_model", "chest_model"],
    "PWMF-all-b": ["ankle_model_b", "wrist_model_b", "chest_model_b"],
    "PWMF-2a-2w": ["ankle_model", "ankle_model_b", "wrist_model", "wrist_model_b"],
}

MODEL_SPECS = [
    ("ankle_model", "ankle", False),
    ("ankle_model_b", "ankle", True),
    ("wrist_model", "wrist", False),
    ("wrist_model_b", "wrist", True),
    ("chest_model", "chest", False),
    ("chest_model_b", "chest", True),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Data loading, per-participant RobustScaler, fixed global_normalize, GADF
# ---------------------------------------------------------------------------
def load_activity_zip_bytes(zip_path: Path) -> bytes:
    with zipfile.ZipFile(zip_path, "r") as oz:
        return oz.read("Activity_Measurements.zip")


def parse_user_sensor_csv(iz: zipfile.ZipFile, user: str, sensor: str) -> tuple[np.ndarray, np.ndarray]:
    """Read one GENEActiv CSV from inner zip, drop NA/non-finite rows, apply per-user RobustScaler."""
    inner_path = f"Activity_Measurements/{user}/{user}-GENEActiv-{sensor}.csv"
    xyz_rows: list[tuple[float, float, float]] = []
    labels: list[str] = []
    with iz.open(inner_path, "r") as raw_f:
        reader = csv.reader(io.TextIOWrapper(raw_f, encoding="utf-8"))
        next(reader, None)  # header
        for row in reader:
            if len(row) < 6:
                continue
            sx, sy, sz, lbl = row[2], row[3], row[4], row[5]
            if not sx or not sy or not sz or not lbl or lbl == "NA" or sx == "NA" or sy == "NA" or sz == "NA":
                continue
            try:
                fx, fy, fz = float(sx), float(sy), float(sz)
            except ValueError:
                continue
            if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
                continue
            xyz_rows.append((fx, fy, fz))
            labels.append(lbl)

    xyz = np.asarray(xyz_rows, dtype=np.float64)
    mag = np.linalg.norm(xyz, axis=1, keepdims=True)
    feats = np.concatenate([xyz, mag], axis=1)  # (T, 4): x, y, z, SignalMag
    scaler = RobustScaler()
    feats_scaled = scaler.fit_transform(feats).astype(np.float32)
    return feats_scaled, np.asarray(labels, dtype=object)


def load_sensor_splits(iz: zipfile.ZipFile, sensor: str) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    """Load train/val/test user arrays with per-participant RobustScaler (Cell 29 policy)."""
    splits_feats: dict[str, dict[str, np.ndarray]] = {"train": {}, "val": {}, "test": {}}
    splits_labels: dict[str, dict[str, np.ndarray]] = {"train": {}, "val": {}, "test": {}}
    for split_name, users in [("train", TRAIN_USERS), ("val", VAL_USERS), ("test", TEST_USERS)]:
        for user in users:
            feats, labels = parse_user_sensor_csv(iz, user, sensor)
            splits_feats[split_name][user] = feats
            splits_labels[split_name][user] = labels
    return splits_feats, splits_labels


def global_normalize(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    test_data: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Fixed global normalization: fit min/max on training users only, scale all splits to [-1, 1].

    Fixes Cell 31 bugs:
      - No in-place mutation of inputs.
      - Identical [-1, 1] formula on train, val, and test (original scaled val/test to [0, 1]).
      - Returns transformed validation data (original returned untransformed val_data).
    """
    train_concat = np.concatenate([train_data[u] for u in train_data], axis=0)
    mn = train_concat.min(axis=0).astype(np.float32)
    mx = train_concat.max(axis=0).astype(np.float32)
    denom = np.maximum(mx - mn, np.float32(1e-12))

    def _transform_dict(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for u, arr in d.items():
            scaled = 2.0 * (arr.astype(np.float32, copy=True) - mn) / denom - 1.0
            out[u] = np.clip(scaled, -1.0, 1.0).astype(np.float32)
        return out

    return _transform_dict(train_data), _transform_dict(val_data), _transform_dict(test_data), mn, mx


def build_raw_windows(
    local_users_data: dict[str, np.ndarray],
    global_users_data: dict[str, np.ndarray],
    users_labels: dict[str, np.ndarray],
    user_order: list[str],
    window_size: int = WINDOW_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Slice non-overlapping homogeneous windows and assemble 8 channels: 4 local + 4 global in [-1, 1]."""
    win_list: list[np.ndarray] = []
    lbl_list: list[str] = []
    usr_list: list[str] = []
    num_missed = 0

    for user in user_order:
        loc_arr = local_users_data[user]
        glb_arr = global_users_data[user]
        labels = users_labels[user]
        n_rows = loc_arr.shape[0]
        start = 0
        while start + window_size <= n_rows:
            w_labels = labels[start : start + window_size]
            first_lbl = w_labels[0]
            if bool(np.all(w_labels == first_lbl)):
                w_loc = loc_arr[start : start + window_size].T  # (4, 500)
                w_mn = w_loc.min(axis=1, keepdims=True)
                w_mx = w_loc.max(axis=1, keepdims=True)
                w_denom = w_mx - w_mn
                w_loc_scaled = np.where(
                    w_denom > 1e-12,
                    2.0 * (w_loc - w_mn) / np.maximum(w_denom, 1e-12) - 1.0,
                    0.0,
                ).astype(np.float32)
                w_loc_scaled = np.clip(w_loc_scaled, -1.0, 1.0)
                w_glb = glb_arr[start : start + window_size].T.astype(np.float32)  # already [-1, 1]
                win_list.append(np.concatenate([w_loc_scaled, w_glb], axis=0))  # (8, 500)
                lbl_list.append(str(first_lbl))
                usr_list.append(user)
            else:
                num_missed += 1
            start += window_size

    raw_windows = np.stack(win_list, axis=0).astype(np.float32)  # (N, 8, 500)
    return raw_windows, np.asarray(lbl_list, dtype=object), np.asarray(usr_list, dtype=object), num_missed


def compute_gadf_images_batched(
    raw_windows: np.ndarray,
    device: torch.device,
    img_size: int = IMG_SIZE,
    batch_size: int = GADF_BATCH_SIZE,
) -> np.ndarray:
    """Compute exact native GADF (sin(phi_i - phi_j) = s_i*x_j - x_i*s_j), bilinear 64x64, rescale to [0, 1].

    Avoids pyts per-window rescaling so global channels retain amplitude information.
    """
    n = raw_windows.shape[0]
    out = np.empty((n, raw_windows.shape[1], img_size, img_size), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            x = torch.from_numpy(raw_windows[i : i + batch_size]).to(device=device, dtype=torch.float32)
            x = x.clamp(-1.0, 1.0)
            s = torch.sqrt(torch.clamp(1.0 - x * x, min=0.0))
            gadf = s.unsqueeze(3) * x.unsqueeze(2) - x.unsqueeze(3) * s.unsqueeze(2)  # (B, 8, L, L)
            imgs = F.interpolate(gadf, size=(img_size, img_size), mode="bilinear", align_corners=False)
            imgs = (imgs + 1.0) * 0.5  # [0, 1] matching Cell 40
            out[i : i + batch_size] = imgs.cpu().numpy()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Model architecture (exact Cell 43)
# ---------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=True),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class SimpleCNNResidual(nn.Module):
    def __init__(self, num_classes: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(8, 16, kernel_size=5, stride=1, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(16)
        self.res1 = ResidualBlock(16, 16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(32)
        self.res3 = ResidualBlock(32, 32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=True)
        self.bn3 = nn.BatchNorm2d(64)
        self.res5 = ResidualBlock(64, 64)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.res1(out)
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.res3(out)
        out = F.relu(self.bn3(self.conv3(out)))
        out = self.res5(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        return self.fc(out)


def calculate_class_weights(y_train: np.ndarray, num_classes: int) -> np.ndarray:
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Missing class in training labels: {counts}")
    return (len(y_train) / (num_classes * counts)).astype(np.float32)


def clone_state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ---------------------------------------------------------------------------
# Clean training & inference
# ---------------------------------------------------------------------------
def train_model(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    batch_size: int,
    class_weights: np.ndarray,
    device: torch.device,
    epochs: int = EPOCHS,
    seed: int = SEED,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
    set_seed(seed)
    model = SimpleCNNResidual(num_classes=num_classes).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    assert param_count == 125056, f"Expected 125,056 params, got {param_count}"

    train_ds = TensorDataset(
        torch.from_numpy(X_train).to(device),
        torch.from_numpy(y_train.astype(np.int64)).to(device),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val).to(device),
        torch.from_numpy(y_val.astype(np.int64)).to(device),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    weight_t = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_t)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=SCHED_PATIENCE, factor=SCHED_FACTOR, min_lr=SCHED_MIN_LR
    )

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in {name} at epoch {epoch}: {loss.item()}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            optimizer.step()
            tr_loss_sum += float(loss.item())
            tr_correct += int((logits.argmax(dim=1) == yb).sum().item())
            tr_total += int(yb.numel())

        train_loss = tr_loss_sum / len(train_loader)
        train_acc = tr_correct / tr_total

        model.eval()
        val_loss_sum = 0.0
        val_preds_list: list[np.ndarray] = []
        val_trues_list: list[np.ndarray] = []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += float(loss.item())
                val_preds_list.append(logits.argmax(dim=1).cpu().numpy())
                val_trues_list.append(yb.cpu().numpy())

        val_loss = val_loss_sum / len(val_loader)
        val_preds = np.concatenate(val_preds_list)
        val_trues = np.concatenate(val_trues_list)
        val_acc = float(accuracy_score(val_trues, val_preds))
        val_macro_f1 = float(f1_score(val_trues, val_preds, average="macro", zero_division=0))
        val_weighted_f1 = float(f1_score(val_trues, val_preds, average="weighted", zero_division=0))

        lr_before = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_loss)
        lr_after = float(optimizer.param_groups[0]["lr"])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = clone_state_dict_cpu(model)

        history.append({
            "epoch": epoch,
            "lr_before": lr_before,
            "lr_after": lr_after,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
            "val_weighted_f1": val_weighted_f1,
        })

        if epoch in (1, 10, 25, 50, 75, 100):
            print(
                f"  [{name}] epoch {epoch:03d}/{epochs} | lr={lr_before:.4f} | "
                f"tr_loss={train_loss:.4f} tr_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_mf1={val_macro_f1:.4f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    final_state = clone_state_dict_cpu(model)
    assert best_state is not None
    print(
        f"  [{name}] DONE in {elapsed:.1f}s | best_val_loss={best_val_loss:.4f} (ep {best_epoch}) | "
        f"final_val_acc={history[-1]['val_acc']:.4f} final_val_mf1={history[-1]['val_macro_f1']:.4f}",
        flush=True,
    )

    meta = {
        "name": name,
        "parameters": param_count,
        "batch_size": batch_size,
        "epochs": epochs,
        "elapsed_seconds": elapsed,
        "best_val_loss": best_val_loss,
        "best_val_loss_epoch": best_epoch,
        "best_val_acc_at_best_loss": history[best_epoch - 1]["val_acc"],
        "best_val_mf1_at_best_loss": history[best_epoch - 1]["val_macro_f1"],
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "final_train_acc": history[-1]["train_acc"],
        "final_val_acc": history[-1]["val_acc"],
        "final_val_mf1": history[-1]["val_macro_f1"],
        "history": history,
    }
    del model, train_ds, val_ds, train_loader, val_loader, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return final_state, best_state, meta


def predict_raw_array(
    state_dict: dict[str, torch.Tensor],
    X: np.ndarray,
    num_classes: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model = SimpleCNNResidual(num_classes=num_classes).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    preds: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, X.shape[0], batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).to(device=device, dtype=torch.float32)
            preds.append(model(xb).cpu().numpy())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(preds, axis=0).astype(np.float64)


# ---------------------------------------------------------------------------
# Exact Cell 87-89 PWMF algorithm
# ---------------------------------------------------------------------------
def precision_weighted_model_fusion(
    mat1: np.ndarray,
    mat2: np.ndarray,
    use_inner_product: bool = True,
) -> np.ndarray:
    """Exact notebook PWMF (Cell 87).

    mat1: weights matrix of shape (num_models, num_classes)
    mat2: raw logits matrix of shape (num_models, num_instances, num_classes)
    """
    _, _, num_classes = mat2.shape
    if use_inner_product:
        mat2_swapped = np.transpose(mat2, (1, 0, 2))
        inner_product = np.transpose(np.dot(mat1.T, mat2_swapped), (1, 0, 2))
        weighted_sum = inner_product[:, np.arange(num_classes), np.arange(num_classes)]
    else:
        mat2_swapped = np.transpose(mat2, (1, 0, 2))
        weighted_predictions = mat1[np.newaxis, :, :] * mat2_swapped
        weighted_sum = np.sum(weighted_predictions, axis=1)
    log_softmax_output = log_softmax(weighted_sum.astype(np.float64), axis=1)
    return np.argmax(log_softmax_output, axis=1)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec_cls = precision_score(y_true, y_pred, labels=list(range(len(class_names))), average=None, zero_division=0)
    rec_cls = recall_score(y_true, y_pred, labels=list(range(len(class_names))), average=None, zero_division=0)
    f1_cls = f1_score(y_true, y_pred, labels=list(range(len(class_names))), average=None, zero_division=0)
    return {
        "accuracy": acc,
        "macro_precision": prec_macro,
        "macro_recall": rec_macro,
        "macro_f1": f1_macro,
        "weighted_f1": f1_weighted,
        "per_class_precision": {c: float(prec_cls[i]) for i, c in enumerate(class_names)},
        "per_class_recall": {c: float(rec_cls[i]) for i, c in enumerate(class_names)},
        "per_class_f1": {c: float(f1_cls[i]) for i, c in enumerate(class_names)},
    }


def main() -> None:
    t_start = time.perf_counter()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Verify original notebook untouched if present locally
    if ORIG_NB_PATH.exists():
        orig_sha = sha256_file(ORIG_NB_PATH)
        assert orig_sha == EXPECTED_ORIG_NB_SHA256, f"Original notebook SHA mismatch: {orig_sha}"
    else:
        orig_sha = EXPECTED_ORIG_NB_SHA256
    assert ZIP_PATH.exists(), f"Missing GOTOV zip: {ZIP_PATH} (set GOTOV_ZIP or place under data/)"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)
    print(f"Python {platform.python_version()} | torch {torch.__version__} | numpy {np.__version__} | scipy {scipy.__version__} | sklearn {sklearn.__version__}", flush=True)

    # 1. Read Activity_Measurements.zip into memory once
    t_zip = time.perf_counter()
    print("Loading Activity_Measurements.zip into memory...", flush=True)
    act_bytes = load_activity_zip_bytes(ZIP_PATH)
    print(f"  Loaded {len(act_bytes) / 1e6:.1f} MB in {time.perf_counter() - t_zip:.1f}s", flush=True)

    # 2. Extract and check alignment across all 3 sensors
    raw_meta_labels: dict[str, dict[str, np.ndarray]] = {}
    raw_meta_users: dict[str, dict[str, np.ndarray]] = {}
    global_stats: dict[str, dict[str, list[float]]] = {}
    missed_counts: dict[str, dict[str, int]] = {}
    label_encoder: LabelEncoder | None = None
    class_names: list[str] = []
    y_splits: dict[str, np.ndarray] = {}

    npz_payload: dict[str, np.ndarray] = {}
    histories: dict[str, dict] = {"final": {}, "best_val": {}}
    val_logits_store: dict[str, dict[str, np.ndarray]] = {"final": {}, "best_val": {}}
    test_logits_store: dict[str, dict[str, np.ndarray]] = {"final": {}, "best_val": {}}

    with zipfile.ZipFile(io.BytesIO(act_bytes), "r") as iz:
        for sensor in SENSORS:
            t_s = time.perf_counter()
            print(f"\n=== Sensor: {sensor} ===", flush=True)
            splits_feats, splits_labels = load_sensor_splits(iz, sensor)
            glb_train, glb_val, glb_test, mn, mx = global_normalize(
                splits_feats["train"], splits_feats["val"], splits_feats["test"]
            )
            global_stats[sensor] = {"train_min": mn.tolist(), "train_max": mx.tolist()}
            print(f"  global_normalize train min={np.round(mn, 4).tolist()} max={np.round(mx, 4).tolist()}", flush=True)

            sensor_imgs: dict[str, np.ndarray] = {}
            raw_meta_labels[sensor] = {}
            raw_meta_users[sensor] = {}
            missed_counts[sensor] = {}

            for sname, glb_dict, uorder in [
                ("train", glb_train, TRAIN_USERS),
                ("val", glb_val, VAL_USERS),
                ("test", glb_test, TEST_USERS),
            ]:
                raw_w, lbls, usrs, n_missed = build_raw_windows(
                    splits_feats[sname], glb_dict, splits_labels[sname], uorder
                )
                exp_n, exp_missed = EXPECTED_WINDOW_COUNTS[sname]
                assert raw_w.shape[0] == exp_n and n_missed == exp_missed, (
                    f"{sensor}/{sname} count mismatch: got ({raw_w.shape[0]}, {n_missed}), expected ({exp_n}, {exp_missed})"
                )
                raw_meta_labels[sensor][sname] = lbls
                raw_meta_users[sensor][sname] = usrs
                missed_counts[sensor][sname] = n_missed
                sensor_imgs[sname] = compute_gadf_images_batched(raw_w, device=device)
                del raw_w
                print(
                    f"  {sname:5s}: windows={sensor_imgs[sname].shape[0]} missed={n_missed} "
                    f"shape={sensor_imgs[sname].shape} range=[{sensor_imgs[sname].min():.4f}, {sensor_imgs[sname].max():.4f}]",
                    flush=True,
                )

            if sensor == "ankle":
                label_encoder = LabelEncoder()
                y_splits["train"] = label_encoder.fit_transform(raw_meta_labels["ankle"]["train"]).astype(np.int64)
                y_splits["val"] = label_encoder.transform(raw_meta_labels["ankle"]["val"]).astype(np.int64)
                y_splits["test"] = label_encoder.transform(raw_meta_labels["ankle"]["test"]).astype(np.int64)
                class_names = [str(c) for c in label_encoder.classes_]
                assert len(class_names) == 16, f"Expected 16 classes, got {len(class_names)}"
                npz_payload["y_train"] = y_splits["train"]
                npz_payload["y_val"] = y_splits["val"]
                npz_payload["y_test"] = y_splits["test"]
                npz_payload["users_train"] = raw_meta_users["ankle"]["train"].astype(str)
                npz_payload["users_val"] = raw_meta_users["ankle"]["val"].astype(str)
                npz_payload["users_test"] = raw_meta_users["ankle"]["test"].astype(str)
                npz_payload["class_names"] = np.asarray(class_names, dtype=str)
                print(f"  Classes (16): {class_names}", flush=True)
            else:
                for sname in ("train", "val", "test"):
                    assert np.array_equal(raw_meta_labels[sensor][sname], raw_meta_labels["ankle"][sname]), (
                        f"Label mismatch between {sensor} and ankle in {sname}"
                    )
                    assert np.array_equal(raw_meta_users[sensor][sname], raw_meta_users["ankle"][sname]), (
                        f"User mismatch between {sensor} and ankle in {sname}"
                    )

            print(f"  Data prep for {sensor} took {time.perf_counter() - t_s:.1f}s", flush=True)

            # Free raw dicts before training
            del splits_feats, splits_labels, glb_train, glb_val, glb_test

            # Train unbalanced and balanced models for this sensor
            bs = BATCH_SIZES[sensor]
            bal_weights = calculate_class_weights(y_splits["train"], len(class_names))
            unbal_weights = np.ones(len(class_names), dtype=np.float32)

            for m_name, m_sensor, balanced in MODEL_SPECS:
                if m_sensor != sensor:
                    continue
                cw = bal_weights if balanced else unbal_weights
                print(f"\n--- Training {m_name} (balanced={balanced}, bs={bs}, epochs={EPOCHS}) ---", flush=True)
                final_state, best_state, meta = train_model(
                    name=m_name,
                    X_train=sensor_imgs["train"],
                    y_train=y_splits["train"],
                    X_val=sensor_imgs["val"],
                    y_val=y_splits["val"],
                    num_classes=len(class_names),
                    batch_size=bs,
                    class_weights=cw,
                    device=device,
                    epochs=EPOCHS,
                    seed=SEED,
                )
                torch.save(
                    {
                        "state_dict": final_state,
                        "model_name": m_name,
                        "sensor": sensor,
                        "balanced": balanced,
                        "checkpoint_mode": "final_epoch",
                        "epoch": EPOCHS,
                        "seed": SEED,
                        "class_names": class_names,
                        "global_train_min": global_stats[sensor]["train_min"],
                        "global_train_max": global_stats[sensor]["train_max"],
                    },
                    CKPT_DIR / f"{m_name}_final.pt",
                )
                torch.save(
                    {
                        "state_dict": best_state,
                        "model_name": m_name,
                        "sensor": sensor,
                        "balanced": balanced,
                        "checkpoint_mode": "best_val_loss",
                        "epoch": meta["best_val_loss_epoch"],
                        "seed": SEED,
                        "class_names": class_names,
                        "global_train_min": global_stats[sensor]["train_min"],
                        "global_train_max": global_stats[sensor]["train_max"],
                    },
                    CKPT_DIR / f"{m_name}_best_val.pt",
                )
                histories["final"][m_name] = meta

                for mode, st in [("final", final_state), ("best_val", best_state)]:
                    vl = predict_raw_array(st, sensor_imgs["val"], len(class_names), bs, device)
                    tl = predict_raw_array(st, sensor_imgs["test"], len(class_names), bs, device)
                    val_logits_store[mode][m_name] = vl
                    test_logits_store[mode][m_name] = tl
                    npz_payload[f"{mode}__{m_name}__val_logits"] = vl
                    npz_payload[f"{mode}__{m_name}__test_logits"] = tl
                    npz_payload[f"{mode}__{m_name}__val_preds"] = np.argmax(vl, axis=1).astype(np.int64)
                    npz_payload[f"{mode}__{m_name}__test_preds"] = np.argmax(tl, axis=1).astype(np.int64)

            del sensor_imgs
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    del act_bytes
    gc.collect()

    # 3. Evaluate Table 1 base models and Table 3 PWMF configurations (final epoch 100 only)
    results: dict[str, dict[str, dict]] = {"final": {}}
    pwmf_weights_out: dict[str, dict[str, dict]] = {"final": {}}

    mode = "final"
    print("\n================ TEST EVALUATION: TABLE 1 (epoch 100) ================", flush=True)
    for m_name, _, _ in MODEL_SPECS:
        yp = np.argmax(test_logits_store[mode][m_name], axis=1)
        m = compute_all_metrics(y_splits["test"], yp, class_names)
        results[mode][m_name] = m
        print(
            f"  {m_name:18s} | acc={m['accuracy']*100:6.2f}% | "
            f"macroF1={m['macro_f1']*100:6.2f}% | "
            f"macroP={m['macro_precision']*100:6.2f}% | macroR={m['macro_recall']*100:6.2f}%",
            flush=True,
        )

    print("\n================ TEST EVALUATION: TABLE 3 (PWMF) ================", flush=True)
    for ens_name, members in ENSEMBLES.items():
        mat1 = np.array(
            [
                precision_score(
                    y_splits["val"],
                    np.argmax(val_logits_store[mode][m], axis=1),
                    labels=list(range(len(class_names))),
                    average=None,
                    zero_division=0,
                )
                for m in members
            ],
            dtype=np.float64,
        )
        weights = softmax(mat1, axis=0)
        mat2 = np.stack([test_logits_store[mode][m] for m in members], axis=0)

        preds_inner = precision_weighted_model_fusion(weights, mat2, use_inner_product=True)
        preds_elem = precision_weighted_model_fusion(weights, mat2, use_inner_product=False)
        assert np.array_equal(preds_inner, preds_elem), f"PWMF branch mismatch on {ens_name}"

        npz_payload[f"{mode}__{ens_name}__test_preds"] = preds_inner.astype(np.int64)
        pwmf_weights_out[mode][ens_name] = {
            "members": members,
            "raw_val_precision": mat1.tolist(),
            "softmax_weights": weights.tolist(),
        }
        m_pwmf = compute_all_metrics(y_splits["test"], preds_inner, class_names)
        results[mode][ens_name] = m_pwmf
        print(
            f"  {ens_name:18s} | acc={m_pwmf['accuracy']*100:6.2f}% | "
            f"macroF1={m_pwmf['macro_f1']*100:6.2f}% | "
            f"macroP={m_pwmf['macro_precision']*100:6.2f}% | macroR={m_pwmf['macro_recall']*100:6.2f}%",
            flush=True,
        )

    # 4. Persist immutable outputs
    np.savez_compressed(RESULTS_DIR / "predictions.npz", **npz_payload)

    summary_json = {
        "experiment": "D119 PWMF-ResMiniNet Notebook Clean Reproduction (GOTOV)",
        "original_notebook": str(ORIG_NB_PATH.name),
        "original_notebook_sha256": orig_sha,
        "gotov_zip": str(ZIP_PATH.name),
        "seed": SEED,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "splits": {"train_users": TRAIN_USERS, "val_users": VAL_USERS, "test_users": TEST_USERS},
        "window_counts": {
            "train": int(len(y_splits["train"])),
            "val": int(len(y_splits["val"])),
            "test": int(len(y_splits["test"])),
        },
        "missed_windows": missed_counts,
        "class_names": class_names,
        "global_normalize_train_stats": global_stats,
        "training_config": {
            "window_size": WINDOW_SIZE,
            "img_size": IMG_SIZE,
            "epochs": EPOCHS,
            "optimizer": "SGD",
            "lr": LR,
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip_max_norm": GRAD_CLIP,
            "scheduler": "ReduceLROnPlateau",
            "sched_patience": SCHED_PATIENCE,
            "sched_factor": SCHED_FACTOR,
            "sched_min_lr": SCHED_MIN_LR,
            "batch_sizes": BATCH_SIZES,
        },
        "notes": [
            "Original notebook saved Cell 89 macro F1 (misprinted as 'Fused Model Accuracy'): 0.9308319642050312.",
            "Per-participant RobustScaler (Cell 29) is preserved by owner choice; it fits on val/test user recordings.",
            "global_normalize is fixed to fit train min/max only, scale all splits to [-1, 1], avoid mutation, and return transformed val.",
            "Native GADF (sin(phi_i - phi_j)) avoids pyts per-window rescaling so global channels keep amplitude information.",
            "SimpleCNNResidual (125,056 params) is the architecture in the supplied notebook (not the paper Fig. 20 lightweight class).",
        ],
        "results": results,
    }
    (RESULTS_DIR / "results.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    (RESULTS_DIR / "pwmf_weights.json").write_text(json.dumps(pwmf_weights_out, indent=2), encoding="utf-8")
    (RESULTS_DIR / "training_history.json").write_text(json.dumps(histories["final"], indent=2), encoding="utf-8")

    # Write flat CSV tables (final epoch, paper Table 1 & Table 3 rows only)
    csv_lines = ["checkpoint_mode,model_or_fusion,accuracy,macro_precision,macro_recall,macro_f1,weighted_f1"]
    for k, m in results["final"].items():
        csv_lines.append(
            f"final,{k},{m['accuracy']:.8f},{m['macro_precision']:.8f},"
            f"{m['macro_recall']:.8f},{m['macro_f1']:.8f},{m['weighted_f1']:.8f}"
        )
    (RESULTS_DIR / "results.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    pc_lines = ["checkpoint_mode,model_or_fusion,class_name,precision,recall,f1"]
    for k, m in results["final"].items():
        for c in class_names:
            pc_lines.append(
                f"final,{k},{c},{m['per_class_precision'][c]:.8f},"
                f"{m['per_class_recall'][c]:.8f},{m['per_class_f1'][c]:.8f}"
            )
    (RESULTS_DIR / "per_class_metrics.csv").write_text("\n".join(pc_lines) + "\n", encoding="utf-8")

    print(f"\nAll outputs written to {OUT_DIR} in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
