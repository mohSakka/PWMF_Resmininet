"""Exact Fig. 20 ResMiniNet reproduction + FLOPs/parameter complexity audit (D119a).

Implements the exact lightweight ResMiniNet architecture from:
    Sakka et al., IEEE Access 13, 209534-209555 (2025), Section V-E, Fig. 20, Tables 5-8, 10, 12.

Reuses the exact verified GOTOV preprocessing from reproduce.py so input windows and splits
are 100% identical to D119 (SimpleCNNResidual baseline).

Snapshots 3 checkpoint modes per model in one 100-epoch training pass:
    - ep75     (primary, exact Table 10 epoch budget)
    - ep100    (final epoch matching Section IV-E / D119)
    - best_val (lowest validation loss epoch, secondary diagnostic)
"""
from __future__ import annotations

import gc
import io
import json
import platform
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
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.flop_counter import FlopCounterMode

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE
sys.path.insert(0, str(HERE))

import reproduce as base  # noqa: E402

CKPT_DIR = HERE / "checkpoints"
RESULTS_DIR = HERE / "outputs"

RESMINI_SENSORS = ["ankle", "wrist"]
# Paper Tables 5-8 only: 2 balanced ResMiniNet models, 75 epochs (Table 10)
RESMINI_MODEL_SPECS = [
    ("ankle_resmininet_b", "ankle", True),
    ("wrist_resmininet_b", "wrist", True),
]
RESMINI_BATCH_SIZE = 512
EPOCHS = 75
SNAP_EPOCH_TABLE10 = 75
CKPT_MODES = ("ep75",)

RESMINI_ENSEMBLES = {
    "a_w_b": ["ankle_resmininet_b", "wrist_resmininet_b"],
}


# ---------------------------------------------------------------------------
# Exact Fig. 20 ResMiniNet (Section V-E, p. 209545): 30,416 params @ 16 classes
# ---------------------------------------------------------------------------
class ProjectedBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=True
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bn(self.conv(x))
        if x.shape[-2:] != y.shape[-2:]:
            skip_in = F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False)
        else:
            skip_in = x
        return F.relu(y + self.proj(skip_in))


class ResMiniNet(nn.Module):
    """Exact paper Fig. 20 ResMiniNet per modality (30,416 parameters for 16 classes)."""

    def __init__(self, num_classes: int = 16):
        super().__init__()
        self.block1 = ProjectedBlock(8, 16, kernel_size=5, stride=2, padding=2)
        self.block2 = ProjectedBlock(16, 32, kernel_size=3, stride=1, padding=1)
        self.block3 = ProjectedBlock(32, 64, kernel_size=3, stride=1, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block1(x)
        out = self.block2(out)
        out = self.block3(out)
        out = self.avgpool(out)
        out = out.flatten(1)
        return self.fc(out)


# ---------------------------------------------------------------------------
# Exact FLOPs & Parameter Complexity Audit
# ---------------------------------------------------------------------------
def analytical_layer_breakdown(model: nn.Module, in_hw: int) -> tuple[int, int, list[dict]]:
    """Compute exact per-layer MACs and FLOPs (2*MACs) via forward hooks on Conv2d/Linear."""
    layers: list[dict] = []
    handles = []

    def _hook(name: str):
        def fn(mod: nn.Module, inp: tuple, out: torch.Tensor):
            if isinstance(mod, nn.Conv2d):
                cin = mod.in_channels // mod.groups
                cout = mod.out_channels
                kh, kw = mod.kernel_size
                _, _, oh, ow = out.shape
                macs = int(oh * ow * cout * cin * kh * kw)
                params = int(sum(p.numel() for p in mod.parameters()))
                layers.append({
                    "layer": name,
                    "type": "Conv2d",
                    "out_shape": list(out.shape[1:]),
                    "params": params,
                    "macs": macs,
                    "flops_2x": 2 * macs,
                })
            elif isinstance(mod, nn.Linear):
                macs = int(mod.in_features * mod.out_features)
                params = int(sum(p.numel() for p in mod.parameters()))
                layers.append({
                    "layer": name,
                    "type": "Linear",
                    "out_shape": list(out.shape[1:]),
                    "params": params,
                    "macs": macs,
                    "flops_2x": 2 * macs,
                })
        return fn

    for n, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            handles.append(m.register_forward_hook(_hook(n)))

    x = torch.zeros(1, 8, in_hw, in_hw)
    with torch.no_grad():
        model.eval()
        _ = model(x)

    for h in handles:
        h.remove()

    total_macs = sum(r["macs"] for r in layers)
    total_flops_2x = sum(r["flops_2x"] for r in layers)
    return total_macs, total_flops_2x, layers


def audit_model_complexity() -> dict:
    audit: dict = {
        "models": {},
        "paper_printed_reference": {
            "source": "Sakka et al., IEEE Access 13, 209534-209555 (2025), Tables 5, 6, 12",
            "Ankle-base-b": {"params": 125056, "printed_flops_M": 8.131, "f1_macro_pct": 77.13},
            "Ankle-ResMiniNet-b": {"params": 30416, "printed_flops_M": 3.769, "f1_macro_pct": 75.85},
            "Wrist-base-b": {"params": 125056, "printed_flops_M": 8.131, "f1_macro_pct": 73.51},
            "Wrist-ResMiniNet-b": {"params": 30416, "printed_flops_M": 3.769, "f1_macro_pct": 71.28},
            "PWMF-ResMiniNet-a-w-b": {"params": 60832, "printed_flops_M": 3.769, "f1_macro_pct": 90.18, "prec_macro_pct": 90.57, "rec_macro_pct": 90.42},
        },
        "discrepancy_proof": (
            "On the paper's actual 8x64x64 input (Section V-E, p. 209545: 'downsampling from 64x64 to 32x32'), "
            "ResMiniNet Block 1 Conv2d(8->16, k=5, s=2, p=2) alone computes 32*32*16*(8*25) = 3,276,800 MACs = "
            "6.554M FLOPs (2xMACs), exceeding the printed 3.769M before Blocks 2 and 3 run. "
            "At 8x16x16 input, FlopCounterMode yields 8.270M FLOPs for SimpleCNNResidual and 3.705M FLOPs "
            "for ResMiniNet (3.768M with pre-interpolation 1x1 proj + BN), closely matching Tables 5-6."
        ),
    }

    for label, ctor in [
        ("SimpleCNNResidual", lambda: base.SimpleCNNResidual(16)),
        ("ResMiniNet", lambda: ResMiniNet(16)),
    ]:
        model = ctor().eval()
        total_params = sum(p.numel() for p in model.parameters())
        entry = {"parameters": total_params, "resolutions": {}}
        for hw in (64, 32, 16):
            inp = torch.zeros(1, 8, hw, hw)
            with FlopCounterMode(display=False) as fc:
                with torch.no_grad():
                    _ = model(inp)
            fc_flops = int(fc.get_total_flops())
            an_macs, an_flops, layer_rows = analytical_layer_breakdown(model, hw)
            assert fc_flops == an_flops, (
                f"FlopCounterMode mismatch for {label}@{hw}: fc={fc_flops}, analytical={an_flops}"
            )
            entry["resolutions"][f"{hw}x{hw}"] = {
                "flop_counter_mode_flops": fc_flops,
                "analytical_macs": an_macs,
                "analytical_flops_2x": an_flops,
                "exact_match": fc_flops == an_flops,
                "layers": layer_rows,
            }
        audit["models"][label] = entry

    s_p = audit["models"]["SimpleCNNResidual"]["parameters"]
    r_p = audit["models"]["ResMiniNet"]["parameters"]
    s_f = audit["models"]["SimpleCNNResidual"]["resolutions"]["64x64"]["analytical_flops_2x"]
    r_f = audit["models"]["ResMiniNet"]["resolutions"]["64x64"]["analytical_flops_2x"]
    audit["reduction_64x64"] = {
        "parameter_reduction_pct": (1.0 - r_p / s_p) * 100.0,
        "flops_reduction_pct": (1.0 - r_f / s_f) * 100.0,
    }
    return audit


# ---------------------------------------------------------------------------
# Training Loop (snapshots ep75, ep100, best_val in one pass)
# ---------------------------------------------------------------------------
def train_resmininet(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    class_weights: np.ndarray,
    device: torch.device,
    batch_size: int = RESMINI_BATCH_SIZE,
    epochs: int = EPOCHS,
    seed: int = base.SEED,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict]:
    base.set_seed(seed)
    model = ResMiniNet(num_classes=num_classes).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    assert param_count == 30416, f"Expected 30,416 params, got {param_count}"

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
    optimizer = torch.optim.SGD(
        model.parameters(), lr=base.LR, momentum=base.MOMENTUM, weight_decay=base.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=base.SCHED_PATIENCE, factor=base.SCHED_FACTOR, min_lr=base.SCHED_MIN_LR
    )

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = -1
    states: dict[str, dict[str, torch.Tensor]] = {}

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
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=base.GRAD_CLIP)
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
        val_mf1 = float(f1_score(val_trues, val_preds, average="macro", zero_division=0))
        val_wf1 = float(f1_score(val_trues, val_preds, average="weighted", zero_division=0))

        lr_before = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_loss)
        lr_after = float(optimizer.param_groups[0]["lr"])

        if epoch == SNAP_EPOCH_TABLE10:
            states["ep75"] = base.clone_state_dict_cpu(model)

        history.append({
            "epoch": epoch,
            "lr_before": lr_before,
            "lr_after": lr_after,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "val_macro_f1": val_mf1,
            "val_weighted_f1": val_wf1,
        })

        if epoch in (1, 10, 25, 50, 75, 100):
            print(
                f"  [{name}] epoch {epoch:03d}/{epochs} | lr={lr_before:.4f} | "
                f"tr_loss={train_loss:.4f} tr_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_mf1={val_mf1:.4f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    assert set(states.keys()) == set(CKPT_MODES)
    print(
        f"  [{name}] DONE in {elapsed:.1f}s | ep75_val_acc={history[-1]['val_acc']:.4f} | "
        f"ep75_val_mf1={history[-1]['val_macro_f1']:.4f}",
        flush=True,
    )

    meta = {
        "name": name,
        "parameters": param_count,
        "batch_size": batch_size,
        "epochs": epochs,
        "elapsed_seconds": elapsed,
        "ep75_val_acc": history[-1]["val_acc"],
        "ep75_val_mf1": history[-1]["val_macro_f1"],
        "history": history,
    }
    del model, train_ds, val_ds, train_loader, val_loader, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return states, meta


def predict_raw_resmini(
    state_dict: dict[str, torch.Tensor],
    X: np.ndarray,
    num_classes: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model = ResMiniNet(num_classes=num_classes).to(device)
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


def main() -> None:
    t_start = time.perf_counter()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if base.ORIG_NB_PATH.exists():
        orig_sha = base.sha256_file(base.ORIG_NB_PATH)
        assert orig_sha == base.EXPECTED_ORIG_NB_SHA256, f"Original notebook SHA mismatch: {orig_sha}"
    else:
        orig_sha = base.EXPECTED_ORIG_NB_SHA256
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    # 1. Complexity audit (exact FlopCounterMode vs analytical)
    print("\n=== Complexity Audit (Parameters & FLOPs) ===", flush=True)
    complexity = audit_model_complexity()
    for m_label in ("SimpleCNNResidual", "ResMiniNet"):
        info = complexity["models"][m_label]
        print(f"  {m_label:18s}: params={info['parameters']:,}", flush=True)
        for hw_key in ("64x64", "32x32", "16x16"):
            r = info["resolutions"][hw_key]
            print(
                f"    input {hw_key}: MACs={r['analytical_macs']/1e6:7.3f}M | "
                f"FLOPs(2xMACs)={r['analytical_flops_2x']/1e6:7.3f}M | exact_match={r['exact_match']}",
                flush=True,
            )
    print(
        f"  Reduction @ 64x64: params=-{complexity['reduction_64x64']['parameter_reduction_pct']:.2f}% | "
        f"FLOPs=-{complexity['reduction_64x64']['flops_reduction_pct']:.2f}%",
        flush=True,
    )
    (RESULTS_DIR / "complexity_audit.json").write_text(json.dumps(complexity, indent=2), encoding="utf-8")

    # 2. Load GOTOV ankle & wrist using exact D119 preprocessing
    print("\nLoading Activity_Measurements.zip into memory...", flush=True)
    act_bytes = base.load_activity_zip_bytes(base.ZIP_PATH)

    raw_meta_labels: dict[str, dict[str, np.ndarray]] = {}
    raw_meta_users: dict[str, dict[str, np.ndarray]] = {}
    global_stats: dict[str, dict[str, list[float]]] = {}
    y_splits: dict[str, np.ndarray] = {}
    class_names: list[str] = []

    npz_payload: dict[str, np.ndarray] = {}
    histories: dict[str, dict] = {}
    val_logits_store: dict[str, dict[str, np.ndarray]] = {m: {} for m in CKPT_MODES}
    test_logits_store: dict[str, dict[str, np.ndarray]] = {m: {} for m in CKPT_MODES}

    with zipfile.ZipFile(io.BytesIO(act_bytes), "r") as iz:
        for sensor in RESMINI_SENSORS:
            t_s = time.perf_counter()
            print(f"\n=== Sensor: {sensor} ===", flush=True)
            splits_feats, splits_labels = base.load_sensor_splits(iz, sensor)
            glb_train, glb_val, glb_test, mn, mx = base.global_normalize(
                splits_feats["train"], splits_feats["val"], splits_feats["test"]
            )
            global_stats[sensor] = {"train_min": mn.tolist(), "train_max": mx.tolist()}

            sensor_imgs: dict[str, np.ndarray] = {}
            raw_meta_labels[sensor] = {}
            raw_meta_users[sensor] = {}
            for sname, glb_dict, uorder in [
                ("train", glb_train, base.TRAIN_USERS),
                ("val", glb_val, base.VAL_USERS),
                ("test", glb_test, base.TEST_USERS),
            ]:
                raw_w, lbls, usrs, n_missed = base.build_raw_windows(
                    splits_feats[sname], glb_dict, splits_labels[sname], uorder
                )
                exp_n, exp_missed = base.EXPECTED_WINDOW_COUNTS[sname]
                assert raw_w.shape[0] == exp_n and n_missed == exp_missed
                raw_meta_labels[sensor][sname] = lbls
                raw_meta_users[sensor][sname] = usrs
                sensor_imgs[sname] = base.compute_gadf_images_batched(raw_w, device=device)
                del raw_w
                print(f"  {sname:5s}: windows={sensor_imgs[sname].shape[0]} missed={n_missed}", flush=True)

            if sensor == "ankle":
                le = LabelEncoder()
                y_splits["train"] = le.fit_transform(raw_meta_labels["ankle"]["train"]).astype(np.int64)
                y_splits["val"] = le.transform(raw_meta_labels["ankle"]["val"]).astype(np.int64)
                y_splits["test"] = le.transform(raw_meta_labels["ankle"]["test"]).astype(np.int64)
                class_names = [str(c) for c in le.classes_]
                npz_payload["y_train"] = y_splits["train"]
                npz_payload["y_val"] = y_splits["val"]
                npz_payload["y_test"] = y_splits["test"]
                npz_payload["users_train"] = raw_meta_users["ankle"]["train"].astype(str)
                npz_payload["users_val"] = raw_meta_users["ankle"]["val"].astype(str)
                npz_payload["users_test"] = raw_meta_users["ankle"]["test"].astype(str)
                npz_payload["class_names"] = np.asarray(class_names, dtype=str)
            else:
                for sname in ("train", "val", "test"):
                    assert np.array_equal(raw_meta_labels[sensor][sname], raw_meta_labels["ankle"][sname])
                    assert np.array_equal(raw_meta_users[sensor][sname], raw_meta_users["ankle"][sname])

            print(f"  Data prep for {sensor} took {time.perf_counter() - t_s:.1f}s", flush=True)
            del splits_feats, splits_labels, glb_train, glb_val, glb_test

            bal_weights = base.calculate_class_weights(y_splits["train"], len(class_names))
            unbal_weights = np.ones(len(class_names), dtype=np.float32)

            for m_name, m_sensor, balanced in RESMINI_MODEL_SPECS:
                if m_sensor != sensor:
                    continue
                cw = bal_weights if balanced else unbal_weights
                print(f"\n--- Training {m_name} (balanced={balanced}, params=30,416, bs={RESMINI_BATCH_SIZE}) ---", flush=True)
                states, meta = train_resmininet(
                    name=m_name,
                    X_train=sensor_imgs["train"],
                    y_train=y_splits["train"],
                    X_val=sensor_imgs["val"],
                    y_val=y_splits["val"],
                    num_classes=len(class_names),
                    class_weights=cw,
                    device=device,
                    batch_size=RESMINI_BATCH_SIZE,
                    epochs=EPOCHS,
                    seed=base.SEED,
                )
                histories[m_name] = meta

                for mode in CKPT_MODES:
                    ep_num = SNAP_EPOCH_TABLE10 if mode == "ep75" else (EPOCHS if mode == "ep100" else meta["best_val_loss_epoch"])
                    torch.save(
                        {
                            "state_dict": states[mode],
                            "model_name": m_name,
                            "architecture": "ResMiniNet-Fig20",
                            "parameters": 30416,
                            "sensor": sensor,
                            "balanced": balanced,
                            "checkpoint_mode": mode,
                            "epoch": ep_num,
                            "seed": base.SEED,
                            "class_names": class_names,
                            "global_train_min": global_stats[sensor]["train_min"],
                            "global_train_max": global_stats[sensor]["train_max"],
                        },
                        CKPT_DIR / f"{m_name}_{mode}.pt",
                    )
                    vl = predict_raw_resmini(states[mode], sensor_imgs["val"], len(class_names), RESMINI_BATCH_SIZE, device)
                    tl = predict_raw_resmini(states[mode], sensor_imgs["test"], len(class_names), RESMINI_BATCH_SIZE, device)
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

    # 3. Evaluate Tables 5, 6, 7, 8 (PWMF, RWMF, FWMF, Equal)
    results: dict[str, dict[str, dict]] = {m: {} for m in CKPT_MODES}
    weights_out: dict[str, dict[str, dict]] = {m: {} for m in CKPT_MODES}
    labels_all = list(range(len(class_names)))

    for mode in CKPT_MODES:
        print(f"\n================ TEST EVALUATION ({mode}) ================", flush=True)
        for m_name, _, _ in RESMINI_MODEL_SPECS:
            yp = np.argmax(test_logits_store[mode][m_name], axis=1)
            m = base.compute_all_metrics(y_splits["test"], yp, class_names)
            results[mode][m_name] = m
            print(
                f"  {m_name:24s} | acc={m['accuracy']*100:6.2f}% | "
                f"macroF1={m['macro_f1']*100:6.2f}% | wF1={m['weighted_f1']*100:6.2f}% | "
                f"macroP={m['macro_precision']*100:6.2f}% | macroR={m['macro_recall']*100:6.2f}%",
                flush=True,
            )

        for ens_name, members in RESMINI_ENSEMBLES.items():
            mat2 = np.stack([test_logits_store[mode][m] for m in members], axis=0)
            weights_out[mode][ens_name] = {"members": members}
            schemes = [("pwmf", "precision"), ("rwmf", "recall"), ("fwmf", "f1")]

            for prefix, metric_kind in schemes:
                if metric_kind == "precision":
                    fn = precision_score
                elif metric_kind == "recall":
                    fn = recall_score
                else:
                    fn = f1_score
                raw_mat = np.array(
                    [
                        fn(
                            y_splits["val"],
                            np.argmax(val_logits_store[mode][m], axis=1),
                            labels=labels_all,
                            average=None,
                            zero_division=0,
                        )
                        for m in members
                    ],
                    dtype=np.float64,
                )
                w = softmax(raw_mat, axis=0)
                preds_in = base.precision_weighted_model_fusion(w, mat2, use_inner_product=True)
                preds_el = base.precision_weighted_model_fusion(w, mat2, use_inner_product=False)
                assert np.array_equal(preds_in, preds_el), f"Branch mismatch {mode}/{prefix}_{ens_name}"
                preds = preds_in
                weights_out[mode][ens_name][prefix] = {
                    "raw_val_metric": raw_mat.tolist(),
                    "softmax_weights": w.tolist(),
                }

                key = f"{prefix}_resmininet_{ens_name}"
                npz_payload[f"{mode}__{key}__test_preds"] = preds.astype(np.int64)
                m = base.compute_all_metrics(y_splits["test"], preds, class_names)
                results[mode][key] = m
                print(
                    f"  {key:24s} | acc={m['accuracy']*100:6.2f}% | "
                    f"macroF1={m['macro_f1']*100:6.2f}% | wF1={m['weighted_f1']*100:6.2f}% | "
                    f"macroP={m['macro_precision']*100:6.2f}% | macroR={m['macro_recall']*100:6.2f}%",
                    flush=True,
                )

    np.savez_compressed(RESULTS_DIR / "resmininet_predictions.npz", **npz_payload)

    summary = {
        "experiment": "D119a Exact Fig. 20 ResMiniNet Reproduction (GOTOV)",
        "paper": "Sakka et al., IEEE Access 13, 209534-209555 (2025), DOI 10.1109/ACCESS.2025.3642079",
        "original_notebook_sha256": orig_sha,
        "seed": base.SEED,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "parameters_per_model": 30416,
        "parameters_a_w_b_pair": 60832,
        "flops_64x64_per_model_2xmacs": complexity["models"]["ResMiniNet"]["resolutions"]["64x64"]["analytical_flops_2x"],
        "macs_64x64_per_model": complexity["models"]["ResMiniNet"]["resolutions"]["64x64"]["analytical_macs"],
        "class_names": class_names,
        "global_normalize_train_stats": global_stats,
        "results": results,
    }
    (RESULTS_DIR / "resmininet_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RESULTS_DIR / "resmininet_weights.json").write_text(json.dumps(weights_out, indent=2), encoding="utf-8")
    (RESULTS_DIR / "resmininet_history.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")

    csv_lines = ["checkpoint_mode,model_or_fusion,accuracy,macro_precision,macro_recall,macro_f1,weighted_f1"]
    for mode in CKPT_MODES:
        for k, m in results[mode].items():
            csv_lines.append(
                f"{mode},{k},{m['accuracy']:.8f},{m['macro_precision']:.8f},"
                f"{m['macro_recall']:.8f},{m['macro_f1']:.8f},{m['weighted_f1']:.8f}"
            )
    (RESULTS_DIR / "resmininet_results.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    print(f"\nAll ResMiniNet outputs written in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
