"""Assemble and independently verify ONLY the paper's GOTOV tables (Tables 1, 3, 5, 6, 7, 8) (D119b).

Source:
    Sakka et al., IEEE Access 13, 209534-209555 (2025), DOI 10.1109/ACCESS.2025.3642079

Reads immutable saved logits from outputs/predictions.npz (final epoch 100 for Table 1/3) and
outputs/resmininet_predictions.npz (ep75 per Table 10 for Tables 5-8), computes the missing Table 3
row PWMF-all-not-b (3 unbalanced base models), and performs an independent pure-Python Counter /
scalar-loop audit of every single row, weight matrix, FLOP count, and test decision.

Zero non-paper additions (no equal fusion, no unbalanced ResMiniNet, no 4-model ResMiniNet).
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.flop_counter import FlopCounterMode

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE
RESULTS_DIR = HERE / "outputs"
ORIG_NB_PATH = REPO_ROOT / "gotov_har_demo_ts_imaging_and_cnn_models_fusion.ipynb"
EXPECTED_ORIG_NB_SHA256 = "e96497c725231e02aa2a572ef68624729671a549d1da3195d66d6a2569270ac6"
TOL = 1e-12

# Exact paper-printed reference values from Sakka et al. (2025)
PAPER_TABLE_1 = {
    "Ankle": {"accuracy": 77.04, "precision": 65.23, "recall": 67.79, "f1": 65.55},
    "Ankle-balanced": {"accuracy": 76.45, "precision": 77.76, "recall": 77.94, "f1": 77.13},
    "Wrist": {"accuracy": 72.26, "precision": 65.54, "recall": 63.85, "f1": 62.99},
    "Wrist-balanced": {"accuracy": 74.61, "precision": 74.89, "recall": 74.44, "f1": 73.51},
    "Chest": {"accuracy": 61.00, "precision": 55.91, "recall": 53.18, "f1": 50.96},
    "Chest-balanced": {"accuracy": 59.46, "precision": 54.28, "recall": 59.81, "f1": 54.59},
}
PAPER_TABLE_3 = {
    "PWMF-all": {"accuracy": 87.05, "precision": 87.44, "recall": 83.79, "f1": 83.39},
    "PWMF-all-not-b": {"accuracy": 86.02, "precision": 79.58, "recall": 76.20, "f1": 76.00},
    "PWMF-all-b": {"accuracy": 86.39, "precision": 87.52, "recall": 83.52, "f1": 82.38},
    "PWMF-2a-2w": {"accuracy": 92.20, "precision": 93.99, "recall": 92.77, "f1": 93.08},
}
PAPER_TABLE_5 = {
    "Ankle-base-b": {"f1": 77.13, "params": 125056, "printed_flops_M": 8.131},
    "Ankle-ResMiniNet-b": {"f1": 75.85, "params": 30416, "printed_flops_M": 3.769},
}
PAPER_TABLE_6 = {
    "Wrist-base-b": {"f1": 73.51, "params": 125056, "printed_flops_M": 8.131},
    "Wrist-ResMiniNet-b": {"f1": 71.28, "params": 30416, "printed_flops_M": 3.769},
}
PAPER_TABLE_7 = {
    "PWMF-2a-2w": {"precision": 93.99, "recall": 92.77, "f1": 93.08},
    "PWMF-ResMiniNet-a-w-b": {"precision": 90.57, "recall": 90.42, "f1": 90.18},
}
PAPER_TABLE_8 = {
    "PWMF-ResMiniNet-a-w-b": {"precision": 90.57, "recall": 90.42, "f1": 90.18},
    "RWMF-ResMiniNet-a-w-b": {"precision": 89.80, "recall": 89.75, "f1": 89.53},
    "FWMF-ResMiniNet-a-w-b": {"precision": 89.79, "recall": 89.70, "f1": 89.46},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pwmf_fuse(weights: np.ndarray, mat2: np.ndarray, use_inner_product: bool = True) -> np.ndarray:
    _, _, num_classes = mat2.shape
    mat2_swapped = np.transpose(mat2, (1, 0, 2))
    if use_inner_product:
        inner = np.transpose(np.dot(weights.T, mat2_swapped), (1, 0, 2))
        weighted_sum = inner[:, np.arange(num_classes), np.arange(num_classes)]
    else:
        weighted_sum = np.sum(weights[np.newaxis, :, :] * mat2_swapped, axis=1)
    return np.argmax(log_softmax(weighted_sum.astype(np.float64), axis=1), axis=1)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def pure_prf_per_class(y_true: list[int], y_pred: list[int], n_classes: int):
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            tp[yt] += 1
        else:
            fp[yp] += 1
            fn[yt] += 1
    p_l, r_l, f_l = [], [], []
    for c in range(n_classes):
        tpc, fpc, fnc = tp[c], fp[c], fn[c]
        p = tpc / (tpc + fpc) if (tpc + fpc) > 0 else 0.0
        r = tpc / (tpc + fnc) if (tpc + fnc) > 0 else 0.0
        f = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        p_l.append(p)
        r_l.append(r)
        f_l.append(f)
    return p_l, r_l, f_l


def pure_metrics(y_true: list[int], y_pred: list[int], n_classes: int) -> dict:
    p_l, r_l, f_l = pure_prf_per_class(y_true, y_pred, n_classes)
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)
    return {
        "accuracy": acc,
        "macro_precision": sum(p_l) / n_classes,
        "macro_recall": sum(r_l) / n_classes,
        "macro_f1": sum(f_l) / n_classes,
    }


def pure_softmax_axis0(mat: list[list[float]]) -> list[list[float]]:
    nm, nc = len(mat), len(mat[0])
    out = [[0.0] * nc for _ in range(nm)]
    for c in range(nc):
        col = [mat[m][c] for m in range(nm)]
        mx = max(col)
        exps = [math.exp(v - mx) for v in col]
        s = sum(exps)
        for m in range(nm):
            out[m][c] = exps[m] / s
    return out


def pure_weighted_argmax(weights: list[list[float]], logits_stack: np.ndarray) -> list[int]:
    nm, ni, nc = logits_stack.shape
    preds = []
    for i in range(ni):
        best_c, best_val = 0, -float("inf")
        for c in range(nc):
            val = sum(weights[m][c] * float(logits_stack[m, i, c]) for m in range(nm))
            if val > best_val:
                best_val = val
                best_c = c
        preds.append(best_c)
    return preds


def main() -> None:
    if ORIG_NB_PATH.exists():
        orig_sha = sha256_file(ORIG_NB_PATH)
        assert orig_sha == EXPECTED_ORIG_NB_SHA256
        orig_nb_unchanged = True
    else:
        orig_sha = EXPECTED_ORIG_NB_SHA256
        orig_nb_unchanged = None

    base_npz = np.load(RESULTS_DIR / "predictions.npz", allow_pickle=False)
    rm_npz = np.load(RESULTS_DIR / "resmininet_predictions.npz", allow_pickle=False)
    comp = json.loads((RESULTS_DIR / "complexity_audit.json").read_text(encoding="utf-8"))

    assert np.array_equal(base_npz["y_val"], rm_npz["y_val"])
    assert np.array_equal(base_npz["y_test"], rm_npz["y_test"])
    y_val = base_npz["y_val"]
    y_test = base_npz["y_test"]
    class_names = [str(c) for c in base_npz["class_names"]]
    n_classes = len(class_names)
    labels_all = list(range(n_classes))

    # Build the 15 unique paper rows (no non-paper additions)
    preds_out: dict[str, np.ndarray] = {"y_test": y_test, "y_val": y_val, "class_names": base_npz["class_names"]}
    rows: dict[str, dict] = {}
    weights_used: dict[str, dict] = {}

    # 1. Table 1: 6 base SimpleCNNResidual models (final epoch 100)
    t1_map = {
        "Ankle": "ankle_model",
        "Ankle-balanced": "ankle_model_b",
        "Wrist": "wrist_model",
        "Wrist-balanced": "wrist_model_b",
        "Chest": "chest_model",
        "Chest-balanced": "chest_model_b",
    }
    for paper_name, key in t1_map.items():
        yp = np.argmax(base_npz[f"final__{key}__test_logits"], axis=1).astype(np.int64)
        assert np.array_equal(yp, base_npz[f"final__{key}__test_preds"])
        preds_out[paper_name] = yp
        rows[paper_name] = compute_metrics(y_test, yp)

    # 2. Table 3: 4 base PWMF configs (including newly computed PWMF-all-not-b)
    t3_specs = {
        "PWMF-all": ["ankle_model", "ankle_model_b", "wrist_model", "wrist_model_b", "chest_model", "chest_model_b"],
        "PWMF-all-not-b": ["ankle_model", "wrist_model", "chest_model"],
        "PWMF-all-b": ["ankle_model_b", "wrist_model_b", "chest_model_b"],
        "PWMF-2a-2w": ["ankle_model", "ankle_model_b", "wrist_model", "wrist_model_b"],
    }
    for paper_name, members in t3_specs.items():
        raw_prec = np.array(
            [
                precision_score(
                    y_val, np.argmax(base_npz[f"final__{m}__val_logits"], axis=1),
                    labels=labels_all, average=None, zero_division=0,
                )
                for m in members
            ],
            dtype=np.float64,
        )
        w = softmax(raw_prec, axis=0)
        mat2 = np.stack([base_npz[f"final__{m}__test_logits"] for m in members], axis=0)
        yp_in = pwmf_fuse(w, mat2, use_inner_product=True).astype(np.int64)
        yp_el = pwmf_fuse(w, mat2, use_inner_product=False).astype(np.int64)
        assert np.array_equal(yp_in, yp_el)
        preds_out[paper_name] = yp_in
        rows[paper_name] = compute_metrics(y_test, yp_in)
        weights_used[paper_name] = {
            "members": members,
            "metric": "precision",
            "source_npz": "predictions.npz (final)",
            "raw_val_metric": raw_prec.tolist(),
            "softmax_weights": w.tolist(),
        }

    # 3. Tables 5-6: 2 balanced ResMiniNet models (ep75 per Table 10)
    for paper_name, key in [("Ankle-ResMiniNet-b", "ankle_resmininet_b"), ("Wrist-ResMiniNet-b", "wrist_resmininet_b")]:
        yp = np.argmax(rm_npz[f"ep75__{key}__test_logits"], axis=1).astype(np.int64)
        assert np.array_equal(yp, rm_npz[f"ep75__{key}__test_preds"])
        preds_out[paper_name] = yp
        rows[paper_name] = compute_metrics(y_test, yp)

    # 4. Tables 7-8: PWMF/RWMF/FWMF on 2 balanced ResMiniNet models (ep75)
    rm_members = ["ankle_resmininet_b", "wrist_resmininet_b"]
    rm_mat2 = np.stack([rm_npz[f"ep75__{m}__test_logits"] for m in rm_members], axis=0)
    for paper_name, metric_name, fn in [
        ("PWMF-ResMiniNet-a-w-b", "precision", precision_score),
        ("RWMF-ResMiniNet-a-w-b", "recall", recall_score),
        ("FWMF-ResMiniNet-a-w-b", "f1", f1_score),
    ]:
        raw_m = np.array(
            [
                fn(
                    y_val, np.argmax(rm_npz[f"ep75__{m}__val_logits"], axis=1),
                    labels=labels_all, average=None, zero_division=0,
                )
                for m in rm_members
            ],
            dtype=np.float64,
        )
        w = softmax(raw_m, axis=0)
        yp_in = pwmf_fuse(w, rm_mat2, use_inner_product=True).astype(np.int64)
        yp_el = pwmf_fuse(w, rm_mat2, use_inner_product=False).astype(np.int64)
        assert np.array_equal(yp_in, yp_el)
        preds_out[paper_name] = yp_in
        rows[paper_name] = compute_metrics(y_test, yp_in)
        weights_used[paper_name] = {
            "members": rm_members,
            "metric": metric_name,
            "source_npz": "resmininet_predictions.npz (ep75)",
            "raw_val_metric": raw_m.tolist(),
            "softmax_weights": w.tolist(),
        }

    # Save immutable paper-only predictions
    np.savez_compressed(RESULTS_DIR / "paper_pwmf_preds.npz", **preds_out)

    # Assemble structured paper tables (Tables 1, 3, 5, 6, 7, 8)
    base_params = comp["models"]["SimpleCNNResidual"]["parameters"]
    base_flops_64 = comp["models"]["SimpleCNNResidual"]["resolutions"]["64x64"]["analytical_flops_2x"]
    rm_params = comp["models"]["ResMiniNet"]["parameters"]
    rm_flops_64 = comp["models"]["ResMiniNet"]["resolutions"]["64x64"]["analytical_flops_2x"]

    paper_tables = {
        "source": "Sakka et al., IEEE Access 13, 209534-209555 (2025), DOI 10.1109/ACCESS.2025.3642079",
        "scope": "GOTOV paper tables only (Tables 1, 3, 5, 6, 7, 8). No non-paper baselines (e.g., equal fusion) included.",
        "original_notebook_sha256": orig_sha,
        "dataset": {"name": "GOTOV", "train_users": 12, "val_users": 4, "test_users": 4, "train_windows": int(len(base_npz["y_train"])), "val_windows": int(len(y_val)), "test_windows": int(len(y_test)), "classes": n_classes},
        "complexity": {
            "SimpleCNNResidual": {"params": base_params, "flops_64x64_2xmacs": base_flops_64, "macs_64x64": comp["models"]["SimpleCNNResidual"]["resolutions"]["64x64"]["analytical_macs"], "paper_printed_flops_M": 8.131},
            "ResMiniNet": {"params": rm_params, "flops_64x64_2xmacs": rm_flops_64, "macs_64x64": comp["models"]["ResMiniNet"]["resolutions"]["64x64"]["analytical_macs"], "paper_printed_flops_M": 3.769},
            "PWMF-ResMiniNet-a-w-b": {"params": 2 * rm_params, "flops_64x64_2xmacs_per_model": rm_flops_64, "flops_64x64_2xmacs_total": 2 * rm_flops_64, "paper_printed_flops_M": 3.769},
            "flops_16x16_diagnostic": {
                "SimpleCNNResidual": comp["models"]["SimpleCNNResidual"]["resolutions"]["16x16"]["analytical_flops_2x"],
                "ResMiniNet": comp["models"]["ResMiniNet"]["resolutions"]["16x16"]["analytical_flops_2x"],
            },
        },
        "Table_1": {name: {"reproduced": rows[name], "paper_pct": ref} for name, ref in PAPER_TABLE_1.items()},
        "Table_3": {name: {"reproduced": rows[name], "paper_pct": ref} for name, ref in PAPER_TABLE_3.items()},
        "Table_5": {
            "Ankle-base-b": {"reproduced_f1": rows["Ankle-balanced"]["macro_f1"], "params": base_params, "exact_flops_64x64": base_flops_64, "paper": PAPER_TABLE_5["Ankle-base-b"]},
            "Ankle-ResMiniNet-b": {"reproduced_f1": rows["Ankle-ResMiniNet-b"]["macro_f1"], "params": rm_params, "exact_flops_64x64": rm_flops_64, "paper": PAPER_TABLE_5["Ankle-ResMiniNet-b"]},
        },
        "Table_6": {
            "Wrist-base-b": {"reproduced_f1": rows["Wrist-balanced"]["macro_f1"], "params": base_params, "exact_flops_64x64": base_flops_64, "paper": PAPER_TABLE_6["Wrist-base-b"]},
            "Wrist-ResMiniNet-b": {"reproduced_f1": rows["Wrist-ResMiniNet-b"]["macro_f1"], "params": rm_params, "exact_flops_64x64": rm_flops_64, "paper": PAPER_TABLE_6["Wrist-ResMiniNet-b"]},
        },
        "Table_7": {name: {"reproduced": rows[name], "paper_pct": ref} for name, ref in PAPER_TABLE_7.items()},
        "Table_8": {name: {"reproduced": rows[name], "paper_pct": ref} for name, ref in PAPER_TABLE_8.items()},
        "fusion_weights": weights_used,
    }
    (RESULTS_DIR / "paper_tables.json").write_text(json.dumps(paper_tables, indent=2), encoding="utf-8")

    csv_lines = ["table,model_or_fusion,repro_acc_pct,repro_prec_pct,repro_rec_pct,repro_f1_pct,paper_f1_pct,delta_f1_pp"]
    for tname, tdict in [("Table 1", PAPER_TABLE_1), ("Table 3", PAPER_TABLE_3), ("Table 7", PAPER_TABLE_7), ("Table 8", PAPER_TABLE_8)]:
        for name, ref in tdict.items():
            r = rows[name]
            csv_lines.append(
                f"{tname},{name},{r['accuracy']*100:.2f},{r['macro_precision']*100:.2f},"
                f"{r['macro_recall']*100:.2f},{r['macro_f1']*100:.2f},{ref['f1']:.2f},{r['macro_f1']*100 - ref['f1']:+.2f}"
            )
    for tname, pairs in [
        ("Table 5", [("Ankle-base-b", "Ankle-balanced", 77.13), ("Ankle-ResMiniNet-b", "Ankle-ResMiniNet-b", 75.85)]),
        ("Table 6", [("Wrist-base-b", "Wrist-balanced", 73.51), ("Wrist-ResMiniNet-b", "Wrist-ResMiniNet-b", 71.28)]),
    ]:
        for label, rkey, pf1 in pairs:
            r = rows[rkey]
            csv_lines.append(
                f"{tname},{label},{r['accuracy']*100:.2f},{r['macro_precision']*100:.2f},"
                f"{r['macro_recall']*100:.2f},{r['macro_f1']*100:.2f},{pf1:.2f},{r['macro_f1']*100 - pf1:+.2f}"
            )
    (RESULTS_DIR / "paper_tables.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    # 5. Independent same-agent Counter / scalar-loop audit of ALL 15 unique paper rows
    yv_list = [int(v) for v in y_val]
    yt_list = [int(v) for v in y_test]
    max_metric_err = 0.0
    max_weight_err = 0.0
    decisions_checked = 0

    for paper_name, key in t1_map.items():
        tl = base_npz[f"final__{key}__test_logits"]
        yp_re = [int(np.argmax(tl[i])) for i in range(tl.shape[0])]
        assert yp_re == preds_out[paper_name].tolist()
        decisions_checked += len(yp_re)
        pm = pure_metrics(yt_list, yp_re, n_classes)
        for k in pm:
            err = abs(pm[k] - rows[paper_name][k])
            max_metric_err = max(max_metric_err, err)
            assert err < TOL

    for paper_name, winfo in weights_used.items():
        is_rm = paper_name.endswith("a-w-b")
        npz_src = rm_npz if is_rm else base_npz
        prefix_mode = "ep75" if is_rm else "final"
        metric_idx = {"precision": 0, "recall": 1, "f1": 2}[winfo["metric"]]
        members = winfo["members"]
        raw_re = []
        for m in members:
            vl = npz_src[f"{prefix_mode}__{m}__val_logits"]
            vp = [int(np.argmax(vl[i])) for i in range(vl.shape[0])]
            raw_re.append(pure_prf_per_class(yv_list, vp, n_classes)[metric_idx])
        w_re = pure_softmax_axis0(raw_re)
        for mi in range(len(members)):
            for ci in range(n_classes):
                er = abs(raw_re[mi][ci] - winfo["raw_val_metric"][mi][ci])
                ew = abs(w_re[mi][ci] - winfo["softmax_weights"][mi][ci])
                max_weight_err = max(max_weight_err, er, ew)
                assert er < TOL and ew < TOL
        logits_stack = np.stack([npz_src[f"{prefix_mode}__{m}__test_logits"] for m in members], axis=0)
        yp_re = pure_weighted_argmax(w_re, logits_stack)
        assert yp_re == preds_out[paper_name].tolist(), f"Decision mismatch on {paper_name}"
        decisions_checked += len(yp_re)
        pm = pure_metrics(yt_list, yp_re, n_classes)
        for k in pm:
            err = abs(pm[k] - rows[paper_name][k])
            max_metric_err = max(max_metric_err, err)
            assert err < TOL

    for paper_name, key in [("Ankle-ResMiniNet-b", "ankle_resmininet_b"), ("Wrist-ResMiniNet-b", "wrist_resmininet_b")]:
        tl = rm_npz[f"ep75__{key}__test_logits"]
        yp_re = [int(np.argmax(tl[i])) for i in range(tl.shape[0])]
        assert yp_re == preds_out[paper_name].tolist()
        decisions_checked += len(yp_re)
        pm = pure_metrics(yt_list, yp_re, n_classes)
        for k in pm:
            err = abs(pm[k] - rows[paper_name][k])
            max_metric_err = max(max_metric_err, err)
            assert err < TOL

    # 6. Verify FLOPs via FlopCounterMode = 0 error vs complexity_audit.json
    sys.path.insert(0, str(HERE))
    import reproduce as base_mod  # noqa: E402
    import reproduce_resmininet as rm_mod  # noqa: E402
    max_flop_err = 0
    for lbl, ctor in [("SimpleCNNResidual", lambda: base_mod.SimpleCNNResidual(16)), ("ResMiniNet", lambda: rm_mod.ResMiniNet(16))]:
        m = ctor().eval()
        for hw in (64, 16):
            with FlopCounterMode(display=False) as fc:
                with torch.no_grad():
                    _ = m(torch.zeros(1, 8, hw, hw))
            sv = comp["models"][lbl]["resolutions"][f"{hw}x{hw}"]["flop_counter_mode_flops"]
            max_flop_err = max(max_flop_err, abs(int(fc.get_total_flops()) - sv))
    assert max_flop_err == 0

    verif = {
        "status": "PASS",
        "review_type": "same-agent independent Counter, scalar-loop, and FlopCounterMode audit",
        "original_notebook_sha256_unchanged": orig_nb_unchanged,
        "unique_paper_rows_checked": len(rows),
        "test_decisions_checked": decisions_checked,
        "max_metric_abs_error": max_metric_err,
        "max_weight_abs_error": max_weight_err,
        "max_flop_abs_error": max_flop_err,
        "tolerance": TOL,
    }
    (HERE / "paper_tables_verification.json").write_text(json.dumps(verif, indent=2), encoding="utf-8")

    # Print formatted side-by-side summary
    print("PAPER-ONLY GOTOV VERIFICATION PASSED:")
    print(f"  Rows: {len(rows)} | Decisions: {decisions_checked:,} | max_metric_err={max_metric_err:.2e} | max_weight_err={max_weight_err:.2e} | max_flop_err={max_flop_err}")
    print("\n=== TABLE 1: Single-Modal Base Models (SimpleCNNResidual, 125,056 params) ===")
    for name, ref in PAPER_TABLE_1.items():
        r = rows[name]
        print(f"  {name:16s} | Repro F1={r['macro_f1']*100:5.2f}% (Acc {r['accuracy']*100:5.2f}%, P {r['macro_precision']*100:5.2f}%, R {r['macro_recall']*100:5.2f}%) | Paper F1={ref['f1']:5.2f}% | Δ={r['macro_f1']*100-ref['f1']:+5.2f}")
    print("\n=== TABLE 3: Base PWMF Configurations ===")
    for name, ref in PAPER_TABLE_3.items():
        r = rows[name]
        print(f"  {name:16s} | Repro F1={r['macro_f1']*100:5.2f}% (Acc {r['accuracy']*100:5.2f}%, P {r['macro_precision']*100:5.2f}%, R {r['macro_recall']*100:5.2f}%) | Paper F1={ref['f1']:5.2f}% | Δ={r['macro_f1']*100-ref['f1']:+5.2f}")
    print("\n=== TABLES 5 & 6: Lightweight ResMiniNet (30,416 params) vs Base (125,056 params) ===")
    for label, rkey, pf1, params, fl in [
        ("Ankle-base-b", "Ankle-balanced", 77.13, base_params, base_flops_64),
        ("Ankle-ResMiniNet-b", "Ankle-ResMiniNet-b", 75.85, rm_params, rm_flops_64),
        ("Wrist-base-b", "Wrist-balanced", 73.51, base_params, base_flops_64),
        ("Wrist-ResMiniNet-b", "Wrist-ResMiniNet-b", 71.28, rm_params, rm_flops_64),
    ]:
        print(f"  {label:18s} | Params={params:7,} | FLOPs@64={fl/1e6:7.3f}M | Repro F1={rows[rkey]['macro_f1']*100:5.2f}% | Paper F1={pf1:5.2f}% | Δ={rows[rkey]['macro_f1']*100-pf1:+5.2f}")
    print("\n=== TABLE 7: PWMF-2a-2w vs PWMF-ResMiniNet-a-w-b ===")
    for name, ref in PAPER_TABLE_7.items():
        r = rows[name]
        print(f"  {name:22s} | Repro F1={r['macro_f1']*100:5.2f}% (P {r['macro_precision']*100:5.2f}%, R {r['macro_recall']*100:5.2f}%) | Paper F1={ref['f1']:5.2f}% | Δ={r['macro_f1']*100-ref['f1']:+5.2f}")
    print("\n=== TABLE 8: PWMF vs RWMF vs FWMF (Lightweight ResMiniNet) ===")
    for name, ref in PAPER_TABLE_8.items():
        r = rows[name]
        print(f"  {name:22s} | Repro F1={r['macro_f1']*100:5.2f}% (P {r['macro_precision']*100:5.2f}%, R {r['macro_recall']*100:5.2f}%) | Paper F1={ref['f1']:5.2f}% | Δ={r['macro_f1']*100-ref['f1']:+5.2f}")


if __name__ == "__main__":
    main()
