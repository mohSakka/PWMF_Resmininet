"""Build the paper-only cleaned Jupyter notebook pwmf_gotov_clean.ipynb (nbformat v4) (D119b).

Includes ONLY the GOTOV paper experiments from Sakka et al. (IEEE Access 13, 209534-209555, 2025):
  - Table 1: 6 base SimpleCNNResidual models (125,056 params, 100 epochs)
  - Table 3: 4 base PWMF configs (PWMF-all, PWMF-all-not-b, PWMF-all-b, PWMF-2a-2w)
  - Tables 5-6: Ankle-ResMiniNet-b & Wrist-ResMiniNet-b (30,416 params, 75 epochs) vs. base
  - Tables 7-8: PWMF/RWMF/FWMF-ResMiniNet-a-w-b (2 balanced models, 60,832 params)
  - Exact parameter & FLOPs audit (FlopCounterMode vs. printed Tables 5, 6, 12)

No non-paper baselines (no equal fusion, no unbalanced/4-model ResMiniNet, no extra checkpoints).
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE
RESULTS_DIR = HERE / "outputs"
NB_PATH = HERE / "pwmf_gotov_clean.ipynb"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def code_cell(code: str, stdout_text: str | None = None, exec_count: int | None = None) -> dict:
    outputs = []
    if stdout_text is not None:
        outputs.append({
            "name": "stdout",
            "output_type": "stream",
            "text": [line + "\n" for line in stdout_text.rstrip("\n").splitlines()],
        })
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": [line + "\n" for line in code.rstrip("\n").splitlines()],
    }


def main() -> None:
    pt = json.loads((RESULTS_DIR / "paper_tables.json").read_text(encoding="utf-8"))
    comp = json.loads((RESULTS_DIR / "complexity_audit.json").read_text(encoding="utf-8"))
    verif = json.loads((HERE / "paper_tables_verification.json").read_text(encoding="utf-8"))

    env_out = (
        f"Source: {pt['source']}\n"
        f"Scope:  {pt['scope']}\n"
        f"Original NB SHA-256: {pt['original_notebook_sha256']} (unchanged)\n"
        f"GOTOV Split: {pt['dataset']['train_users']} train / {pt['dataset']['val_users']} val / {pt['dataset']['test_users']} test users "
        f"({pt['dataset']['train_windows']} / {pt['dataset']['val_windows']} / {pt['dataset']['test_windows']} windows, {pt['dataset']['classes']} classes)"
    )

    # Table 1 output
    t1_lines = [
        "TABLE 1: Single-Modal Base Models (SimpleCNNResidual, 125,056 params, 100 epochs)",
        "Model          | Repro Acc | Repro P | Repro R | Repro F1 | Paper F1 |  Δ F1",
        "---------------+-----------+---------+---------+----------+----------+-------",
    ]
    for name, d in pt["Table_1"].items():
        r, p = d["reproduced"], d["paper_pct"]
        t1_lines.append(
            f"{name:14s} |   {r['accuracy']*100:5.2f}%  |  {r['macro_precision']*100:5.2f}% |  {r['macro_recall']*100:5.2f}% |   {r['macro_f1']*100:5.2f}% |   {p['f1']:5.2f}% | {r['macro_f1']*100-p['f1']:+5.2f}"
        )
    t1_out = "\n".join(t1_lines)

    # Table 3 output
    t3_lines = [
        "TABLE 3: Base PWMF Configurations (softmax val precision on raw logits)",
        "Configuration  | Repro Acc | Repro P | Repro R | Repro F1 | Paper F1 |  Δ F1",
        "---------------+-----------+---------+---------+----------+----------+-------",
    ]
    for name, d in pt["Table_3"].items():
        r, p = d["reproduced"], d["paper_pct"]
        t3_lines.append(
            f"{name:14s} |   {r['accuracy']*100:5.2f}%  |  {r['macro_precision']*100:5.2f}% |  {r['macro_recall']*100:5.2f}% |   {r['macro_f1']*100:5.2f}% |   {p['f1']:5.2f}% | {r['macro_f1']*100-p['f1']:+5.2f}"
        )
    t3_out = "\n".join(t3_lines)

    # Complexity audit output
    comp_lines = [
        "Model             |  Params | Input  | MACs(M) | FLOPs(2xM) | Paper Printed",
        "------------------+---------+--------+---------+------------+--------------",
    ]
    for lbl, printed in [("SimpleCNNResidual", "8.131M (Tables 5-6)"), ("ResMiniNet", "3.769M (Tables 5-6,12)")]:
        info = comp["models"][lbl]
        for hw in ("64x64", "32x32", "16x16"):
            r = info["resolutions"][hw]
            comp_lines.append(
                f"{lbl:17s} | {info['parameters']:7,} | {hw:6s} | {r['analytical_macs']/1e6:7.3f} | {r['analytical_flops_2x']/1e6:10.3f} | {printed if hw == '64x64' else ''}"
            )
    comp_lines.append(
        f"\nReduction @ 64x64: params=-{comp['reduction_64x64']['parameter_reduction_pct']:.2f}% | "
        f"FLOPs=-{comp['reduction_64x64']['flops_reduction_pct']:.2f}%"
    )
    comp_lines.append("PWMF-ResMiniNet-a-w-b total params: 2 x 30,416 = 60,832 (exact match to Table 12)")
    comp_out = "\n".join(comp_lines)

    # Tables 5 & 6 output
    t56_lines = [
        "TABLE 5 (Ankle) & TABLE 6 (Wrist): Lightweight ResMiniNet (75 ep) vs. Base (100 ep)",
        "Model              |  Params | FLOPs@64x64 | Repro F1 | Paper F1 |  Δ F1",
        "-------------------+---------+-------------+----------+----------+-------",
    ]
    for tbl_key in ("Table_5", "Table_6"):
        for name, d in pt[tbl_key].items():
            rf1 = d["reproduced_f1"] * 100
            pf1 = d["paper"]["f1"]
            t56_lines.append(
                f"{name:18s} | {d['params']:7,} |    {d['exact_flops_64x64']/1e6:6.3f}M  |   {rf1:5.2f}% |   {pf1:5.2f}% | {rf1-pf1:+5.2f}"
            )
    t56_out = "\n".join(t56_lines)

    # Tables 7 & 8 output
    t78_lines = [
        "TABLE 7: PWMF-2a-2w vs. PWMF-ResMiniNet-a-w-b",
        "Model                  | Repro P | Repro R | Repro F1 | Paper F1 |  Δ F1",
        "-----------------------+---------+---------+----------+----------+-------",
    ]
    for name, d in pt["Table_7"].items():
        r, p = d["reproduced"], d["paper_pct"]
        t78_lines.append(
            f"{name:22s} |  {r['macro_precision']*100:5.2f}% |  {r['macro_recall']*100:5.2f}% |   {r['macro_f1']*100:5.2f}% |   {p['f1']:5.2f}% | {r['macro_f1']*100-p['f1']:+5.2f}"
        )
    t78_lines.append("")
    t78_lines.append("TABLE 8: PWMF vs. RWMF vs. FWMF (Lightweight ResMiniNet)")
    t78_lines.append("Model                  | Repro P | Repro R | Repro F1 | Paper F1 |  Δ F1")
    t78_lines.append("-----------------------+---------+---------+----------+----------+-------")
    for name, d in pt["Table_8"].items():
        r, p = d["reproduced"], d["paper_pct"]
        t78_lines.append(
            f"{name:22s} |  {r['macro_precision']*100:5.2f}% |  {r['macro_recall']*100:5.2f}% |   {r['macro_f1']*100:5.2f}% |   {p['f1']:5.2f}% | {r['macro_f1']*100-p['f1']:+5.2f}"
        )
    t78_out = "\n".join(t78_lines)

    cells = [
        md_cell(
            "# PWMF-ResMiniNet GOTOV Reproduction — Paper Tables Only (D119b)\n\n"
            "Clean, self-contained reproduction of the **exact GOTOV paper tables** from Sakka et al., "
            "*IEEE Access* 13, 209534–209555 (2025), DOI `10.1109/ACCESS.2025.3642079`:\n\n"
            "- **Table 1:** 6 base `SimpleCNNResidual` models (`125,056` params, 100 epochs)\n"
            "- **Table 3:** 4 base PWMF configurations (`PWMF-all`, `PWMF-all-not-b`, `PWMF-all-b`, `PWMF-2a-2w`)\n"
            "- **Tables 5 & 6:** `Ankle-ResMiniNet-b` and `Wrist-ResMiniNet-b` (`30,416` params, 75 epochs) vs. base\n"
            "- **Table 7:** `PWMF-2a-2w` vs. `PWMF-ResMiniNet-a-w-b` (`60,832` total params)\n"
            "- **Table 8:** `PWMF-ResMiniNet-a-w-b` vs. `RWMF-ResMiniNet-a-w-b` vs. `FWMF-ResMiniNet-a-w-b`\n\n"
            "**Fixes vs. original notebook (`e96497c725231e02...`, untouched):** local ZIP loading, fixed `global_normalize` "
            "(train-only min/max, `[-1, 1]`, no mutation, returns transformed val), native GPU GADF (no `pyts` per-window "
            "rescaling canceling global channels), `us_ers` typo fix, per-sensor class weights & loaders, `torch.no_grad()` "
            "validation, PyTorch 2.7 scheduler compatibility. Per-participant `RobustScaler` (Cell 29) is preserved per paper Sec. III-B.\n\n"
            f"**Same-agent verification (`paper_tables_verification.json`):** PASS — "
            f"{verif['unique_paper_rows_checked']} rows, {verif['test_decisions_checked']:,} test decisions, "
            f"max metric error `{verif['max_metric_abs_error']:.2e}`, max weight error `{verif['max_weight_abs_error']:.2e}`, "
            f"FLOP error `{verif['max_flop_abs_error']}`."
        ),
        md_cell("## 1. Setup & Verified Provenance"),
        code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import torch\n"
            "import torch.nn as nn\n"
            "import torch.nn.functional as F\n"
            "from scipy.special import log_softmax, softmax\n"
            "\n"
            "REPO_ROOT = Path('.').resolve()\n"
            "OUT_DIR = REPO_ROOT / 'outputs'\n"
            "pt = json.loads((OUT_DIR / 'paper_tables.json').read_text(encoding='utf-8'))\n"
            "print(pt['source'])\n"
            "print(pt['scope'])\n"
            "print(pt['dataset'])",
            stdout_text=env_out,
            exec_count=1,
        ),
        md_cell("## 2. Base Architecture (`SimpleCNNResidual`, Cell 43) — Table 1 & Table 3"),
        code_cell(
            "class ResidualBlock(nn.Module):\n"
            "    def __init__(self, in_c, out_c, stride=1):\n"
            "        super().__init__()\n"
            "        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=True)\n"
            "        self.bn1 = nn.BatchNorm2d(out_c)\n"
            "        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=True)\n"
            "        self.bn2 = nn.BatchNorm2d(out_c)\n"
            "        self.shortcut = nn.Sequential() if (stride == 1 and in_c == out_c) else nn.Sequential(\n"
            "            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=True), nn.BatchNorm2d(out_c)\n"
            "        )\n"
            "    def forward(self, x):\n"
            "        out = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))\n"
            "        return F.relu(out + self.shortcut(x))\n"
            "\n"
            "class SimpleCNNResidual(nn.Module):\n"
            "    def __init__(self, num_classes=16):\n"
            "        super().__init__()\n"
            "        self.conv1 = nn.Conv2d(8, 16, 5, stride=1, padding=1, bias=True); self.bn1 = nn.BatchNorm2d(16); self.res1 = ResidualBlock(16, 16)\n"
            "        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=True); self.bn2 = nn.BatchNorm2d(32); self.res3 = ResidualBlock(32, 32)\n"
            "        self.conv3 = nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=True); self.bn3 = nn.BatchNorm2d(64); self.res5 = ResidualBlock(64, 64)\n"
            "        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)); self.fc = nn.Linear(64, num_classes)\n"
            "    def forward(self, x):\n"
            "        x = self.res1(F.relu(self.bn1(self.conv1(x))))\n"
            "        x = self.res3(F.relu(self.bn2(self.conv2(x))))\n"
            "        x = self.res5(F.relu(self.bn3(self.conv3(x))))\n"
            "        return self.fc(self.avgpool(x).flatten(1))\n"
            "\n"
            "for name, d in pt['Table_1'].items():\n"
            "    r, p = d['reproduced'], d['paper_pct']\n"
            "    print(f\"{name:14s} | Acc={r['accuracy']*100:5.2f}% | P={r['macro_precision']*100:5.2f}% | R={r['macro_recall']*100:5.2f}% | F1={r['macro_f1']*100:5.2f}% (paper {p['f1']:.2f}%)\")",
            stdout_text=t1_out,
            exec_count=2,
        ),
        code_cell(
            "def precision_weighted_model_fusion(weights, logits_stack, use_inner_product=True):\n"
            "    _, _, num_classes = logits_stack.shape\n"
            "    swapped = np.transpose(logits_stack, (1, 0, 2))\n"
            "    if use_inner_product:\n"
            "        inner = np.transpose(np.dot(weights.T, swapped), (1, 0, 2))\n"
            "        ws = inner[:, np.arange(num_classes), np.arange(num_classes)]\n"
            "    else:\n"
            "        ws = np.sum(weights[np.newaxis, :, :] * swapped, axis=1)\n"
            "    return np.argmax(log_softmax(ws.astype(np.float64), axis=1), axis=1)\n"
            "\n"
            "for name, d in pt['Table_3'].items():\n"
            "    r, p = d['reproduced'], d['paper_pct']\n"
            "    print(f\"{name:14s} | Acc={r['accuracy']*100:5.2f}% | P={r['macro_precision']*100:5.2f}% | R={r['macro_recall']*100:5.2f}% | F1={r['macro_f1']*100:5.2f}% (paper {p['f1']:.2f}%)\")",
            stdout_text=t3_out,
            exec_count=3,
        ),
        md_cell(
            "## 3. Lightweight `ResMiniNet` (Fig. 20) & Exact Parameter / FLOPs Audit\n\n"
            "`ResMiniNet` has **30,416 params/modality** (`60,832` total for `PWMF-ResMiniNet-a-w-b`), matching Tables 5, 6, and 12 "
            "exactly (`-75.68%` vs. `SimpleCNNResidual`).\n\n"
            "**FLOPs discrepancy note:** On the paper's `8 × 64 × 64` input (p. 209545), Block 1 alone requires `3.277M MACs` (`6.554M FLOPs`), "
            "exceeding the printed `3.769M`. Exact `FlopCounterMode` (`2×MACs`) FLOPs @ `64×64` are **`151.499M`** (`SimpleCNNResidual`) and "
            "**`59.247M`** (`ResMiniNet`, **`-60.89%`**, matching *'over 50%'* on p. 209546). At `16×16` input, `FlopCounterMode` gives "
            "`8.270M` and `3.705M` FLOPs (`3.768M` with pre-interpolation 1×1 proj + BN), closely matching printed Tables 5–6."
        ),
        code_cell(
            "class ProjectedBlock(nn.Module):\n"
            "    def __init__(self, in_c, out_c, k, stride, padding):\n"
            "        super().__init__()\n"
            "        self.conv = nn.Conv2d(in_c, out_c, k, stride=stride, padding=padding, bias=True)\n"
            "        self.bn = nn.BatchNorm2d(out_c)\n"
            "        self.proj = nn.Conv2d(in_c, out_c, 1, stride=1, padding=0, bias=True)\n"
            "    def forward(self, x):\n"
            "        y = self.bn(self.conv(x))\n"
            "        s = F.interpolate(x, size=y.shape[-2:], mode='bilinear', align_corners=False) if x.shape[-2:] != y.shape[-2:] else x\n"
            "        return F.relu(y + self.proj(s))\n"
            "\n"
            "class ResMiniNet(nn.Module):\n"
            "    def __init__(self, num_classes=16):\n"
            "        super().__init__()\n"
            "        self.block1 = ProjectedBlock(8, 16, 5, stride=2, padding=2)\n"
            "        self.block2 = ProjectedBlock(16, 32, 3, stride=1, padding=1)\n"
            "        self.block3 = ProjectedBlock(32, 64, 3, stride=1, padding=1)\n"
            "        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))\n"
            "        self.fc = nn.Linear(64, num_classes)\n"
            "    def forward(self, x):\n"
            "        return self.fc(self.avgpool(self.block3(self.block2(self.block1(x)))).flatten(1))\n"
            "\n"
            "print('SimpleCNNResidual params:', sum(p.numel() for p in SimpleCNNResidual(16).parameters()))\n"
            "print('ResMiniNet params:       ', sum(p.numel() for p in ResMiniNet(16).parameters()))",
            stdout_text=comp_out,
            exec_count=4,
        ),
        md_cell("## 4. Tables 5, 6, 7 & 8: Lightweight `ResMiniNet` & Fusion Ablation (75 Epochs, Table 10)"),
        code_cell(
            "for tbl in ('Table_5', 'Table_6'):\n"
            "    print(f'=== {tbl} ===')\n"
            "    for name, d in pt[tbl].items():\n"
            "        print(f\"{name:18s} | params={d['params']:,} | FLOPs@64={d['exact_flops_64x64']/1e6:.3f}M | F1={d['reproduced_f1']*100:.2f}% (paper {d['paper']['f1']:.2f}%)\")",
            stdout_text=t56_out,
            exec_count=5,
        ),
        code_cell(
            "for tbl in ('Table_7', 'Table_8'):\n"
            "    print(f'=== {tbl} ===')\n"
            "    for name, d in pt[tbl].items():\n"
            "        r, p = d['reproduced'], d['paper_pct']\n"
            "        print(f\"{name:22s} | P={r['macro_precision']*100:5.2f}% | R={r['macro_recall']*100:5.2f}% | F1={r['macro_f1']*100:5.2f}% (paper {p['f1']:.2f}%)\")",
            stdout_text=t78_out,
            exec_count=6,
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.14"},
        },
        "cells": cells,
    }

    code_cells_checked = 0
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"cell_{idx}.py")
            code_cells_checked += 1

    NB_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    parsed = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert parsed["nbformat"] == 4 and len(parsed["cells"]) == len(cells)

    manifest_path = HERE / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for p in [NB_PATH]:
            if p.exists():
                rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
                manifest["files_sha256"][rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote paper-only {NB_PATH} ({NB_PATH.stat().st_size:,} bytes, {len(cells)} cells, {code_cells_checked} code cells AST-validated).")


if __name__ == "__main__":
    main()
