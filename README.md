# C4-DC: Relative-C4 Dense Consistency for Rotation-Consistent Oriented Object Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)](https://pytorch.org/)
[![Frameworks](https://img.shields.io/badge/Frameworks-Ultralytics%20%7C%20MMRotate-blue.svg)](#training)

Official PyTorch implementation of **"Beyond Aggregate AP: Diagnosing and Mitigating Rotation Inconsistency in Oriented Object Detectors"**  
*Yongtao Deng, Dajiang Lei, Liping Zhang\*, Jiaxin Li, Weisheng Li*  
School of Computer Science and Technology & Chongqing Key Laboratory of Image Cognition, Chongqing University of Posts and Telecommunications.

---

## Overview

<p align="center">
  <img src="assets/overview.png" width="95%" alt="C4-DC Framework Overview"/>
</p>

Flat aggregate Average Precision (AP) under image rotation does not guarantee stable individual detections: across standard rotation-augmented detectors on DOTA-v1.0 and SODA-A, **12%–17%** of canonical predictions disappear or fail to match after a right-angle turn, driven primarily by per-object confidence drift across the operating threshold.

**Relative-$C_4$ Dense Consistency (C4-DC)** mitigates cross-view prediction instability **with zero inference overhead**:
1. **Decoupled relative-$C_4$ view pairing**: Separates base rotation augmentation $a(x)$ (discrete $C_4$ or continuous $SO(2)$) from exact GPU right-angle pairing via `torch.rot90`.
2. **Offset-aware dense grid bijection & continuous box inversion**: Aligns multi-scale pyramid predictions across both cell-centered heads ($\delta = 0.5$, Ultralytics YOLO11-OBB) and grid-corner heads ($\delta = 0$, MMRotate RTMDet-R) using exact continuous coordinates ($S - y$), eliminating the $1\,$px bias of pixel-index inversion ($S - 1 - y$).
3. **Active-masked symmetric consistency**: Couples classification logits with symmetric Jeffreys divergence and oriented boxes with confidence-weighted Gaussian ProbIoU on active foreground/high-response anchors—without an EMA teacher, pseudo-labels, or extra test-time FLOPs.
4. **Gradient-ratio transfer**: Transfers consistency weights across architectures with different task-loss scales via a single 40-batch head gradient-norm ratio $\alpha = R_{\mathrm{tot}}^{\mathrm{ref}} / R_{\mathrm{tot}}^{\mathrm{target}}$ (no grid search).

---

## Main Results (DOTA-v1.0, 1024×1024)

### YOLO11n-OBB (3 paired seeds, single-pass inference: 2.66M params, 214.4 FPS on RTX 3090)

| Training Mode | $\mathrm{AP50}_{\mathrm{m}}$ | $\mathrm{AP75}_{\mathrm{m}}$ | $\overline{E}_{0.25}$ ↓ | $\overline{E}_{0.25}^{\mathrm{TP}}$ ↓ | Matched IoU ↑ | $R_{\mathrm{flicker}}^{\mathrm{micro}}$ (4-view) ↓ | $SO(2)$ $45^\circ$ AP50 | $E_{0.25}(45^\circ)$ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hr` (1-view cont. rot.) | 0.7042 | 0.3761 | 12.01% | 4.21% | 0.8489 | 7.53% | 0.7183 | 15.28% |
| `hr_2v` (2-view cont., $\lambda{=}0$) | 0.7131 | 0.4020 | 11.54% | 4.25% | 0.8588 | 7.41% | 0.7292 | 15.52% |
| `c4_1v` (1-view exact $C_4$) | 0.7069 | 0.4415 | 12.72% | 4.18% | 0.8634 | 7.54% | 0.6964 | — |
| `c4_2v` (2-view $C_4$, $\lambda{=}0$) | 0.7160 | 0.4667 | 12.26% | 4.34% | 0.8687 | 7.14% | 0.7113 | 23.57% |
| **`c4_cons` ($C_4$ + C4-DC)** | 0.7188 | **0.4758** | 6.55% | 2.80% | **0.9111** | **4.43%** | 0.7095 | 20.91% |
| **`hr_c4_cons` (cont. + C4-DC)** | **0.7225** | 0.4119 | **6.52%** | **2.61%** | 0.9028 | 4.48% | **0.7381** | **12.33%** |

### Cross-Architecture Validation: RTMDet-R-Tiny (MMRotate 1.0, $\delta=0$ grid-corner head, 36 epochs)

| Training Mode | $\lambda_{\mathrm{cls}} / \lambda_{\mathrm{box}}$ | $\mathrm{AP50}_{\mathrm{m}}$ | $\mathrm{AP50}_{\mathrm{iw}}$ | $\mathrm{AP75}_{\mathrm{m}}$ | $\overline{E}_{0.25}$ ↓ | $\overline{E}_{0.25}^{\mathrm{TP}}$ ↓ | Matched IoU ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rtmdet_hr` (official cont. rot.) | — | 0.7046 | 0.8176 | 0.4268 | 15.37% | 4.43% | 0.8511 |
| `rtmdet_c4_2v` (2-view $C_4$) | 0 / 0 | 0.7076 | 0.8077 | 0.4322 | 17.05% | 4.19% | 0.8541 |
| `rtmdet_c4_cons` (copied weights) | 1.00 / 2.00 | 0.6938 | 0.8111 | 0.4230 | **6.12%** | **1.95%** | **0.9278** |
| `rtmdet_c4_cons_gm` (grad-ratio scaled) | 0.43 / 0.86 | 0.7095 | 0.8062 | 0.4226 | 8.02% | 2.64% | 0.9039 |
| **`rtmdet_hr_c4_cons_gm` (cont. + C4-DC)** | **0.43 / 0.86** | **0.7144** | **0.8206** | **0.4461** | 6.98% | 1.98% | 0.9096 |

> **Full-scene stitched check (456 DOTA-v1.0 parent scenes, rotated NMS IoU 0.45):** Baselines retain 12.84%–13.40% cross-view mismatch after full-scene stitching (11.32%–11.35% strictly inside tiles), while `c4_cons` and `hr_c4_cons` reduce stitched mismatch by 46%–52% (to 6.50% and 7.20%).

---

## Repository Structure

```text
C4-DC/
├── assets/
│   └── overview.png                 # Paper Fig. 1 overview diagram
├── c4dc/
│   ├── __init__.py
│   ├── geometry.py                  # Continuous (S - y) vs. pixel-index C4 & SO(2) geometry
│   ├── yolo_trainer.py              # Ultralytics YOLO-OBB C4-DC trainer & hybrid50 patch
│   └── mmrotate_plugin.py           # MMRotate 1.0 C4DCRTMDet plugin (offset=0) & gradient calibration
├── evaluation/
│   ├── __init__.py
│   ├── polygon_metrics.py           # Exact polygon IoU, 101-pt AP, (C, H, Q, T), E_tau, R_stable
│   ├── eval_c4_consistency.py       # 4-view C4 accuracy, correspondence & fixed-GT stability
│   ├── eval_so2_consistency.py      # 7-angle SO(2) circumscribed-canvas accuracy & stability
│   ├── eval_scene_stitched.py       # Full-scene stitched rotated-NMS & interior/border check
│   └── export_rtmdet.py             # Continuous-inverse C4/SO(2) exporter for MMRotate checkpoints
├── configs/
│   ├── dota_v1_1024.yaml            # DOTA-v1.0 YOLO-OBB dataset config template
│   └── rtmdet_r_tiny_c4dc.py        # MMRotate 1.0 RTMDet-R-Tiny C4-DC config
├── requirements.txt
└── LICENSE
```

---

## Installation & Verification

```bash
pip install -r requirements.txt
```

Run the built-in self-tests (zero dataset download required) to verify continuous coordinate inversion, dense grid bijection ($\delta \in \{0.5, 0\}$), ProbIoU invariance, and exact-polygon metrics:

```bash
python -m c4dc.geometry
python -m evaluation.polygon_metrics
python -m evaluation.eval_scene_stitched --selftest
python -m c4dc.mmrotate_plugin --selftest --device cpu
python -m c4dc.yolo_trainer --selftest --device cpu
```

---

## Training

### 1. Ultralytics YOLO11-OBB (DOTA-v1.0 / SODA-A)

Update `configs/dota_v1_1024.yaml` with your local split dataset path, then launch any controlled training mode:

```bash
# Pure discrete C4 + C4-DC (highest canonical AP75 + low C4 mismatch)
python -m c4dc.yolo_trainer \
  --mode c4_cons \
  --model yolo11n-obb.pt \
  --data configs/dota_v1_1024.yaml \
  --epochs 100 --batch 8 --imgsz 1024 --seed 2027 --device 0 \
  --project runs/c4dc --name yolo11n_c4_cons_s2027

# Continuous base rotation + relative-C4 C4-DC (best all-angle SO(2) accuracy & stability)
python -m c4dc.yolo_trainer \
  --mode hr_c4_cons \
  --model yolo11n-obb.pt \
  --data configs/dota_v1_1024.yaml \
  --epochs 100 --batch 8 --imgsz 1024 --seed 2027 --device 0 \
  --project runs/c4dc --name yolo11n_hr_c4_cons_s2027
```

Supported `--mode` values: `hr`, `hvr`, `c4_1v`, `c4_2v`, `c4_cons`, `hr_2v`, `hr_c4_cons`, `hybrid50_c4_cons`.  
To reproduce the coordinate-inversion ablation, pass `--backmap-mode pixel_index`.

### 2. OpenMMLab MMRotate 1.0 (`RTMDet-R-Tiny`)

Ensure `mmengine`, `mmcv`, `mmdet`, and `mmrotate` (1.x) are installed, set `PYTHONPATH=.`, update `data_root` and `checkpoint` in [configs/rtmdet_r_tiny_c4dc.py](configs/rtmdet_r_tiny_c4dc.py), and run MMRotate's standard training entry point:

```bash
PYTHONPATH=. python /path/to/mmrotate/tools/train.py configs/rtmdet_r_tiny_c4dc.py
```

When porting C4-DC to a new detector head with a different task-loss scale, use `c4dc.mmrotate_plugin.compute_gradient_ratio` over ~40 batches under default weights `(1.0, 2.0)` to obtain the calibrated scalar $\alpha = R_{\mathrm{tot}}^{\mathrm{ref}} / R_{\mathrm{tot}}^{\mathrm{target}}$ (reference $R_{\mathrm{tot}}^{\mathrm{ref}} = 0.4013$).

---

## Evaluation

### 1. Four-View $C_4$ Accuracy, Symmetry Contrasts & Fixed-GT Stability

```bash
python -m evaluation.eval_c4_consistency \
  --weights runs/c4dc/yolo11n_c4_cons_s2027/weights/best.pt \
  --images /path/to/dota_v1_1024/images/val \
  --labels /path/to/dota_v1_1024/labels/val \
  --num-classes 15 --imgsz 1024 --device 0 \
  --out outputs/c4_eval.json
```

For MMRotate checkpoints, export continuous-inverse predictions first and pass `--pred-root`:

```bash
PYTHONPATH=. python -m evaluation.export_rtmdet \
  --config configs/rtmdet_r_tiny_c4dc.py \
  --checkpoint work_dirs/rtmdet_r_tiny_hr_c4_cons_gm/best_dota_mAP.pth \
  --images /path/to/dota_v1_1024/images/val \
  --mode c4 --out-root outputs/rtmdet_c4_preds

python -m evaluation.eval_c4_consistency \
  --pred-root outputs/rtmdet_c4_preds \
  --images /path/to/dota_v1_1024/images/val \
  --labels /path/to/dota_v1_1024/labels/val \
  --out outputs/rtmdet_c4_eval.json
```

### 2. Seven-Angle $SO(2)$ Arbitrary-Heading Probe

```bash
python -m evaluation.eval_so2_consistency \
  --weights runs/c4dc/yolo11n_hr_c4_cons_s2027/weights/best.pt \
  --images /path/to/dota_v1_1024/images/val \
  --labels /path/to/dota_v1_1024/labels/val \
  --angles 0,15,30,45,60,75,90 --device 0 \
  --out outputs/so2_eval.json
```

### 3. Full-Scene Stitched Rotated-NMS & Tile Border Stratification

```bash
python -m evaluation.eval_scene_stitched \
  --weights runs/c4dc/yolo11n_c4_cons_s2027/weights/best.pt \
  --images /path/to/dota_v1_1024/images/val \
  --labels /path/to/dota_v1_1024/labels/val \
  --border-margin-px 16 --nms-thrs 0.45,0.50 --device 0 \
  --out outputs/scene_stitched.json
```

---

## Citation

If you find this code or analysis helpful in your research, please consider citing:

```bibtex
@article{deng2026c4dc,
  title   = {Beyond Aggregate AP: Diagnosing and Mitigating Rotation Inconsistency in Oriented Object Detectors},
  author  = {Deng, Yongtao and Lei, Dajiang and Zhang, Liping and Li, Jiaxin and Li, Weisheng},
  journal = {Knowledge-Based Systems},
  year    = {2026},
  note    = {Under review}
}
```

## Acknowledgements

This codebase builds upon [Ultralytics](https://github.com/ultralytics/ultralytics) and [OpenMMLab MMRotate](https://github.com/open-mmlab/mmrotate). Public datasets [DOTA-v1.0](https://captain-whu.github.io/DOTA/) and [SODA-A](https://shaunyuan22.github.io/SODA/) are maintained by their respective authors.
