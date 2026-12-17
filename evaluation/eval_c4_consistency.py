"""Evaluate 4-view C4 accuracy, symmetry contrasts, correspondence, and fixed-GT stability.

Runs exact continuous-inverse (``S - y``) four-view inference for an Ultralytics
YOLO-OBB checkpoint (or scores pre-exported ``r0/r90/r180/r270`` prediction folders)
and reports:
  - Exact-polygon AP50 & AP75 (macro and instance-weighted) + contrasts (C, H, Q, T)
  - Query-centered cross-view correspondence (E_0.25, E_0.25^TP, E_0.001, IoU, |dtheta|, |dc|)
  - Fixed-ground-truth 4-view stability (R_stable, R_flicker, R_miss, FP/img)
"""
from __future__ import annotations

import argparse
import gc
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from c4dc.geometry import inverse_rotate_points, inverse_rotate_points_pixel_index
from evaluation.polygon_metrics import (
    compute_ap_from_preds,
    compute_c4_orthogonal_modes,
    compute_fixed_gt_stability,
    compute_pair_correspondence,
    dominant_angle,
    poly_bounds,
    read_obb_file,
)

C4_VIEWS = ("r0", "r90", "r180", "r270")


def load_dataset_items(images_dir: Path, labels_dir: Path, num_classes: int) -> tuple[list[dict], dict[int, int]]:
    """Load labeled validation crops and ground-truth polygons."""
    items = []
    gt_counts = {c: 0 for c in range(num_classes)}
    for lp in sorted(labels_dir.glob("*.txt")):
        gts = read_obb_file(lp, is_pred=False)
        if not gts:
            continue
        ip = images_dir / f"{lp.stem}.png"
        if not ip.is_file():
            ip = images_dir / f"{lp.stem}.jpg"
        if not ip.is_file():
            continue
        with Image.open(ip) as pim:
            w, h = pim.size
        by_cls: dict[int, list[dict]] = defaultdict(list)
        for g in gts:
            cid = int(g["cls"])
            if 0 <= cid < num_classes:
                gt_counts[cid] += 1
                by_cls[cid].append(g)
        items.append({
            "stem": lp.stem,
            "img_path": ip,
            "w": w,
            "h": h,
            "gts_by_cls": dict(by_cls),
        })
    return items, gt_counts


def _pack_yolo_result(result, k: int, w: int, h: int, backmap_mode: str) -> list[dict]:
    if result.obb is None or len(result.obb) == 0:
        return []
    polys = result.obb.xyxyxyxy.detach().cpu().numpy().astype(np.float64)
    bm_fn = inverse_rotate_points if backmap_mode == "continuous" else inverse_rotate_points_pixel_index
    polys = bm_fn(polys, k, w, h)
    polys[..., 0] = np.clip(polys[..., 0] / float(w), 0.0, 1.0)
    polys[..., 1] = np.clip(polys[..., 1] / float(h), 0.0, 1.0)
    clss = result.obb.cls.detach().cpu().numpy().astype(int)
    confs = result.obb.conf.detach().cpu().numpy().astype(np.float64)
    out = []
    for cid, cf, poly in zip(clss, confs, polys):
        pts = [(float(poly[i, 0]), float(poly[i, 1])) for i in range(4)]
        out.append({
            "cls": int(cid),
            "conf": float(cf),
            "poly": pts,
            "bounds": poly_bounds(pts),
            "angle": dominant_angle(pts),
        })
    return out


def infer_yolo_c4(
    weights: Path,
    items: list[dict],
    imgsz: int = 1024,
    batch_size: int = 8,
    device: str = "0",
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 1000,
    backmap_mode: str = "continuous",
) -> list[list[list[dict]]]:
    """Run four-view exact C4 inference and map predictions back into canonical ``[0, 1]^2``."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    views_preds: list[list[list[dict]]] = [[] for _ in range(4)]
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            raw_imgs = list(pool.map(lambda p: cv2.imread(str(p), cv2.IMREAD_COLOR), [it["img_path"] for it in chunk]))
            for k in range(4):
                imgs = [np.ascontiguousarray(np.rot90(im, k)) if k else im for im in raw_imgs]
                results = model.predict(
                    source=imgs,
                    imgsz=imgsz,
                    batch=len(imgs),
                    conf=conf,
                    iou=iou,
                    max_det=max_det,
                    device=device,
                    verbose=False,
                )
                for it, res in zip(chunk, results):
                    views_preds[k].append(_pack_yolo_result(res, k, it["w"], it["h"], backmap_mode))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return views_preds


def load_exported_c4(pred_root: Path, items: list[dict]) -> list[list[list[dict]]]:
    """Load pre-exported normalized ``r0/r90/r180/r270`` predictions (e.g., from MMRotate)."""
    views_preds: list[list[list[dict]]] = [[] for _ in range(4)]
    for k, vname in enumerate(C4_VIEWS):
        vdir = pred_root / vname
        for it in items:
            views_preds[k].append(read_obb_file(vdir / f"{it['stem']}.txt", is_pred=True))
    return views_preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 4-view C4 AP, correspondence, and fixed-GT stability.")
    parser.add_argument("--images", required=True, help="Directory of validation images.")
    parser.add_argument("--labels", required=True, help="Directory of YOLO-OBB ground-truth labels.")
    parser.add_argument("--weights", default="", help="Ultralytics YOLO-OBB checkpoint (.pt).")
    parser.add_argument("--pred-root", default="", help="Alternative: pre-exported r0/r90/r180/r270 directory.")
    parser.add_argument("--num-classes", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--backmap-mode", choices=["continuous", "pixel_index"], default="continuous")
    parser.add_argument("--out", required=True, help="Output summary JSON path.")
    args = parser.parse_args()

    if not args.weights and not args.pred_root:
        raise SystemExit("Provide either --weights (YOLO checkpoint) or --pred-root (exported predictions).")

    items, gt_counts = load_dataset_items(Path(args.images), Path(args.labels), args.num_classes)
    if not items:
        raise SystemExit("No matched image/label pairs found.")

    if args.weights:
        views_preds = infer_yolo_c4(
            Path(args.weights),
            items,
            imgsz=args.imgsz,
            batch_size=args.batch,
            device=args.device,
            backmap_mode=args.backmap_mode,
        )
    else:
        views_preds = load_exported_c4(Path(args.pred_root), items)

    ap50_per_view, ap75_per_view = {}, {}
    for k, vname in enumerate(C4_VIEWS):
        r50 = compute_ap_from_preds(items, views_preds[k], gt_counts, args.num_classes, match_iou=0.50)
        r75 = compute_ap_from_preds(items, views_preds[k], gt_counts, args.num_classes, match_iou=0.75)
        ap50_per_view[vname] = {int(c): v for c, v in r50["per_class"].items()}
        ap75_per_view[vname] = {int(c): v for c, v in r75["per_class"].items()}

    modes_50 = compute_c4_orthogonal_modes(ap50_per_view, gt_counts)
    modes_75 = compute_c4_orthogonal_modes(ap75_per_view, gt_counts)

    corr_by_view = {}
    for k, vname in zip((1, 2, 3), ("r90", "r180", "r270")):
        corr_by_view[vname] = compute_pair_correspondence(items, views_preds[0], views_preds[k])

    mean_corr = {}
    for tau_key in ("tau_0.25", "tau_0.1", "tau_0.05", "tau_0.001"):
        if tau_key not in corr_by_view["r90"]:
            continue
        mean_corr[tau_key] = {
            metric: float(np.mean([corr_by_view[v][tau_key][metric] for v in ("r90", "r180", "r270")]))
            for metric in corr_by_view["r90"][tau_key]
            if isinstance(corr_by_view["r90"][tau_key][metric], float)
        }

    fixed_gt = compute_fixed_gt_stability(items, views_preds, num_classes=args.num_classes)

    summary = {
        "n_images": len(items),
        "n_gt": int(sum(gt_counts.values())),
        "backmap_mode": args.backmap_mode,
        "ap50": modes_50,
        "ap75": modes_75,
        "correspondence_by_view": corr_by_view,
        "correspondence_mean3": mean_corr,
        "fixed_gt_stability": fixed_gt,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    m50 = modes_50["macro"]
    m75 = modes_75["macro"]
    c25 = mean_corr["tau_0.25"]
    print(
        f"[eval_c4] AP50_m={m50['AP_mean4']:.4f}  AP50_iw={modes_50['instw']['AP_mean4']:.4f}  "
        f"AP75_m={m75['AP_mean4']:.4f}  E025={c25['unmatched_macro']*100:.2f}%  "
        f"E025_TP={c25['unmatched_tp_macro']*100:.2f}%  IoU={c25['mean_iou_macro']:.4f}  "
        f"R_stable={fixed_gt['R_stable_micro']*100:.2f}%  R_flicker={fixed_gt['R_flicker_micro']*100:.2f}%"
    )
    print(f"[eval_c4] Saved summary -> {out_path}")


if __name__ == "__main__":
    main()
