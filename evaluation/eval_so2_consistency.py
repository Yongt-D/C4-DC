"""Evaluate 7-angle SO(2) arbitrary-heading accuracy and instance consistency.

Rotates each validation crop around its continuous center onto a scale-preserving,
stride-32 circumscribed canvas (preventing border clipping and downscaling blur),
maps predicted polygons back to canonical ``[0, W] x [0, H]`` via exact continuous
inverse rotation, and computes per-angle AP50/AP75 (All-15 / Dir-12 / Circ-3),
query mismatch ``E_0.25(theta)``, and 7-angle fixed-GT stability.
"""
from __future__ import annotations

import argparse
import gc
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from c4dc.geometry import (
    backmap_poly_continuous,
    backmap_rot90_rect,
    canvas_size_for_angle,
    forward_warp_matrix_cv2,
    selftest as geometry_selftest,
)
from evaluation.eval_c4_consistency import load_dataset_items
from evaluation.polygon_metrics import (
    compute_ap_from_preds,
    compute_fixed_gt_stability,
    compute_pair_correspondence,
    dominant_angle,
    poly_bounds,
    read_obb_file,
)


def _pack_so2_result(result, bm_fn, w: int, h: int) -> list[dict]:
    if result.obb is None or len(result.obb) == 0:
        return []
    polys = result.obb.xyxyxyxy.detach().cpu().numpy().astype(np.float64)
    polys = bm_fn(polys, w, h)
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


def infer_yolo_so2(
    weights: Path,
    items: list[dict],
    angles: list[float],
    imgsz_base: int = 1024,
    batch_size: int = 4,
    device: str = "0",
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 1000,
) -> dict[float, list[list[dict]]]:
    """Run constant-canvas inference per angle and back-map predictions continuously."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    angle_preds: dict[float, list[list[dict]]] = {deg: [] for deg in angles}

    def _prep(arg):
        img_path, h, w, deg, w_out, use_rot90, rot_k = arg
        im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if use_rot90:
            return np.ascontiguousarray(np.rot90(im, rot_k)) if rot_k else im
        M = forward_warp_matrix_cv2(h, w, deg, w_out)
        return cv2.warpAffine(
            im,
            M,
            (w_out, w_out),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114),
        )

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for deg in angles:
            w_out = canvas_size_for_angle(imgsz_base, deg)
            use_rot90 = abs(deg) < 1e-6 or abs(deg - 90.0) < 1e-6
            rot_k = 1 if abs(deg - 90.0) < 1e-6 else 0
            model.predictor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                imgs = list(
                    pool.map(
                        _prep,
                        [(it["img_path"], it["h"], it["w"], deg, w_out, use_rot90, rot_k) for it in chunk],
                    )
                )
                results = model.predict(
                    source=imgs,
                    imgsz=w_out,
                    batch=len(imgs),
                    conf=conf,
                    iou=iou,
                    max_det=max_det,
                    device=device,
                    verbose=False,
                )
                for it, res in zip(chunk, results):
                    w, h = it["w"], it["h"]
                    if use_rot90:
                        bm = lambda p, ww, hh, rk=rot_k: backmap_rot90_rect(p, hh, ww, rk)
                    else:
                        bm = lambda p, ww, hh, dd=deg, wo=w_out: backmap_poly_continuous(p, hh, ww, dd, wo)
                    angle_preds[deg].append(_pack_so2_result(res, bm, w, h))
            model.predictor = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    del model
    return angle_preds


def load_exported_so2(pred_root: Path, items: list[dict], angles: list[float]) -> dict[float, list[list[dict]]]:
    """Load pre-exported ``deg0/deg15/.../deg90`` prediction folders."""
    angle_preds: dict[float, list[list[dict]]] = {}
    for deg in angles:
        adir = pred_root / f"deg{int(round(deg))}"
        angle_preds[deg] = [read_obb_file(adir / f"{it['stem']}.txt", is_pred=True) for it in items]
    return angle_preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 7-angle SO(2) accuracy and instance consistency.")
    parser.add_argument("--selftest", action="store_true", help="Run SO(2) continuous back-mapping self-test.")
    parser.add_argument("--images", default="", help="Directory of validation images.")
    parser.add_argument("--labels", default="", help="Directory of YOLO-OBB labels.")
    parser.add_argument("--weights", default="", help="Ultralytics YOLO-OBB checkpoint (.pt).")
    parser.add_argument("--pred-root", default="", help="Alternative: pre-exported deg*/ prediction root.")
    parser.add_argument("--angles", default="0,15,30,45,60,75,90")
    parser.add_argument("--num-classes", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", default="so2_summary.json")
    args = parser.parse_args()

    if args.selftest:
        geometry_selftest()
        return

    if not args.images or not args.labels or (not args.weights and not args.pred_root):
        raise SystemExit("Provide --images, --labels, and either --weights or --pred-root.")

    angles = [float(x) for x in args.angles.split(",")]
    items, gt_counts = load_dataset_items(Path(args.images), Path(args.labels), args.num_classes)
    if args.weights:
        angle_preds = infer_yolo_so2(
            Path(args.weights), items, angles, imgsz_base=args.imgsz, batch_size=args.batch, device=args.device
        )
    else:
        angle_preds = load_exported_so2(Path(args.pred_root), items, angles)

    base_deg = angles[0]
    per_angle = {}
    for deg in angles:
        key = f"deg{int(round(deg))}"
        entry = {
            "deg": deg,
            "canvas_size": canvas_size_for_angle(args.imgsz, deg),
            "ap50": compute_ap_from_preds(items, angle_preds[deg], gt_counts, args.num_classes, match_iou=0.50),
            "ap75": compute_ap_from_preds(items, angle_preds[deg], gt_counts, args.num_classes, match_iou=0.75),
        }
        if abs(deg - base_deg) > 1e-6:
            entry["correspondence"] = compute_pair_correspondence(items, angle_preds[base_deg], angle_preds[deg])
        per_angle[key] = entry
        print(
            f"[eval_so2] deg={deg:4.1f}  W={entry['canvas_size']:4d}  "
            f"AP50={entry['ap50']['macro']:.4f}  AP75={entry['ap75']['macro']:.4f}  "
            f"Dir_AP75={entry['ap75']['dir_macro']:.4f}"
        )

    stab_all = compute_fixed_gt_stability(
        items, [angle_preds[d] for d in angles], num_classes=args.num_classes
    )
    summary = {
        "angles": angles,
        "n_images": len(items),
        "per_angle": per_angle,
        "fixed_gt_stability_all_angles": stab_all,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[eval_so2] {len(angles)}-angle R_stable={stab_all['R_stable_micro']*100:.2f}%  "
        f"R_flicker={stab_all['R_flicker_micro']*100:.2f}% -> {out_path}"
    )


if __name__ == "__main__":
    main()
