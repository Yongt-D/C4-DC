"""Full-scene stitched rotated-NMS & tile interior-vs-border consistency evaluator.

Verifies crop-level cross-view consistency on full reconstructed parent scenes
(e.g., 456 DOTA-v1.0 validation scenes) by:
  1. Stratifying crop detections into strict interior boxes (> border_margin_px
     from every tile edge) versus border-zone boxes.
  2. Mapping all four C4 views back into parent scene coordinates using standard
     DOTA tile offsets (`<scene>__<scale>__<x_off>___<y_off>`), applying class-wise
     rotated NMS, and measuring full-scene cross-view mismatch and polygon IoU.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from c4dc.geometry import inverse_rotate_points
from evaluation.polygon_metrics import angle_gap, dominant_angle, fast_iou, poly_bounds, read_obb_file

TILE_RE = re.compile(r"^(.+)__(\d+)__(\d+)___(\d+)$")


def rotated_nms_classwise(preds: list[dict], iou_thr: float) -> list[dict]:
    """Class-wise greedy exact-polygon rotated NMS."""
    by_cls: dict[int, list[dict]] = defaultdict(list)
    for p in preds:
        by_cls[p["cls"]].append(p)
    kept_all = []
    for plist in by_cls.values():
        plist.sort(key=lambda x: x["conf"], reverse=True)
        kept = []
        for cand in plist:
            cb = cand["bounds"]
            suppressed = False
            for kp in kept:
                kb = kp["bounds"]
                if cb[2] <= kb[0] or kb[2] <= cb[0] or cb[3] <= kb[1] or kb[3] <= cb[1]:
                    continue
                if fast_iou(cand, kp) >= iou_thr:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(cand)
        kept_all.extend(kept)
    return kept_all


def match_pair(
    q_list: list[dict], c_list: list[dict], iou_thr: float = 0.50
) -> list[tuple[dict, dict | None, float]]:
    """Greedy one-to-one class-wise matching by descending confidence."""
    q_by_cls: dict[int, list[dict]] = defaultdict(list)
    c_by_cls: dict[int, list[dict]] = defaultdict(list)
    for q in q_list:
        q_by_cls[q["cls"]].append(q)
    for c in c_list:
        c_by_cls[c["cls"]].append(c)

    matched_out: list[tuple[dict, dict | None, float]] = []
    for cid, qs in q_by_cls.items():
        qs.sort(key=lambda x: x["conf"], reverse=True)
        cs = c_by_cls.get(cid, [])
        used = [False] * len(cs)
        for q in qs:
            qb = q["bounds"]
            best_j, best_iou = -1, 0.0
            for j, c in enumerate(cs):
                if used[j]:
                    continue
                cb = c["bounds"]
                if qb[2] <= cb[0] or cb[2] <= qb[0] or qb[3] <= cb[1] or cb[3] <= qb[1]:
                    continue
                ov = fast_iou(q, c)
                if ov >= iou_thr and ov > best_iou:
                    best_iou, best_j = ov, j
            if best_j >= 0:
                used[best_j] = True
                matched_out.append((q, cs[best_j], best_iou))
            else:
                matched_out.append((q, None, 0.0))
    return matched_out


def summarize_matches(
    view_matches: list[list[tuple[dict, dict | None, float]]],
    num_classes: int,
    filter_fn=None,
) -> dict:
    """Summarize macro and micro mismatch rate, matched IoU, |dtheta|, and |dc|."""
    per_view = []
    for vm in view_matches:
        cls_tot = np.zeros(num_classes, dtype=np.int64)
        cls_unm = np.zeros(num_classes, dtype=np.int64)
        cls_iou: list[list[float]] = [[] for _ in range(num_classes)]
        cls_ang: list[list[float]] = [[] for _ in range(num_classes)]
        cls_dc: list[list[float]] = [[] for _ in range(num_classes)]
        all_iou = []
        for q, m, ov in vm:
            if filter_fn is not None and not filter_fn(q):
                continue
            cid = q["cls"]
            if not (0 <= cid < num_classes):
                continue
            cls_tot[cid] += 1
            if m is None:
                cls_unm[cid] += 1
            else:
                da = angle_gap(q["angle"], m["angle"])
                dc = abs(q["conf"] - m["conf"])
                cls_iou[cid].append(ov)
                cls_ang[cid].append(da)
                cls_dc[cid].append(dc)
                all_iou.append(ov)
        valid_c = [c for c in range(num_classes) if cls_tot[c] > 0]
        per_view.append({
            "n_queries": int(cls_tot.sum()),
            "E025_macro": float(np.mean([cls_unm[c] / cls_tot[c] for c in valid_c])) if valid_c else 0.0,
            "E025_micro": float(cls_unm.sum() / cls_tot.sum()) if cls_tot.sum() > 0 else 0.0,
            "IoU_macro": float(np.mean([np.mean(cls_iou[c]) for c in valid_c if cls_iou[c]])) if any(cls_iou) else 0.0,
            "IoU_micro": float(np.mean(all_iou)) if all_iou else 0.0,
            "dAng_macro": float(np.mean([np.mean(cls_ang[c]) for c in valid_c if cls_ang[c]])) if any(cls_ang) else 0.0,
            "dConf_macro": float(np.mean([np.mean(cls_dc[c]) for c in valid_c if cls_dc[c]])) if any(cls_dc) else 0.0,
        })
    return {
        "n_queries": per_view[0]["n_queries"],
        "E025_macro": float(np.mean([v["E025_macro"] for v in per_view])),
        "E025_micro": float(np.mean([v["E025_micro"] for v in per_view])),
        "IoU_macro": float(np.mean([v["IoU_macro"] for v in per_view])),
        "IoU_micro": float(np.mean([v["IoU_micro"] for v in per_view])),
        "dAng_macro": float(np.mean([v["dAng_macro"] for v in per_view])),
        "dConf_macro": float(np.mean([v["dConf_macro"] for v in per_view])),
    }


def _pack_pixel_preds(result, k: int, w: int, h: int, border_margin_px: float) -> list[dict]:
    if result.obb is None or len(result.obb) == 0:
        return []
    polys = result.obb.xyxyxyxy.detach().cpu().numpy().astype(np.float64)
    polys = inverse_rotate_points(polys, k, w, h)
    polys[..., 0] = np.clip(polys[..., 0], 0.0, float(w))
    polys[..., 1] = np.clip(polys[..., 1], 0.0, float(h))
    clss = result.obb.cls.detach().cpu().numpy().astype(int)
    confs = result.obb.conf.detach().cpu().numpy().astype(np.float64)
    out = []
    for cid, cf, poly in zip(clss, confs, polys):
        pts = [(float(poly[i, 0]), float(poly[i, 1])) for i in range(4)]
        xs, ys = poly[:, 0], poly[:, 1]
        is_border = bool(
            (xs.min() < border_margin_px)
            or (ys.min() < border_margin_px)
            or (xs.max() > w - border_margin_px)
            or (ys.max() > h - border_margin_px)
        )
        out.append({
            "cls": int(cid),
            "conf": float(cf),
            "poly": pts,
            "bounds": poly_bounds(pts),
            "angle": dominant_angle(pts),
            "is_border": is_border,
        })
    return out


def selftest() -> None:
    p1 = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    p2 = [(1.0, 0.0), (11.0, 0.0), (11.0, 10.0), (1.0, 10.0)]
    d1 = {"cls": 0, "conf": 0.9, "poly": p1, "bounds": poly_bounds(p1), "angle": 0.0, "is_border": False}
    d2 = {"cls": 0, "conf": 0.8, "poly": p2, "bounds": poly_bounds(p2), "angle": 0.0, "is_border": False}
    assert fast_iou(d1, d2) > 0.8
    assert len(rotated_nms_classwise([d1, d2], 0.45)) == 1
    assert len(match_pair([d1], [d2], 0.50)) == 1
    print("[evaluation.eval_scene_stitched] ALL SELFTESTS PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-scene stitched NMS & border-zone consistency evaluation.")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--images", default="")
    parser.add_argument("--labels", default="")
    parser.add_argument("--weights", default="")
    parser.add_argument("--num-classes", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--border-margin-px", type=float, default=16.0)
    parser.add_argument("--nms-thrs", default="0.45,0.50")
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", default="scene_stitched_summary.json")
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return

    if not args.images or not args.labels or not args.weights:
        raise SystemExit("Provide --images, --labels, and --weights.")

    from ultralytics import YOLO

    img_dir, lbl_dir = Path(args.images), Path(args.labels)
    items = []
    for lp in sorted(lbl_dir.glob("*.txt")):
        if not read_obb_file(lp, is_pred=False):
            continue
        ip = img_dir / f"{lp.stem}.png"
        if not ip.is_file():
            ip = img_dir / f"{lp.stem}.jpg"
        m = TILE_RE.match(lp.stem)
        if not ip.is_file() or m is None:
            continue
        with Image.open(ip) as pim:
            w, h = pim.size
        items.append({
            "stem": lp.stem,
            "scene": m.group(1),
            "x_off": int(m.group(3)),
            "y_off": int(m.group(4)),
            "w": w,
            "h": h,
            "img_path": ip,
        })

    model = YOLO(str(args.weights))
    views_preds: list[list[list[dict]]] = [[] for _ in range(4)]
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(items), args.batch):
            chunk = items[start : start + args.batch]
            raw_imgs = list(pool.map(lambda p: cv2.imread(str(p), cv2.IMREAD_COLOR), [it["img_path"] for it in chunk]))
            for k in range(4):
                imgs = [np.ascontiguousarray(np.rot90(im, k)) if k else im for im in raw_imgs]
                results = model.predict(
                    source=imgs,
                    imgsz=args.imgsz,
                    batch=len(imgs),
                    conf=args.conf,
                    iou=0.7,
                    max_det=300,
                    half=torch.cuda.is_available(),
                    device=args.device,
                    verbose=False,
                )
                for it, res in zip(chunk, results):
                    views_preds[k].append(_pack_pixel_preds(res, k, it["w"], it["h"], args.border_margin_px))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    crop_matches = [[] for _ in range(3)]
    for img_i in range(len(items)):
        q0 = views_preds[0][img_i]
        for v_idx, k in enumerate((1, 2, 3)):
            crop_matches[v_idx].extend(match_pair(q0, views_preds[k][img_i], iou_thr=0.50))

    scene_raw: dict[str, list[list[dict]]] = defaultdict(lambda: [[] for _ in range(4)])
    for img_i, it in enumerate(items):
        sc = it["scene"]
        xo, yo = float(it["x_off"]), float(it["y_off"])
        for k in range(4):
            for p in views_preds[k][img_i]:
                gpts = [(x + xo, y + yo) for (x, y) in p["poly"]]
                scene_raw[sc][k].append({
                    "cls": p["cls"],
                    "conf": p["conf"],
                    "poly": gpts,
                    "bounds": poly_bounds(gpts),
                    "angle": p["angle"],
                })

    scene_results = {}
    for nms_thr in [float(x) for x in args.nms_thrs.split(",")]:
        sc_matches = [[] for _ in range(3)]
        for sc in sorted(scene_raw.keys()):
            stitched = [rotated_nms_classwise(scene_raw[sc][k], iou_thr=nms_thr) for k in range(4)]
            for v_idx, k in enumerate((1, 2, 3)):
                sc_matches[v_idx].extend(match_pair(stitched[0], stitched[k], iou_thr=0.50))
        scene_results[f"nms_{nms_thr:.2f}"] = summarize_matches(sc_matches, args.num_classes)

    result = {
        "n_crops": len(items),
        "n_scenes": len(scene_raw),
        "border_margin_px": args.border_margin_px,
        "crop_all": summarize_matches(crop_matches, args.num_classes),
        "crop_interior": summarize_matches(crop_matches, args.num_classes, filter_fn=lambda q: not q["is_border"]),
        "crop_border": summarize_matches(crop_matches, args.num_classes, filter_fn=lambda q: q["is_border"]),
        "scene_stitched": scene_results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[eval_scene_stitched] scenes={len(scene_raw)} | "
        f"crop={result['crop_all']['E025_macro']*100:.2f}% "
        f"(interior={result['crop_interior']['E025_macro']*100:.2f}%, "
        f"border={result['crop_border']['E025_macro']*100:.2f}%) -> {out_path}"
    )


if __name__ == "__main__":
    main()
