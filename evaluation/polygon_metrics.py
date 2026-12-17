"""Exact-polygon IoU, 101-point AP, symmetry-mode contrasts, and stability metrics.

Implements the evaluation definitions from Section 3 of the paper:
  - Exact Sutherland-Hodgman polygon clipping & IoU with AABB prefiltering
  - 101-point interpolated AP (macro, instance-weighted, Dir-12, Circ-3)
  - Invertible C4 symmetry-mode contrasts (C, H, Q) and orthogonal mode T = C - H/2
  - Query-centered correspondence (E_tau, E_tau^TP, IoU, |dtheta|, |dc|)
  - Fixed-ground-truth multi-view stability (R_stable, R_flicker, R_miss, FP/img)
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

# Circular categories in standard 15-class YOLO-OBB DOTA-v1.0 indexing:
#   2: storage-tank, 3: baseball-diamond, 12: roundabout
DEFAULT_CIRCULAR_CLASSES = (2, 3, 12)


def polygon_area(poly: list[tuple[float, float]]) -> float:
    """Unsigned area of a 2D polygon via the shoelace formula."""
    if len(poly) < 3:
        return 0.0
    area = 0.0
    n = len(poly)
    for i, (x1, y1) in enumerate(poly):
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _polygon_orientation(poly: list[tuple[float, float]]) -> float:
    signed = 0.0
    n = len(poly)
    for i, (x1, y1) in enumerate(poly):
        x2, y2 = poly[(i + 1) % n]
        signed += x1 * y2 - x2 * y1
    return 1.0 if signed >= 0.0 else -1.0


def _inside(
    point: tuple[float, float],
    edge_start: tuple[float, float],
    edge_end: tuple[float, float],
    orient: float,
) -> bool:
    x, y = point
    x1, y1 = edge_start
    x2, y2 = edge_end
    cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
    return orient * cross >= -1e-12


def _line_intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> tuple[float, float]:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-12:
        return p2
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return px, py


def polygon_clip(
    subject: list[tuple[float, float]], clip: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman convex polygon clipping."""
    output = list(subject)
    orient = _polygon_orientation(clip)
    n_clip = len(clip)
    for i, edge_start in enumerate(clip):
        edge_end = clip[(i + 1) % n_clip]
        input_list = output
        output = []
        if not input_list:
            break
        prev = input_list[-1]
        for curr in input_list:
            curr_in = _inside(curr, edge_start, edge_end, orient)
            prev_in = _inside(prev, edge_start, edge_end, orient)
            if curr_in:
                if not prev_in:
                    output.append(_line_intersection(prev, curr, edge_start, edge_end))
                output.append(curr)
            elif prev_in:
                output.append(_line_intersection(prev, curr, edge_start, edge_end))
            prev = curr
    return output


def polygon_iou(poly_a: list[tuple[float, float]], poly_b: list[tuple[float, float]]) -> float:
    """Exact intersection-over-union of two convex 2D polygons."""
    area_a = polygon_area(poly_a)
    area_b = polygon_area(poly_b)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    inter = polygon_area(polygon_clip(poly_a, poly_b))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def poly_bounds(poly: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    """Axis-aligned bounding box ``(xmin, ymin, xmax, ymax)`` of a polygon."""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def aabb_iou(
    bounds_a: tuple[float, float, float, float],
    bounds_b: tuple[float, float, float, float],
) -> float:
    """Axis-aligned bounding box IoU used as a fast prefilter."""
    ax1, ay1, ax2, ay2 = bounds_a
    bx1, by1, bx2, by2 = bounds_b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def fast_iou(item_a: dict, item_b: dict, aabb_prefilter: float = 0.05) -> float:
    """Exact polygon IoU accelerated by an AABB IoU prefilter."""
    if aabb_iou(item_a["bounds"], item_b["bounds"]) < aabb_prefilter:
        return 0.0
    return polygon_iou(item_a["poly"], item_b["poly"])


def dominant_angle(poly: list[tuple[float, float]]) -> float:
    """Orientation of the longest polygon edge, modulo pi in ``[0, pi)``."""
    best, best_len = 0.0, -1.0
    for i in range(4):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % 4]
        dx, dy = x2 - x1, y2 - y1
        length_sq = dx * dx + dy * dy
        if length_sq > best_len:
            best_len, best = length_sq, math.atan2(dy, dx)
    return best % math.pi


def angle_gap(angle_a: float, angle_b: float) -> float:
    """Smallest angular difference between two mod-pi orientations, in degrees ``[0, 90]``."""
    d = abs(angle_a - angle_b) % math.pi
    if d > math.pi / 2.0:
        d = math.pi - d
    return math.degrees(d)


def read_obb_file(path: Path, is_pred: bool = False, conf_min: float = 0.0) -> list[dict]:
    """Read YOLO-OBB label or prediction text file (``cls x1 y1 x2 y2 x3 y3 x4 y4 [conf]``)."""
    items: list[dict] = []
    if not path.exists():
        return items
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        cls = int(float(parts[0]))
        nums = [float(x) for x in parts[1:]]
        if len(nums) < 8:
            continue
        conf = nums[8] if (is_pred and len(nums) >= 9) else 1.0
        if is_pred and conf < conf_min:
            continue
        poly = [(nums[i], nums[i + 1]) for i in range(0, 8, 2)]
        items.append({
            "cls": cls,
            "poly": poly,
            "bounds": poly_bounds(poly),
            "conf": conf,
            "angle": dominant_angle(poly),
        })
    return items


def ap_from_pr(tp: np.ndarray, fp: np.ndarray, n_gt: int) -> float | None:
    """101-point interpolated Average Precision."""
    if n_gt <= 0:
        return None
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / max(n_gt, 1)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    ap = 0.0
    for thr in np.linspace(0.0, 1.0, 101):
        vals = precision[recall >= thr]
        ap += (float(vals.max()) if vals.size else 0.0) / 101.0
    return float(ap)


def compute_ap_from_preds(
    items: list[dict],
    view_preds: list[list[dict]],
    gt_counts: dict[int, int],
    num_classes: int,
    match_iou: float = 0.50,
    max_dets: int = 300,
    circular_classes: Iterable[int] = DEFAULT_CIRCULAR_CLASSES,
) -> dict:
    """Compute exact-polygon 101-point AP (macro, instance-weighted, per-class, Dir/Circ)."""
    pred_by_cls: list[list[tuple[int, float, dict]]] = [[] for _ in range(num_classes)]
    for img_idx, plist in enumerate(view_preds):
        top = sorted(plist, key=lambda p: p["conf"], reverse=True)[:max_dets]
        for p in top:
            cid = p["cls"]
            if 0 <= cid < num_classes:
                pred_by_cls[cid].append((img_idx, p["conf"], p))

    per_cls: dict[int, float] = {}
    for cid in range(num_classes):
        n_gt = gt_counts.get(cid, 0)
        if n_gt <= 0:
            continue
        preds = sorted(pred_by_cls[cid], key=lambda x: x[1], reverse=True)
        used: dict[int, set[int]] = defaultdict(set)
        tp = np.zeros(len(preds), dtype=np.float64)
        fp = np.zeros(len(preds), dtype=np.float64)
        for i, (img_idx, _, pred) in enumerate(preds):
            gts = items[img_idx]["gts_by_cls"].get(cid, [])
            best_iou, best_g = 0.0, -1
            pb = pred["bounds"]
            for gi, gt in enumerate(gts):
                if gi in used[img_idx]:
                    continue
                gb = gt["bounds"]
                if pb[2] <= gb[0] or gb[2] <= pb[0] or pb[3] <= gb[1] or gb[3] <= pb[1]:
                    continue
                ov = fast_iou(pred, gt)
                if ov > best_iou:
                    best_iou, best_g = ov, gi
            if best_iou >= match_iou and best_g >= 0:
                used[img_idx].add(best_g)
                tp[i] = 1.0
            else:
                fp[i] = 1.0
        cls_ap = ap_from_pr(tp, fp, n_gt)
        if cls_ap is not None:
            per_cls[cid] = cls_ap

    cids = sorted(per_cls.keys())
    macro = float(np.mean([per_cls[c] for c in cids])) if cids else 0.0
    tot_inst = sum(gt_counts.get(c, 0) for c in cids)
    instw = (
        float(sum(gt_counts.get(c, 0) * per_cls[c] for c in cids) / tot_inst)
        if tot_inst > 0
        else 0.0
    )
    circ_set = set(circular_classes)
    dir_cids = [c for c in cids if c not in circ_set]
    circ_cids = [c for c in cids if c in circ_set]
    return {
        "macro": macro,
        "instw": instw,
        "dir_macro": float(np.mean([per_cls[c] for c in dir_cids])) if dir_cids else None,
        "circ_macro": float(np.mean([per_cls[c] for c in circ_cids])) if circ_cids else None,
        "per_class": {str(c): per_cls[c] for c in cids},
    }


def compute_c4_orthogonal_modes(
    per_view_ap: dict[str, dict[int, float]],
    gt_counts: dict[int, int],
) -> dict:
    """Compute invertible symmetry-mode contrasts (C, H, Q) and orthogonal mode T = C - H/2.

    Args:
        per_view_ap: Mapping ``{"r0": {cid: ap}, "r90": ..., "r180": ..., "r270": ...}``.
        gt_counts: Instance count per class ID for instance-weighted aggregation.
    """
    views = ("r0", "r90", "r180", "r270")
    cls_ids = sorted(per_view_ap["r0"].keys())
    out: dict = {}
    for tag, weights in (
        ("macro", {c: 1.0 for c in cls_ids}),
        ("instw", {c: float(gt_counts.get(c, 0)) for c in cls_ids}),
    ):
        tot = sum(weights.values()) or 1.0
        ap_v = {
            v: sum(weights[c] * per_view_ap[v][c] for c in cls_ids) / tot
            for v in views
        }
        l90 = ap_v["r0"] - ap_v["r90"]
        l180 = ap_v["r0"] - ap_v["r180"]
        l270 = ap_v["r0"] - ap_v["r270"]
        C = 0.5 * (l90 + l270)
        H = l180
        Q = l90 - l270
        T = C - 0.5 * H
        out[tag] = {
            "AP_r0": ap_v["r0"],
            "AP_r90": ap_v["r90"],
            "AP_r180": ap_v["r180"],
            "AP_r270": ap_v["r270"],
            "AP_mean4": sum(ap_v.values()) / 4.0,
            "L90": l90,
            "L180": l180,
            "L270": l270,
            "C": C,
            "H": H,
            "Q": Q,
            "T": T,
            "total_asym": abs(C) + abs(H) + abs(Q),
        }
    return out


def match_preds_to_gt_flags(
    preds_cls: list[dict], gts_cls: list[dict], iou_thr: float = 0.50
) -> tuple[set[int], set[int]]:
    """Greedy descending-confidence matching returning ``(tp_pred_indices, matched_gt_indices)``."""
    used_gt: set[int] = set()
    tp_preds: set[int] = set()
    if not preds_cls or not gts_cls:
        return tp_preds, used_gt
    order = sorted(range(len(preds_cls)), key=lambda i: preds_cls[i]["conf"], reverse=True)
    for i in order:
        p = preds_cls[i]
        pb = p["bounds"]
        best_v, best_g = 0.0, -1
        for gi, g in enumerate(gts_cls):
            if gi in used_gt:
                continue
            gb = g["bounds"]
            if pb[2] <= gb[0] or gb[2] <= pb[0] or pb[3] <= gb[1] or gb[3] <= pb[1]:
                continue
            v = fast_iou(p, g)
            if v > best_v:
                best_v, best_g = v, gi
        if best_v >= iou_thr and best_g >= 0:
            tp_preds.add(i)
            used_gt.add(best_g)
    return tp_preds, used_gt


def compute_pair_correspondence(
    items: list[dict],
    base_preds: list[list[dict]],
    other_preds: list[list[dict]],
    query_tau: float = 0.25,
    cand_taus: tuple[float, ...] = (0.25, 0.10, 0.05, 0.001),
    iou_thr: float = 0.50,
) -> dict:
    """Query-centered cross-view correspondence (E_tau, E_tau^TP, IoU, |dtheta|, |dc|)."""
    acc: dict[tuple[int, float], dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for img_idx, it in enumerate(items):
        base_by_c: dict[int, list[dict]] = defaultdict(list)
        for p in base_preds[img_idx]:
            if p["conf"] >= query_tau:
                base_by_c[p["cls"]].append(p)
        other_by_c: dict[int, list[dict]] = defaultdict(list)
        min_tau = min(cand_taus)
        for p in other_preds[img_idx]:
            if p["conf"] >= min_tau:
                other_by_c[p["cls"]].append(p)

        for cid in set(base_by_c) | set(other_by_c):
            q = base_by_c.get(cid, [])
            b = other_by_c.get(cid, [])
            gts = it["gts_by_cls"].get(cid, [])
            tp_set, _ = match_preds_to_gt_flags(q, gts, iou_thr=iou_thr)

            pairs = []
            if q and b:
                bb = np.array([v["bounds"] for v in b], dtype=np.float64)
                area_b = (bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])
                for i, qi in enumerate(q):
                    x1, y1, x2, y2 = qi["bounds"]
                    inter = np.maximum(0.0, np.minimum(x2, bb[:, 2]) - np.maximum(x1, bb[:, 0])) * np.maximum(
                        0.0, np.minimum(y2, bb[:, 3]) - np.maximum(y1, bb[:, 1])
                    )
                    union = (x2 - x1) * (y2 - y1) + area_b - inter
                    cand_js = np.flatnonzero(np.divide(inter, union, out=np.zeros_like(inter), where=union > 0) >= 0.05)
                    for j in cand_js.tolist():
                        v = fast_iou(qi, b[j])
                        if v >= iou_thr:
                            pairs.append((v, i, j))
                pairs.sort(reverse=True)

            for tau in cand_taus:
                chosen, qa, cb = [], set(), set()
                for v, i, j in pairs:
                    if b[j]["conf"] < tau or i in qa or j in cb:
                        continue
                    chosen.append((v, i, j))
                    qa.add(i)
                    cb.add(j)
                matched = {i for _, i, _ in chosen}
                unmatched = set(range(len(q))) - matched
                row = acc[(cid, tau)]
                row["n0"] += len(q)
                row["matched"] += len(chosen)
                row["unmatched"] += len(unmatched)
                row["query_tp"] += len(tp_set)
                row["query_fp"] += len(q) - len(tp_set)
                row["unmatched_tp"] += len(unmatched & tp_set)
                row["unmatched_fp"] += len(unmatched - tp_set)
                if abs(tau - query_tau) < 1e-9:
                    row["iou_sum"] += sum(v for v, _, _ in chosen)
                    row["angle_sum"] += sum(angle_gap(q[i]["angle"], b[j]["angle"]) for _, i, j in chosen)
                    row["conf_sum"] += sum(abs(q[i]["conf"] - b[j]["conf"]) for _, i, j in chosen)

    summary = {}
    for tau in cand_taus:
        cls_list = sorted({c for (c, t) in acc if t == tau and acc[(c, t)]["n0"] > 0})
        ur = [acc[(c, tau)]["unmatched"] / acc[(c, tau)]["n0"] for c in cls_list]
        utp = [acc[(c, tau)]["unmatched_tp"] / acc[(c, tau)]["query_tp"] for c in cls_list if acc[(c, tau)]["query_tp"] > 0]
        ufp = [acc[(c, tau)]["unmatched_fp"] / acc[(c, tau)]["query_fp"] for c in cls_list if acc[(c, tau)]["query_fp"] > 0]
        entry = {
            "unmatched_macro": float(np.mean(ur)) if ur else None,
            "unmatched_tp_macro": float(np.mean(utp)) if utp else None,
            "unmatched_fp_macro": float(np.mean(ufp)) if ufp else None,
            "n0_total": int(sum(acc[(c, tau)]["n0"] for c in cls_list)),
            "unmatched_total": int(sum(acc[(c, tau)]["unmatched"] for c in cls_list)),
        }
        if abs(tau - query_tau) < 1e-9:
            ious = [acc[(c, tau)]["iou_sum"] / acc[(c, tau)]["matched"] for c in cls_list if acc[(c, tau)]["matched"] > 0]
            angs = [acc[(c, tau)]["angle_sum"] / acc[(c, tau)]["matched"] for c in cls_list if acc[(c, tau)]["matched"] > 0]
            confs = [acc[(c, tau)]["conf_sum"] / acc[(c, tau)]["matched"] for c in cls_list if acc[(c, tau)]["matched"] > 0]
            entry["mean_iou_macro"] = float(np.mean(ious)) if ious else None
            entry["mean_dangle_deg_macro"] = float(np.mean(angs)) if angs else None
            entry["mean_dconf_macro"] = float(np.mean(confs)) if confs else None
        summary[f"tau_{tau}"] = entry
    return summary


def compute_fixed_gt_stability(
    items: list[dict],
    views_preds: list[list[list[dict]]],
    num_classes: int,
    conf_thr: float = 0.25,
    iou_thr: float = 0.50,
    circular_classes: Iterable[int] = DEFAULT_CIRCULAR_CLASSES,
) -> dict:
    """Fixed-GT multi-view detection stability (R_stable, R_flicker, R_miss, FP/img)."""
    n_views = len(views_preds)
    cls_hist = {c: [0] * (n_views + 1) for c in range(num_classes)}
    cls_gt = {c: 0 for c in range(num_classes)}
    cls_tp_views = {c: [0] * n_views for c in range(num_classes)}
    cls_fp_views = {c: [0] * n_views for c in range(num_classes)}

    for img_idx, it in enumerate(items):
        v_by_cls = []
        for vi in range(n_views):
            d: dict[int, list[dict]] = defaultdict(list)
            for p in views_preds[vi][img_idx]:
                if p["conf"] >= conf_thr:
                    d[p["cls"]].append(p)
            v_by_cls.append(d)

        all_clss = set(it["gts_by_cls"].keys())
        for d in v_by_cls:
            all_clss |= set(d.keys())

        for cid in all_clss:
            gts = it["gts_by_cls"].get(cid, [])
            n_gt = len(gts)
            gt_hits = [0] * n_gt
            for vi in range(n_views):
                p_list = v_by_cls[vi].get(cid, [])
                tp_p, matched_gt = match_preds_to_gt_flags(p_list, gts, iou_thr=iou_thr)
                cls_tp_views[cid][vi] += len(tp_p)
                cls_fp_views[cid][vi] += len(p_list) - len(tp_p)
                for gi in matched_gt:
                    gt_hits[gi] += 1
            cls_gt[cid] += n_gt
            for cnt in gt_hits:
                cls_hist[cid][cnt] += 1

    tot_gt = sum(cls_gt.values())
    micro_hist = [sum(cls_hist[c][k] for c in range(num_classes)) for k in range(n_views + 1)]
    tot_tp_mean = sum(sum(cls_tp_views[c]) for c in range(num_classes)) / float(n_views)
    tot_fp_mean = sum(sum(cls_fp_views[c]) for c in range(num_classes)) / float(n_views)

    def _agg(cids: list[int]) -> dict:
        valid = [c for c in cids if cls_gt[c] > 0]
        if not valid:
            return {}
        return {
            "R_stable_macro": float(np.mean([cls_hist[c][n_views] / cls_gt[c] for c in valid])),
            "R_flicker_macro": float(np.mean([sum(cls_hist[c][1:n_views]) / cls_gt[c] for c in valid])),
            "R_miss_macro": float(np.mean([cls_hist[c][0] / cls_gt[c] for c in valid])),
        }

    circ_set = set(circular_classes)
    return {
        "num_views": n_views,
        "conf_thr": conf_thr,
        "iou_thr": iou_thr,
        "total_gt": tot_gt,
        "micro_hist_counts": micro_hist,
        "R_stable_micro": micro_hist[n_views] / max(float(tot_gt), 1.0),
        "R_flicker_micro": sum(micro_hist[1:n_views]) / max(float(tot_gt), 1.0),
        "R_miss_micro": micro_hist[0] / max(float(tot_gt), 1.0),
        "FP_per_img_mean": tot_fp_mean / max(float(len(items)), 1.0),
        "TP_per_img_mean": tot_tp_mean / max(float(len(items)), 1.0),
        "all": _agg(list(range(num_classes))),
        "dir": _agg([c for c in range(num_classes) if c not in circ_set]),
        "circ": _agg([c for c in range(num_classes) if c in circ_set]),
    }


def selftest() -> None:
    """Verify exact polygon IoU, 101-pt AP, orthogonal C4 contrasts, and stability metrics."""
    sq_a = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    sq_b = [(5.0, 0.0), (15.0, 0.0), (15.0, 10.0), (5.0, 10.0)]
    assert abs(polygon_iou(sq_a, sq_a) - 1.0) < 1e-12
    assert abs(polygon_iou(sq_a, sq_b) - (50.0 / 150.0)) < 1e-12
    assert abs(angle_gap(0.0, math.pi) - 0.0) < 1e-12
    assert abs(angle_gap(0.0, math.pi / 2.0) - 90.0) < 1e-12

    ap = ap_from_pr(np.array([1.0, 1.0]), np.array([0.0, 0.0]), n_gt=2)
    assert ap is not None and abs(ap - 1.0) < 1e-12

    modes = compute_c4_orthogonal_modes(
        {"r0": {0: 0.80}, "r90": {0: 0.70}, "r180": {0: 0.76}, "r270": {0: 0.74}},
        gt_counts={0: 100},
    )["macro"]
    assert abs(modes["H"] - 0.04) < 1e-12
    assert abs(modes["C"] - 0.08) < 1e-12
    assert abs(modes["Q"] - 0.04) < 1e-12
    assert abs(modes["T"] - (modes["C"] - 0.5 * modes["H"])) < 1e-12

    item = {
        "gts_by_cls": {0: [{"cls": 0, "poly": sq_a, "bounds": poly_bounds(sq_a), "conf": 1.0, "angle": 0.0}]}
    }
    det_hit = [{"cls": 0, "poly": sq_a, "bounds": poly_bounds(sq_a), "conf": 0.9, "angle": 0.0}]
    stab = compute_fixed_gt_stability([item], [[det_hit], [det_hit], [det_hit], [[]]], num_classes=1)
    assert stab["R_stable_micro"] == 0.0 and stab["R_flicker_micro"] == 1.0
    print("[evaluation.polygon_metrics] ALL SELFTESTS PASSED.")


if __name__ == "__main__":
    selftest()
