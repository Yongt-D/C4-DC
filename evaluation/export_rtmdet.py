"""Export 4-view C4 and 7-angle SO(2) predictions from trained MMRotate RTMDet-R checkpoints.

Uses exact continuous-coordinate inverse mapping (``S - y`` and ``R_{-theta}``)
and remaps MMRotate ``DOTADataset`` class IDs to standard YOLO-OBB DOTA indexing
so outputs can be scored directly with ``evaluation/eval_c4_consistency.py`` and
``evaluation/eval_so2_consistency.py``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from c4dc.geometry import (
    backmap_poly_continuous,
    backmap_rot90_rect,
    canvas_size_for_angle,
    forward_warp_matrix_cv2,
)

YOLO_DOTA_CLASSES = [
    "plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
    "basketball-court", "ground-track-field", "harbor", "bridge",
    "large-vehicle", "small-vehicle", "helicopter", "roundabout",
    "soccer-ball-field", "swimming-pool",
]


def pad_to_square_top_left(img: np.ndarray, target_size: int, fill: int = 114) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_size and w == target_size:
        return img
    canvas = np.full((target_size, target_size, 3), fill, dtype=np.uint8)
    canvas[:h, :w] = img
    return canvas


def infer_batch(
    model, imgs_bgr: list[np.ndarray], canvas_size: int, mmrot_to_yolo: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Run batched MMRotate inference matching RTMDet's top-left padded preprocessor."""
    from mmdet.structures import DetDataSample
    from mmrotate.structures import RotatedBoxes

    padded = [pad_to_square_top_left(im, canvas_size) for im in imgs_bgr]
    batch_t = torch.from_numpy(np.stack(padded, axis=0)).permute(0, 3, 1, 2).contiguous()
    samples = []
    for im in imgs_bgr:
        h, w = im.shape[:2]
        samples.append(
            DetDataSample(
                metainfo=dict(
                    ori_shape=(h, w),
                    img_shape=(h, w),
                    pad_shape=(canvas_size, canvas_size),
                    scale_factor=(1.0, 1.0),
                )
            )
        )
    data = {"inputs": [batch_t[i] for i in range(len(imgs_bgr))], "data_samples": samples}
    with torch.no_grad():
        proc = model.data_preprocessor(data, training=False)
        results = model.predict(proc["inputs"], proc["data_samples"], rescale=False)

    out = []
    for res in results:
        inst = res.pred_instances
        if len(inst) == 0:
            out.append((np.zeros((0, 4, 2)), np.zeros((0,)), np.zeros((0,), dtype=np.int64)))
            continue
        rb_t = inst.bboxes.tensor if hasattr(inst.bboxes, "tensor") else inst.bboxes
        qboxes = RotatedBoxes(rb_t.detach().cpu()).convert_to("qbox").tensor.numpy().astype(np.float64).reshape(-1, 4, 2)
        sc = inst.scores.detach().cpu().numpy().astype(np.float64)
        lb_mm = inst.labels.detach().cpu().numpy().astype(np.int64)
        out.append((qboxes, sc, mmrot_to_yolo[lb_mm]))
    return out


def _write_pred_txt(path: Path, back_polys: np.ndarray, scores: np.ndarray, labels: np.ndarray, w: int, h: int) -> None:
    lines = []
    if len(scores) > 0:
        norm = back_polys.copy()
        norm[..., 0] = np.clip(norm[..., 0] / float(w), 0.0, 1.0)
        norm[..., 1] = np.clip(norm[..., 1] / float(h), 0.0, 1.0)
        for cid, cf, poly in zip(labels, scores, norm):
            coords = " ".join(f"{v:.8g}" for v in poly.reshape(-1))
            lines.append(f"{int(cid)} {coords} {float(cf):.8g}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export C4 / SO(2) predictions from MMRotate RTMDet-R.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--mode", choices=["c4", "so2"], default="c4")
    parser.add_argument("--angles", default="0,15,30,45,60,75,90")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import c4dc.mmrotate_plugin  # noqa: F401
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import load_checkpoint
    from mmrotate.datasets import DOTADataset
    from mmrotate.registry import MODELS

    init_default_scope("mmrotate")
    mm_classes = list(DOTADataset.METAINFO["classes"])
    mmrot_to_yolo = np.array([YOLO_DOTA_CLASSES.index(c) for c in mm_classes], dtype=np.int64)

    cfg = Config.fromfile(args.config)
    cfg.model.test_cfg.score_thr = float(args.conf)
    cfg.model.test_cfg.max_per_img = int(args.max_det)
    cfg.model.test_cfg.nms_pre = max(2000, int(args.max_det) * 2)

    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model.to(torch.device(args.device)).eval()

    img_dir = Path(args.images)
    img_paths = sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")))
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "c4":
        for vname, rot_k in (("r0", 0), ("r90", 1), ("r180", 2), ("r270", 3)):
            vdir = out_root / vname
            vdir.mkdir(parents=True, exist_ok=True)
            for s_idx in range(0, len(img_paths), args.batch):
                chunk = img_paths[s_idx : s_idx + args.batch]
                imgs_r, dims = [], []
                for p in chunk:
                    im = cv2.imread(str(p))
                    h, w = im.shape[:2]
                    dims.append((h, w))
                    imgs_r.append(np.ascontiguousarray(np.rot90(im, k=rot_k)) if rot_k else im)
                preds = infer_batch(model, imgs_r, args.imgsz, mmrot_to_yolo)
                for p, (h, w), (polys, sc, lb) in zip(chunk, dims, preds):
                    back = backmap_rot90_rect(polys, h, w, rot_k) if len(sc) > 0 else polys
                    _write_pred_txt(vdir / f"{p.stem}.txt", back, sc, lb, w, h)
    else:
        for deg in [float(x) for x in args.angles.split(",")]:
            w_out = canvas_size_for_angle(args.imgsz, deg)
            use_rot90 = abs(deg) < 1e-6 or abs(deg - 90.0) < 1e-6
            rot_k = 1 if abs(deg - 90.0) < 1e-6 else 0
            adir = out_root / f"deg{int(round(deg))}"
            adir.mkdir(parents=True, exist_ok=True)
            for s_idx in range(0, len(img_paths), args.batch):
                chunk = img_paths[s_idx : s_idx + args.batch]
                imgs_r, dims = [], []
                for p in chunk:
                    im = cv2.imread(str(p))
                    h, w = im.shape[:2]
                    dims.append((h, w))
                    if use_rot90:
                        imgs_r.append(np.ascontiguousarray(np.rot90(im, k=rot_k)) if rot_k else im)
                    else:
                        M = forward_warp_matrix_cv2(h, w, deg, w_out)
                        imgs_r.append(
                            cv2.warpAffine(
                                im, M, (w_out, w_out),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114),
                            )
                        )
                preds = infer_batch(model, imgs_r, w_out, mmrot_to_yolo)
                for p, (h, w), (polys, sc, lb) in zip(chunk, dims, preds):
                    if len(sc) > 0:
                        back = (
                            backmap_rot90_rect(polys, h, w, rot_k)
                            if use_rot90
                            else backmap_poly_continuous(polys, h, w, deg, w_out)
                        )
                    else:
                        back = polys
                    _write_pred_txt(adir / f"{p.stem}.txt", back, sc, lb, w, h)
    print(f"[export_rtmdet] Exported {args.mode} predictions for {len(img_paths)} images -> {out_root}")


if __name__ == "__main__":
    main()
