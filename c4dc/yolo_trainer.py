"""Relative-C4 Dense Consistency (C4-DC) Trainer for Ultralytics YOLO-OBB.

Supports all training regimes evaluated in the paper on a shared backbone,
optimizer, schedule, and continuous-coordinate inverse geometry (`S - y`):

  - hr               : Continuous rotation (degrees=180), 1 view/step
  - hvr              : Continuous rotation + vertical flip, 1 view/step
  - c4_1v            : Exact discrete C4 rotation (degrees=0), 1 view/step
  - c4_2v            : Compute-matched 2-view exact C4 (lambda=0)
  - c4_cons          : Pure discrete C4 + C4-DC dense consistency
  - hr_2v            : Compute-matched 2-view continuous rotation (lambda=0)
  - hr_c4_cons       : Continuous base rotation + relative-C4 C4-DC
  - hybrid50_c4_cons : 50% zero-rotation / 50% continuous base rotation + C4-DC

At inference time, the auxiliary branch and consistency criterion are discarded,
leaving the single-pass YOLO-OBB architecture and speed completely unchanged.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.models.yolo.obb import OBBTrainer
from ultralytics.utils.metrics import probiou
from ultralytics.utils.tal import make_anchors

STRIDE_LEVELS = (8, 16, 32)
TWO_VIEW_MODES = ("c4_2v", "c4_cons", "hr_2v", "hr_c4_cons", "hybrid50_c4_cons")
CONS_MODES = ("c4_cons", "hr_c4_cons", "hybrid50_c4_cons")


def install_hybrid_rotation_patch(rot_prob: float) -> None:
    """Patch Ultralytics ``RandomPerspective._compute_affine_matrix`` so continuous
    rotation is sampled with probability ``rot_prob`` and exact zero rotation
    (``a = 0``) with probability ``1 - rot_prob``.

    Must be called before DataLoader workers are spawned.
    """
    from ultralytics.data.augment import RandomPerspective

    if getattr(RandomPerspective, "_c4dc_hybrid_patched", False):
        RandomPerspective._c4dc_hybrid_rot_prob = float(rot_prob)
        return

    RandomPerspective._c4dc_hybrid_rot_prob = float(rot_prob)
    RandomPerspective._c4dc_hybrid_patched = True

    def _compute_affine_matrix_hybrid(self, img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
        C = np.eye(3, dtype=np.float32)
        C[0, 2] = -img.shape[1] / 2
        C[1, 2] = -img.shape[0] / 2

        P = np.eye(3, dtype=np.float32)
        P[2, 0] = random.uniform(-self.perspective, self.perspective)
        P[2, 1] = random.uniform(-self.perspective, self.perspective)

        R = np.eye(3, dtype=np.float32)
        p_rot = getattr(RandomPerspective, "_c4dc_hybrid_rot_prob", 1.0)
        if self.degrees > 0.0 and random.random() < p_rot:
            a = random.uniform(-self.degrees, self.degrees)
        else:
            a = 0.0
        if isinstance(self.scale, (tuple, list)):
            s = random.uniform(self.scale[0], self.scale[1])
        else:
            s = random.uniform(1 - self.scale, 1 + self.scale)
        R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)

        S = np.eye(3, dtype=np.float32)
        S[0, 1] = math.tan(random.uniform(-self.shear, self.shear) * math.pi / 180)
        S[1, 0] = math.tan(random.uniform(-self.shear, self.shear) * math.pi / 180)

        T = np.eye(3, dtype=np.float32)
        T[0, 2] = random.uniform(0.5 - self.translate, 0.5 + self.translate) * size[0]
        T[1, 2] = random.uniform(0.5 - self.translate, 0.5 + self.translate) * size[1]

        M = T @ S @ R @ P @ C
        return M, s

    RandomPerspective._compute_affine_matrix = _compute_affine_matrix_hybrid


def wrap_theta_ultralytics(theta: torch.Tensor) -> torch.Tensor:
    """Wrap OBB angle modulo pi into ``[-pi/4, 3*pi/4)``."""
    return (theta + math.pi / 4.0) % math.pi - math.pi / 4.0


def rotate_gt_obb_norm(bboxes: torch.Tensor, k: int) -> torch.Tensor:
    """Exact forward rotation of normalized ``[N, 5] (cx, cy, w, h, theta)`` under ``torch.rot90(..., k)``."""
    k = int(k) % 4
    if k == 0 or bboxes.numel() == 0:
        return bboxes.clone()
    cx, cy, w, h, ang = bboxes.unbind(-1)
    if k == 1:
        nx, ny, na = cy, 1.0 - cx, ang - math.pi / 2.0
    elif k == 2:
        nx, ny, na = 1.0 - cx, 1.0 - cy, ang + math.pi
    else:
        nx, ny, na = 1.0 - cy, cx, ang + math.pi / 2.0
    return torch.stack([nx, ny, w, h, wrap_theta_ultralytics(na)], dim=-1)


def backmap_obb_continuous_px(obb_k: torch.Tensor, k: int, img_size: float) -> torch.Tensor:
    """Exact continuous inverse ``(S - y, S - x)`` mapping view-``k`` pixel OBBs back to view 0."""
    k = int(k) % 4
    if k == 0 or obb_k.numel() == 0:
        return obb_k.clone()
    x, y, w, h, ang = obb_k.unbind(-1)
    if k == 1:
        nx, ny, na = img_size - y, x, ang + math.pi / 2.0
    elif k == 2:
        nx, ny, na = img_size - x, img_size - y, ang + math.pi
    else:
        nx, ny, na = y, img_size - x, ang - math.pi / 2.0
    return torch.stack([nx, ny, w, h, wrap_theta_ultralytics(na)], dim=-1)


def backmap_obb_pixel_index_px(obb_k: torch.Tensor, k: int, img_size: float) -> torch.Tensor:
    """Pixel-index inverse ``(S - 1 - y)`` retained solely for coordinate-ablation studies."""
    k = int(k) % 4
    if k == 0 or obb_k.numel() == 0:
        return obb_k.clone()
    x, y, w, h, ang = obb_k.unbind(-1)
    s1 = img_size - 1.0
    if k == 1:
        nx, ny, na = s1 - y, x, ang + math.pi / 2.0
    elif k == 2:
        nx, ny, na = s1 - x, s1 - y, ang + math.pi
    else:
        nx, ny, na = y, s1 - x, ang - math.pi / 2.0
    return torch.stack([nx, ny, w, h, wrap_theta_ultralytics(na)], dim=-1)


def rotate_dense_grid(tensor: torch.Tensor, feat_shapes: list[tuple[int, int]], k: int) -> torch.Tensor:
    """Apply ``torch.rot90(..., k)`` level-by-level on a flattened multi-scale anchor tensor."""
    k = int(k) % 4
    if k == 0:
        return tensor
    chunks = []
    offset = 0
    for h_l, w_l in feat_shapes:
        n_l = h_l * w_l
        part = tensor[offset : offset + n_l]
        trailing = part.shape[1:]
        nd = len(trailing)
        if nd == 0:
            grid = part.view(h_l, w_l)
            chunks.append(torch.rot90(grid, k=k, dims=(0, 1)).reshape(n_l))
        else:
            perm = list(range(2, 2 + nd)) + [0, 1]
            inv_perm = [nd, nd + 1] + list(range(nd))
            grid = part.view(h_l, w_l, *trailing).permute(*perm)
            grid_rot = torch.rot90(grid, k=k, dims=(-2, -1)).permute(*inv_perm).contiguous()
            chunks.append(grid_rot.reshape(n_l, *trailing))
        offset += n_l
    return torch.cat(chunks, dim=0)


def rotate_batch_dict(batch: dict, ks: list[int]) -> dict:
    """Construct a GPU-rotated view batch using exact per-image ``torch.rot90``."""
    out = {}
    for key, val in batch.items():
        if key == "img":
            imgs = [torch.rot90(val[b], k=int(ks[b]) % 4, dims=(-2, -1)) for b in range(val.shape[0])]
            out["img"] = torch.stack(imgs, dim=0)
        elif key == "bboxes":
            b_idx = batch["batch_idx"].long()
            new_b = val.clone()
            for b, k in enumerate(ks):
                mask = b_idx == b
                if mask.any():
                    new_b[mask] = rotate_gt_obb_norm(val[mask], k)
            out["bboxes"] = new_b
        else:
            out[key] = val
    return out


class C4ConsistencyCriterion:
    """Two-view relative-C4 wrapper around Ultralytics ``v8OBBLoss``."""

    def __init__(
        self,
        base_criterion,
        model,
        mode: str = "c4_cons",
        lambda_cls: float = 1.0,
        lambda_box: float = 2.0,
        cls_thr: float = 0.05,
        box_thr: float = 0.15,
        ramp_epochs: int = 5,
        backmap_mode: str = "continuous",
        seed: int = 2027,
        log_stats: dict | None = None,
    ):
        if backmap_mode not in ("continuous", "pixel_index"):
            raise ValueError(f"Unsupported backmap_mode: {backmap_mode}")
        self.base = base_criterion
        self.model = model
        self.mode = mode
        self.use_cons = mode in CONS_MODES
        self.lambda_cls = float(lambda_cls)
        self.lambda_box = float(lambda_box)
        self.cls_thr = float(cls_thr)
        self.box_thr = float(box_thr)
        self.ramp_epochs = int(ramp_epochs)
        self.backmap_mode = backmap_mode
        self.rng = random.Random(int(seed) + 991)
        self.log_stats = log_stats

    def _eval_view_with_aux(self, preds: dict, batch: dict):
        """Evaluate Ultralytics OBB task loss and return dense logits, pixel boxes, and TAL masks."""
        b = self.base
        loss = torch.zeros(4, device=b.device)
        pred_distri, pred_scores, pred_angle = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
            preds["angle"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], b.stride, 0.5)
        batch_size = pred_angle.shape[0]
        dtype = pred_scores.dtype
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=b.device, dtype=dtype) * b.stride[0]

        batch_idx = batch["batch_idx"].view(-1, 1)
        targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"].view(-1, 5)), 1)
        rw, rh = targets[:, 4] * float(imgsz[1]), targets[:, 5] * float(imgsz[0])
        targets = targets[(rw >= 2) & (rh >= 2)]
        targets = b.preprocess(targets.to(b.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 5), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = b.bbox_decode(anchor_points, pred_distri, pred_angle)
        bboxes_for_assigner = pred_bboxes.clone().detach()
        bboxes_for_assigner[..., :4] *= stride_tensor
        _, target_bboxes, target_scores, fg_mask, _ = b.assigner(
            pred_scores.detach().sigmoid(),
            bboxes_for_assigner.type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)
        loss[1] = b.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

        if fg_mask.sum():
            target_bboxes[..., :4] /= stride_tensor
            loss[0], loss[2] = b.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes,
                target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
            )
            weight = target_scores.sum(-1)[fg_mask]
            loss[3] = b.calculate_angle_loss(pred_bboxes, target_bboxes, fg_mask, weight, target_scores_sum)
        else:
            loss[0] += (pred_angle * 0).sum()

        loss[0] *= b.hyp.box
        loss[1] *= b.hyp.cls
        loss[2] *= b.hyp.dfl
        loss[3] *= b.hyp.angle

        pred_px = pred_bboxes.clone()
        pred_px[..., :4] = pred_px[..., :4] * stride_tensor
        feat_shapes = [tuple(f.shape[2:]) for f in preds["feats"]]
        aux = {
            "scores": pred_scores,
            "pred_px": pred_px,
            "fg_mask": fg_mask.bool(),
            "target_scores": target_scores,
            "target_scores_sum": float(target_scores_sum),
            "feat_shapes": feat_shapes,
            "img_size": float(imgsz[0].item()),
        }
        return loss, aux

    def __call__(self, preds_1, batch):
        if not self.model.training or self.mode not in TWO_VIEW_MODES:
            return self.base(preds_1, batch)

        batch_size = batch["img"].shape[0]
        dks = [self.rng.choice((1, 2, 3)) for _ in range(batch_size)]
        batch_2 = rotate_batch_dict(batch, dks)

        loss_1, aux_1 = self._eval_view_with_aux(preds_1, batch)
        preds_2 = self.model.forward(batch_2["img"])
        loss_2, aux_2 = self._eval_view_with_aux(preds_2, batch_2)

        task_loss = 0.5 * (loss_1 + loss_2)
        total_loss = task_loss.clone()

        cls_cons_val = 0.0
        box_cons_val = 0.0
        act_cls_cnt = 0
        act_box_cnt = 0

        if self.use_cons:
            S = aux_1["img_size"]
            fshapes = aux_1["feat_shapes"]
            denom = max(0.5 * (aux_1["target_scores_sum"] + aux_2["target_scores_sum"]), 1.0)

            z2_aligned, px2_aligned, fg2_aligned, ts2_aligned = [], [], [], []
            bm_fn = backmap_obb_continuous_px if self.backmap_mode == "continuous" else backmap_obb_pixel_index_px
            for b_i, dk in enumerate(dks):
                inv_k = (4 - dk) % 4
                z2_aligned.append(rotate_dense_grid(aux_2["scores"][b_i], fshapes, inv_k))
                px_grid = rotate_dense_grid(aux_2["pred_px"][b_i], fshapes, inv_k)
                px2_aligned.append(bm_fn(px_grid, dk, S))
                fg2_aligned.append(rotate_dense_grid(aux_2["fg_mask"][b_i].to(torch.uint8), fshapes, inv_k).bool())
                ts2_aligned.append(rotate_dense_grid(aux_2["target_scores"][b_i], fshapes, inv_k))

            z1 = aux_1["scores"].float()
            z2 = torch.stack(z2_aligned, dim=0).float()
            p1 = torch.sigmoid(z1)
            p2 = torch.sigmoid(z2)
            p_env = torch.maximum(p1, p2).detach()
            fg_cls = (aux_1["target_scores"] > 0) | (torch.stack(ts2_aligned, dim=0) > 0)
            act_cls = (p_env >= self.cls_thr) | fg_cls

            # Active-masked symmetric Jeffreys divergence: 0.5 * (p1 - p2) * (z1 - z2)
            if act_cls.any():
                j_div = 0.5 * (p1[act_cls] - p2[act_cls]) * (z1[act_cls] - z2[act_cls])
                l_cls_cons = j_div.sum() / denom
            else:
                l_cls_cons = z1.sum() * 0.0

            px1 = aux_1["pred_px"].float()
            px2 = torch.stack(px2_aligned, dim=0).float()
            p_max_anc = p_env.max(dim=-1).values
            fg_anc = aux_1["fg_mask"].bool() | torch.stack(fg2_aligned, dim=0).bool()
            t_max_anc = torch.maximum(
                aux_1["target_scores"].sum(-1), torch.stack(ts2_aligned, dim=0).sum(-1)
            ).detach()
            act_box = fg_anc | (p_max_anc >= self.box_thr)

            if act_box.any():
                b1_raw = px1[act_box]
                b2_raw = px2[act_box]
                b1_act = torch.cat([b1_raw[:, :2], b1_raw[:, 2:4].clamp(min=1e-3), b1_raw[:, 4:5]], dim=-1)
                b2_act = torch.cat([b2_raw[:, :2], b2_raw[:, 2:4].clamp(min=1e-3), b2_raw[:, 4:5]], dim=-1)
                w_box = torch.maximum(p_max_anc[act_box], t_max_anc[act_box]).clamp(min=0.0, max=1.0)
                w_sum = w_box.sum().clamp(min=1e-6)
                iou = probiou(b1_act, b2_act).reshape(-1).clamp(0.0, 1.0)
                l_box_cons = ((1.0 - iou) * w_box).sum() / w_sum
            else:
                l_box_cons = px1.sum() * 0.0

            ramp = (
                min((float(self.log_stats.get("epoch", 0)) + 1.0) / float(self.ramp_epochs), 1.0)
                if (self.log_stats and self.ramp_epochs > 0)
                else 1.0
            )
            total_loss[1] = total_loss[1] + (ramp * self.lambda_cls) * l_cls_cons
            total_loss[0] = total_loss[0] + (ramp * self.lambda_box) * l_box_cons

            cls_cons_val = float(l_cls_cons.detach().item())
            box_cons_val = float(l_box_cons.detach().item())
            act_cls_cnt = int(act_cls.sum().item())
            act_box_cnt = int(act_box.sum().item())

        if self.log_stats is not None:
            st = self.log_stats
            st["steps"] += 1
            st["task_box"] += float(task_loss[0].detach().item())
            st["task_cls"] += float(task_loss[1].detach().item())
            st["task_dfl"] += float(task_loss[2].detach().item())
            st["task_ang"] += float(task_loss[3].detach().item())
            st["cons_cls"] += cls_cons_val
            st["cons_box"] += box_cons_val
            st["act_cls_sum"] += act_cls_cnt
            st["act_box_sum"] += act_box_cnt

        return total_loss * batch_size, total_loss.detach()


class C4DCOBBTrainer(OBBTrainer):
    """Ultralytics OBBTrainer subclass supporting exact GPU C4 view pairing and C4-DC."""

    def __init__(self, c4_opts: dict, cfg=None, overrides: dict | None = None, _callbacks=None):
        self.c4_opts = dict(c4_opts)
        seed = int((overrides or {}).get("seed", 2027))
        self.c4_rng = random.Random(seed + 12345)
        self.epoch_stats: dict = {}
        self._reset_epoch_stats()
        if cfg is None:
            from ultralytics.utils import DEFAULT_CFG

            cfg = DEFAULT_CFG
        super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)

    def _reset_epoch_stats(self, epoch: int = 0) -> None:
        self.epoch_stats.update({
            "epoch": epoch,
            "steps": 0,
            "task_box": 0.0,
            "task_cls": 0.0,
            "task_dfl": 0.0,
            "task_ang": 0.0,
            "cons_cls": 0.0,
            "cons_box": 0.0,
            "act_cls_sum": 0,
            "act_box_sum": 0,
        })

    def _setup_train(self) -> None:
        super()._setup_train()
        mode = self.c4_opts["mode"]
        if mode in TWO_VIEW_MODES:
            unwrapped = self.model.module if hasattr(self.model, "module") else self.model
            base_crit = unwrapped.init_criterion()
            unwrapped.criterion = C4ConsistencyCriterion(
                base_criterion=base_crit,
                model=unwrapped,
                mode=mode,
                lambda_cls=self.c4_opts["lambda_cls"],
                lambda_box=self.c4_opts["lambda_box"],
                cls_thr=self.c4_opts["cls_thr"],
                box_thr=self.c4_opts["box_thr"],
                ramp_epochs=self.c4_opts["ramp_epochs"],
                backmap_mode=self.c4_opts.get("backmap_mode", "continuous"),
                seed=int(self.args.seed),
                log_stats=self.epoch_stats,
            )

    def preprocess_batch(self, batch: dict) -> dict:
        batch = super().preprocess_batch(batch)
        if self.c4_opts["mode"] in ("c4_1v", *TWO_VIEW_MODES) and self.model.training:
            ks = [self.c4_rng.randrange(4) for _ in range(batch["img"].shape[0])]
            batch = rotate_batch_dict(batch, ks)
        return batch


def attach_epoch_logger(trainer: C4DCOBBTrainer) -> None:
    """Log per-epoch task and consistency losses to ``c4_consistency_log.csv``."""
    csv_path = Path(trainer.save_dir) / "c4_consistency_log.csv"

    def on_train_epoch_start(tr):
        tr._reset_epoch_stats(tr.epoch)

    def on_epoch_end(tr):
        st = tr.epoch_stats
        n = max(st["steps"], 1)
        is_new = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if is_new:
                writer.writerow([
                    "epoch", "steps", "task_box", "task_cls", "task_dfl", "task_ang",
                    "cons_cls", "cons_box", "act_cls_per_step", "act_box_per_step",
                ])
            writer.writerow([
                tr.epoch,
                st["steps"],
                round(st["task_box"] / n, 6),
                round(st["task_cls"] / n, 6),
                round(st["task_dfl"] / n, 6),
                round(st["task_ang"] / n, 6),
                round(st["cons_cls"] / n, 6),
                round(st["cons_box"] / n, 6),
                round(st["act_cls_sum"] / n, 1),
                round(st["act_box_sum"] / n, 1),
            ])

    trainer.add_callback("on_train_epoch_start", on_train_epoch_start)
    trainer.add_callback("on_train_epoch_end", on_epoch_end)


def run_selftest(model_path: str = "", device_arg: str = "cpu") -> None:
    """Verify dense grid bijection, hybrid50 patch, and finite AMP forward/backward gradients."""
    from ultralytics import YOLO
    from ultralytics.data.augment import RandomPerspective
    from ultralytics.nn.tasks import OBBModel
    from ultralytics.utils import DEFAULT_CFG

    # 1. Exact cell-centered (delta=0.5) grid + continuous box inverse identity
    S = 256
    fshapes = [(S // s, S // s) for s in STRIDE_LEVELS]
    for dk in (1, 2, 3):
        inv_k = (4 - dk) % 4
        coords = []
        for s, (hl, wl) in zip(STRIDE_LEVELS, fshapes):
            yy, xx = torch.meshgrid(
                (torch.arange(hl, dtype=torch.float32) + 0.5) * s,
                (torch.arange(wl, dtype=torch.float32) + 0.5) * s,
                indexing="ij",
            )
            boxes_l = torch.stack(
                [xx, yy, torch.full_like(xx, 36.0), torch.full_like(xx, 14.0), torch.full_like(xx, 0.35)],
                dim=-1,
            ).reshape(-1, 5)
            coords.append(boxes_l)
        b1 = torch.cat(coords, dim=0)
        b2_eq = rotate_gt_obb_norm(
            torch.cat([b1[:, :2] / S, b1[:, 2:4], b1[:, 4:5]], dim=-1), dk
        )
        b2_eq = torch.cat([b2_eq[:, :2] * S, b2_eq[:, 2:5]], dim=-1)
        b2_eq_grid = rotate_dense_grid(b2_eq, fshapes, dk)
        b2_back = backmap_obb_continuous_px(rotate_dense_grid(b2_eq_grid, fshapes, inv_k), dk, float(S))
        pos_err = (b1[:, :2] - b2_back[:, :2]).abs().max().item()
        piou_min = probiou(b1, b2_back).reshape(-1).min().item()
        assert pos_err < 1e-4 and piou_min > 0.9995, f"dk={dk}: pos_err={pos_err}, piou={piou_min}"
    print("[c4dc.yolo_trainer] cell-centered C4 grid & continuous box inverse: <1e-4 px, ProbIoU>0.9995 OK")

    # 2. Hybrid50 exact-zero-angle share
    random.seed(2027)
    install_hybrid_rotation_patch(0.5)
    rp = RandomPerspective(degrees=180.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0)
    dummy = np.zeros((256, 256, 3), dtype=np.uint8)
    zero_cnt = 0
    for _ in range(1000):
        M, _ = rp._compute_affine_matrix(dummy, (256, 256))
        if abs(float(M[0, 1])) < 1e-7 and abs(float(M[1, 0])) < 1e-7 and float(M[0, 0]) > 0:
            zero_cnt += 1
    assert 440 <= zero_cnt <= 560, f"Unexpected hybrid50 zero-rot count: {zero_cnt}/1000"
    print(f"[c4dc.yolo_trainer] hybrid50 exact-zero-angle share: {zero_cnt}/1000 OK")

    # 3. End-to-end forward/backward gradient check
    use_cuda = torch.cuda.is_available() and str(device_arg).isdigit()
    device = f"cuda:{device_arg}" if use_cuda else "cpu"
    if use_cuda:
        torch.cuda.set_device(int(device_arg))

    if model_path and Path(model_path).is_file():
        cfg_yaml = YOLO(model_path).model.yaml
    else:
        cfg_yaml = "yolo11n-obb.yaml"

    m15 = OBBModel(cfg_yaml, ch=3, nc=15, verbose=False).to(device)
    m15.args = copy.deepcopy(DEFAULT_CFG)
    m15.args.box, m15.args.cls, m15.args.dfl, m15.args.angle = 7.5, 0.5, 1.5, 1.0
    m15.train()
    base = m15.init_criterion()

    for test_mode in ("c4_2v", "c4_cons", "hr_c4_cons"):
        st = {
            "epoch": 4, "steps": 0, "task_box": 0.0, "task_cls": 0.0, "task_dfl": 0.0, "task_ang": 0.0,
            "cons_cls": 0.0, "cons_box": 0.0, "act_cls_sum": 0, "act_box_sum": 0,
        }
        m15.criterion = C4ConsistencyCriterion(
            base, m15, mode=test_mode, lambda_cls=1.0, lambda_box=2.0, seed=2027, log_stats=st
        )
        m15.zero_grad(set_to_none=True)
        batch = {
            "img": torch.rand(2, 3, 256, 256, device=device),
            "batch_idx": torch.tensor([0.0, 0.0, 1.0], device=device),
            "cls": torch.tensor([[1.0], [11.0], [9.0]], device=device),
            "bboxes": torch.tensor(
                [[0.3, 0.4, 0.08, 0.03, 0.25], [0.7, 0.6, 0.12, 0.05, 1.1], [0.5, 0.2, 0.06, 0.04, -0.3]],
                device=device,
            ),
        }
        with torch.amp.autocast("cuda", enabled=use_cuda):
            loss, _ = m15(batch)
            loss.sum().backward()
        grads_ok = all(torch.isfinite(p.grad).all().item() for p in m15.parameters() if p.grad is not None)
        assert grads_ok
        if test_mode == "c4_2v":
            assert st["cons_cls"] == 0.0 and st["cons_box"] == 0.0
        else:
            assert st["cons_box"] > 0.0 and st["cons_cls"] > 0.0
        print(
            f"[c4dc.yolo_trainer] mode={test_mode:12s} grads_ok={grads_ok} "
            f"cons_cls={st['cons_cls']:.4f} cons_box={st['cons_box']:.4f}"
        )

    print("[c4dc.yolo_trainer] ALL SELFTESTS PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Ultralytics YOLO-OBB with C4-DC regularization.")
    parser.add_argument("--selftest", action="store_true", help="Run built-in geometry and gradient self-tests.")
    parser.add_argument("--model", default="yolo11n-obb.pt", help="Pretrained YOLO-OBB weights or YAML config.")
    parser.add_argument("--data", default="configs/dota_v1_1024.yaml", help="Dataset YAML path.")
    parser.add_argument("--project", default="runs/c4dc", help="Output project directory.")
    parser.add_argument("--name", default="yolo11n_c4_cons", help="Experiment run name.")
    parser.add_argument(
        "--mode",
        choices=["hr", "hvr", "c4_1v", "c4_2v", "c4_cons", "hr_2v", "hr_c4_cons", "hybrid50_c4_cons"],
        default="c4_cons",
        help="Training regime.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lambda-cls", type=float, default=1.0)
    parser.add_argument("--lambda-box", type=float, default=2.0)
    parser.add_argument("--cls-thr", type=float, default=0.05)
    parser.add_argument("--box-thr", type=float, default=0.15)
    parser.add_argument("--ramp-epochs", type=int, default=5)
    parser.add_argument("--backmap-mode", choices=["continuous", "pixel_index"], default="continuous")
    parser.add_argument("--resume", default="")
    args = parser.parse_args()

    if args.selftest:
        run_selftest(args.model, args.device)
        return

    if args.mode == "hybrid50_c4_cons":
        install_hybrid_rotation_patch(0.5)

    degrees = 180.0 if args.mode in ("hr", "hvr", "hr_2v", "hr_c4_cons", "hybrid50_c4_cons") else 0.0
    flipud = 0.5 if args.mode == "hvr" else 0.0

    if args.resume:
        overrides = dict(
            model=args.resume,
            resume=args.resume,
            device=args.device,
            workers=args.workers,
            batch=args.batch,
            imgsz=args.imgsz,
            patience=args.patience,
            seed=args.seed,
            val=True,
            plots=False,
        )
    else:
        overrides = dict(
            model=args.model,
            data=args.data,
            epochs=args.epochs,
            patience=args.patience,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            project=args.project,
            name=args.name,
            exist_ok=False,
            pretrained=True,
            optimizer="AdamW",
            lr0=0.002,
            lrf=0.01,
            weight_decay=0.0005,
            warmup_epochs=1.0,
            close_mosaic=min(10, max(args.epochs - 1, 0)) if args.epochs > 1 else 0,
            mosaic=1.0,
            scale=0.5,
            translate=0.1,
            fliplr=0.5,
            flipud=flipud,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            erasing=0.4,
            degrees=degrees,
            amp=True,
            cos_lr=True,
            seed=args.seed,
            deterministic=False,
            val=True,
            plots=False,
        )

    c4_opts = dict(
        mode=args.mode,
        lambda_cls=args.lambda_cls,
        lambda_box=args.lambda_box,
        cls_thr=args.cls_thr,
        box_thr=args.box_thr,
        ramp_epochs=args.ramp_epochs,
        backmap_mode=args.backmap_mode,
    )
    print(
        f"[C4-DC] Starting mode={args.mode} degrees={degrees} batch={args.batch} "
        f"seed={args.seed} epochs={args.epochs}",
        flush=True,
    )
    trainer = C4DCOBBTrainer(c4_opts=c4_opts, overrides=overrides)
    attach_epoch_logger(trainer)
    trainer.train()


if __name__ == "__main__":
    main()
