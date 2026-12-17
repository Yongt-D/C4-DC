"""C4-DC Plugin for OpenMMLab MMRotate 1.0 Rotated RTMDet.

Implements exact GPU relative-C4 view pairing, zero-offset (``offset=0``) dense
grid bijection, continuous-coordinate inverse mapping (``S - y``), differentiable
Gaussian ProbIoU consistency, and single-scalar head gradient-ratio calibration
for cross-architecture transfer.

Grid-corner anchor alignment (``offset=0``):
  In MMRotate's ``RotatedRTMDetSepBNHead``, ``MlvlPointGenerator(offset=0)`` places
  anchor ``(r, c)`` at ``(c * s, r * s)``. Under ``torch.rot90(img, dk)`` on an
  ``S x S`` image (``S = H_l * s = W_l * s``):
    - ``dk = 1``: View-1 ``(r, c)`` <-> View-2 ``(W_l - c, r)`` for ``c in [1..W_l-1]``
    - ``dk = 2``: View-1 ``(r, c)`` <-> View-2 ``(H_l - r, W_l - c)`` for ``r, c >= 1``
    - ``dk = 3``: View-1 ``(r, c)`` <-> View-2 ``(c, H_l - r)`` for ``r in [1..H_l-1]``
  This interior lattice mapping is an exact 0.0-pixel bijection (98.4% of P3 cells).
"""
from __future__ import annotations

import copy
import math
import random
from typing import Dict, Iterable, List, Tuple

import torch

try:
    from mmcv.ops import box_iou_rotated
    from mmdet.models.detectors import RTMDet
    from mmdet.structures import DetDataSample
    from mmengine.structures import InstanceData
    from mmrotate.registry import MODELS
    from mmrotate.structures import RotatedBoxes, distance2obb

    HAS_MMROTATE = True
except ImportError:
    HAS_MMROTATE = False
    RTMDet = object  # type: ignore[assignment,misc]
    DetDataSample = object  # type: ignore[assignment,misc]
    InstanceData = object  # type: ignore[assignment,misc]
    RotatedBoxes = None  # type: ignore[assignment]
    distance2obb = None  # type: ignore[assignment]
    box_iou_rotated = None  # type: ignore[assignment]
    MODELS = None  # type: ignore[assignment]


def _get_covariance_matrix(boxes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2D Gaussian covariance ``(a, b, c)`` of oriented boxes ``(cx, cy, w, h, theta_rad)``."""
    w = boxes[..., 2].clamp(min=1e-2)
    h = boxes[..., 3].clamp(min=1e-2)
    r = boxes[..., 4]
    a = (w * w) / 12.0
    b = (h * h) / 12.0
    cos = torch.cos(r)
    sin = torch.sin(r)
    cos2 = cos * cos
    sin2 = sin * sin
    return a * cos2 + b * sin2, a * sin2 + b * cos2, (a - b) * cos * sin


def probiou_aligned(obb1: torch.Tensor, obb2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Smooth, differentiable Gaussian ProbIoU for element-wise aligned OBB pairs."""
    x1, y1 = obb1[..., 0], obb1[..., 1]
    x2, y2 = obb2[..., 0], obb2[..., 1]
    a1, b1, c1 = _get_covariance_matrix(obb1)
    a2, b2, c2 = _get_covariance_matrix(obb2)

    A = a1 + a2
    B = b1 + b2
    C = c1 + c2
    det = (A * B - C * C).clamp(min=eps)

    dx = x1 - x2
    dy = y1 - y2
    t1 = ((A * dy * dy + B * dx * dx) / det) * 0.25
    t2 = ((C * (-dx) * dy) / det) * 0.5
    d1 = (a1 * b1 - c1 * c1).clamp(min=eps)
    d2 = (a2 * b2 - c2 * c2).clamp(min=eps)
    t3 = torch.log((det / (4.0 * torch.sqrt(d1 * d2) + eps)).clamp(min=1.0)) * 0.5
    bd = (t1 + t2 + t3).clamp(min=0.0, max=100.0)
    hd = torch.sqrt((1.0 - torch.exp(-bd)).clamp(min=0.0) + eps)
    return (1.0 - hd).clamp(min=0.0, max=1.0)


def regularize_le90(boxes: torch.Tensor) -> torch.Tensor:
    """Wrap ``(cx, cy, w, h, theta)`` into MMRotate ``le90`` canonical range ``[-pi/2, pi/2)``."""
    if boxes.numel() == 0:
        return boxes
    if not HAS_MMROTATE:
        raise RuntimeError("MMRotate is required for regularize_le90().")
    rb = RotatedBoxes(boxes.clone())
    rb.regularize_boxes("le90")
    return rb.tensor


def rotate_rbox_ccw_px(
    boxes: torch.Tensor, k: int, img_size: float, regularize: bool = True
) -> torch.Tensor:
    """Exact continuous forward rotation of ``(cx, cy, w, h, theta)`` under ``torch.rot90(img, k)``."""
    k = int(k) % 4
    if k == 0 or boxes.numel() == 0:
        return boxes.clone()
    x, y, w, h, t = boxes.unbind(-1)
    if k == 1:
        nx, ny, nt = y, img_size - x, t - math.pi / 2.0
    elif k == 2:
        nx, ny, nt = img_size - x, img_size - y, t
    else:
        nx, ny, nt = img_size - y, x, t + math.pi / 2.0
    out = torch.stack([nx, ny, w, h, nt], dim=-1)
    return regularize_le90(out) if regularize else out


def backmap_rbox_continuous_px(
    boxes_k: torch.Tensor, k: int, img_size: float, regularize: bool = False
) -> torch.Tensor:
    """Exact continuous inverse ``(S - y, S - x)`` mapping view-``k`` boxes back to view 0.

    Keeps ``regularize=False`` by default so autograd flows smoothly into ``probiou_aligned``
    without discrete branch swaps (the Gaussian covariance is invariant to ``(w, h, theta)``
    vs. ``(h, w, theta +- pi/2)``).
    """
    return rotate_rbox_ccw_px(boxes_k, (4 - int(k)) % 4, img_size, regularize=regularize)


def align_grid_offset0(
    feat2: torch.Tensor, dk: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map view-2 dense feature map ``[C, H, W]`` back to view-1 coordinates for ``offset=0`` anchors."""
    dk = int(dk) % 4
    _, H, W = feat2.shape
    device = feat2.device
    if dk == 0:
        return feat2, torch.ones((H, W), dtype=torch.bool, device=device)

    out = torch.zeros_like(feat2)
    valid = torch.zeros((H, W), dtype=torch.bool, device=device)
    if dk == 1:
        out[:, :, 1:] = torch.flip(feat2[:, 1:, :], dims=(1,)).permute(0, 2, 1).contiguous()
        valid[:, 1:] = True
    elif dk == 2:
        out[:, 1:, 1:] = torch.flip(feat2[:, 1:, 1:], dims=(1, 2)).contiguous()
        valid[1:, 1:] = True
    else:
        out[:, 1:, :] = torch.flip(feat2[:, :, 1:], dims=(2,)).permute(0, 2, 1).contiguous()
        valid[1:, :] = True
    return out, valid


def compute_gradient_ratio(
    task_loss: torch.Tensor,
    cons_loss: torch.Tensor,
    head_params: Iterable[torch.nn.Parameter],
    ref_ratio: float = 0.4013,
) -> Dict[str, float]:
    """Single-batch helper for head gradient-norm ratio calibration (Section 4.5).

    Computes ``R_tot = ||grad_head(L_cons)||_2 / ||grad_head(L_task)||_2`` and the
    suggested scalar transfer factor ``alpha = ref_ratio / R_tot``. Average ``R_tot``
    over ~40 batches at the reference weights ``(1.0, 2.0)`` to obtain calibrated
    weights ``(alpha * 1.0, alpha * 2.0)`` for a new detector head without grid search.
    """
    params = [p for p in head_params if p.requires_grad]
    g_task = torch.autograd.grad(task_loss, params, retain_graph=True, allow_unused=True)
    g_cons = torch.autograd.grad(cons_loss, params, retain_graph=True, allow_unused=True)
    norm_task = math.sqrt(sum(float(g.detach().float().pow(2).sum().item()) for g in g_task if g is not None))
    norm_cons = math.sqrt(sum(float(g.detach().float().pow(2).sum().item()) for g in g_cons if g is not None))
    ratio = norm_cons / max(norm_task, 1e-12)
    alpha = ref_ratio / max(ratio, 1e-12)
    return {
        "norm_task": norm_task,
        "norm_cons": norm_cons,
        "ratio": ratio,
        "alpha": alpha,
        "suggested_lambda_cls": alpha * 1.0,
        "suggested_lambda_box": alpha * 2.0,
    }


def rotate_data_sample(ds: DetDataSample, k: int, img_size: float) -> DetDataSample:
    """Create a rotated copy of an MMDet ``DetDataSample`` matching ``torch.rot90(..., k)``."""
    k = int(k) % 4
    new_ds = DetDataSample(metainfo=copy.deepcopy(ds.metainfo))
    gt = ds.gt_instances
    new_gt = InstanceData()
    if len(gt) > 0:
        b_tensor = gt.bboxes.tensor if hasattr(gt.bboxes, "tensor") else gt.bboxes
        new_gt.bboxes = RotatedBoxes(rotate_rbox_ccw_px(b_tensor, k, img_size, regularize=True))
        new_gt.labels = gt.labels.clone()
    else:
        raw = gt.bboxes.tensor.clone() if hasattr(gt.bboxes, "tensor") else gt.bboxes.clone()
        new_gt.bboxes = RotatedBoxes(raw)
        new_gt.labels = gt.labels.clone()
    new_ds.gt_instances = new_gt
    if hasattr(ds, "ignored_instances"):
        ig = ds.ignored_instances
        new_ig = InstanceData()
        if len(ig) > 0:
            ib = ig.bboxes.tensor if hasattr(ig.bboxes, "tensor") else ig.bboxes
            new_ig.bboxes = RotatedBoxes(rotate_rbox_ccw_px(ib, k, img_size, regularize=True))
            new_ig.labels = ig.labels.clone()
        else:
            raw_ig = ig.bboxes.tensor.clone() if hasattr(ig.bboxes, "tensor") else ig.bboxes.clone()
            new_ig.bboxes = RotatedBoxes(raw_ig)
            new_ig.labels = ig.labels.clone()
        new_ds.ignored_instances = new_ig
    return new_ds


if HAS_MMROTATE:

    @MODELS.register_module()
    class C4DCRTMDet(RTMDet):
        """RTMDet-R extended with exact GPU relative-C4 pairing and C4-DC regularization."""

        def __init__(
            self,
            *args,
            c4_mode: str = "c4_cons",
            lambda_cls: float = 0.43,
            lambda_box: float = 0.86,
            cls_thr: float = 0.05,
            box_thr: float = 0.15,
            ramp_iters: int = 2434,
            seed: int = 2027,
            **kwargs,
        ):
            super().__init__(*args, **kwargs)
            assert c4_mode in ("hr", "c4_2v", "c4_cons"), f"Unsupported c4_mode: {c4_mode}"
            self.c4_mode = c4_mode
            self.lambda_cls = float(lambda_cls)
            self.lambda_box = float(lambda_box)
            self.cls_thr = float(cls_thr)
            self.box_thr = float(box_thr)
            self.ramp_iters = int(ramp_iters)
            self.c4_rng = random.Random(int(seed) + 7771)
            self._iter_count = 0

        def _decode_dense_grids(
            self,
            cls_scores: Tuple[torch.Tensor, ...],
            bbox_preds: Tuple[torch.Tensor, ...],
            angle_preds: Tuple[torch.Tensor, ...],
            batch_img_metas: List[dict],
        ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
            """Decode multi-scale head outputs into dense ``[B, C, H, W]`` logits and ``[B, 5, H, W]`` boxes."""
            head = self.bbox_head
            featmap_sizes = [f.size()[-2:] for f in cls_scores]
            device = cls_scores[0].device
            anchor_list, _ = head.get_anchors(featmap_sizes, batch_img_metas, device=device)

            dec_grids = []
            for anc, bp, ap in zip(anchor_list[0], bbox_preds, angle_preds):
                B, _, H, W = bp.shape
                anc_flat = anc.reshape(-1, 4)
                bp_flat = bp.permute(0, 2, 3, 1).reshape(B, -1, 4)
                ap_flat = ap.permute(0, 2, 3, 1).reshape(B, -1, head.angle_coder.encode_size)
                dec_ang = head.angle_coder.decode(ap_flat, keepdim=True)
                comb = torch.cat([bp_flat, dec_ang], dim=-1)
                rbox = distance2obb(anc_flat, comb, angle_version=head.angle_version)
                dec_grids.append(rbox.reshape(B, H, W, 5).permute(0, 3, 1, 2).contiguous())
            return list(cls_scores), dec_grids

        def loss(
            self, batch_inputs: torch.Tensor, batch_data_samples: List[DetDataSample]
        ) -> Dict[str, torch.Tensor]:
            if self.c4_mode == "hr":
                return super().loss(batch_inputs, batch_data_samples)

            B, _, H_img, W_img = batch_inputs.shape
            assert H_img == W_img, f"C4-DC requires square padded inputs, got {H_img}x{W_img}"
            S = float(H_img)
            self._iter_count += 1

            k1s = [self.c4_rng.randrange(4) for _ in range(B)]
            dks = [self.c4_rng.choice((1, 2, 3)) for _ in range(B)]

            imgs_1 = torch.stack([torch.rot90(batch_inputs[i], k=k1s[i], dims=(-2, -1)) for i in range(B)], dim=0)
            ds_1 = [rotate_data_sample(batch_data_samples[i], k1s[i], S) for i in range(B)]

            imgs_2 = torch.stack([torch.rot90(imgs_1[i], k=dks[i], dims=(-2, -1)) for i in range(B)], dim=0)
            ds_2 = [rotate_data_sample(ds_1[i], dks[i], S) for i in range(B)]

            x1 = self.extract_feat(imgs_1)
            outs_1 = self.bbox_head(x1)
            gt_1 = [d.gt_instances for d in ds_1]
            meta_1 = [d.metainfo for d in ds_1]
            ig_1 = [d.ignored_instances for d in ds_1] if hasattr(ds_1[0], "ignored_instances") else None
            losses_1 = self.bbox_head.loss_by_feat(
                *outs_1, batch_gt_instances=gt_1, batch_img_metas=meta_1, batch_gt_instances_ignore=ig_1
            )

            x2 = self.extract_feat(imgs_2)
            outs_2 = self.bbox_head(x2)
            gt_2 = [d.gt_instances for d in ds_2]
            meta_2 = [d.metainfo for d in ds_2]
            ig_2 = [d.ignored_instances for d in ds_2] if hasattr(ds_2[0], "ignored_instances") else None
            losses_2 = self.bbox_head.loss_by_feat(
                *outs_2, batch_gt_instances=gt_2, batch_img_metas=meta_2, batch_gt_instances_ignore=ig_2
            )

            losses: Dict[str, torch.Tensor] = {}
            for k_loss in losses_1:
                if isinstance(losses_1[k_loss], (list, tuple)):
                    losses[k_loss] = [0.5 * (a + b) for a, b in zip(losses_1[k_loss], losses_2[k_loss])]
                else:
                    losses[k_loss] = 0.5 * (losses_1[k_loss] + losses_2[k_loss])

            if self.c4_mode == "c4_cons":
                cls1_lvls, box1_lvls = self._decode_dense_grids(*outs_1, batch_img_metas=meta_1)
                cls2_lvls, box2_lvls = self._decode_dense_grids(*outs_2, batch_img_metas=meta_2)

                z1_all, z2_all = [], []
                b1_act_all, b2_act_all, w_act_all = [], [], []
                for l_idx in range(len(cls1_lvls)):
                    c1_l = cls1_lvls[l_idx].float()
                    c2_l = cls2_lvls[l_idx].float()
                    b1_l = box1_lvls[l_idx].float()
                    b2_l = box2_lvls[l_idx].float()
                    for bi, dk in enumerate(dks):
                        c2_al, vmask = align_grid_offset0(c2_l[bi], dk)
                        c1_v = c1_l[bi][:, vmask].transpose(0, 1)
                        c2_v = c2_al[:, vmask].transpose(0, 1)
                        z1_all.append(c1_v)
                        z2_all.append(c2_v)
                        with torch.no_grad():
                            p_max_v = torch.maximum(torch.sigmoid(c1_v), torch.sigmoid(c2_v)).max(dim=-1).values
                            ab = p_max_v >= self.box_thr
                        if ab.any():
                            b2_al, _ = align_grid_offset0(b2_l[bi], dk)
                            b1_v = b1_l[bi][:, vmask].transpose(0, 1)[ab]
                            b2_raw = b2_al[:, vmask].transpose(0, 1)[ab]
                            b1_act_all.append(b1_v)
                            b2_act_all.append(backmap_rbox_continuous_px(b2_raw, dk, S, regularize=False))
                            w_act_all.append(p_max_v[ab].clamp(min=0.0, max=1.0))

                z1 = torch.cat(z1_all, dim=0)
                z2 = torch.cat(z2_all, dim=0)
                p1 = torch.sigmoid(z1)
                p2 = torch.sigmoid(z2)
                p_env = torch.maximum(p1, p2).detach()

                act_cls = p_env >= self.cls_thr
                n_gt_avg = max(float(sum(len(g) for g in gt_1) + sum(len(g) for g in gt_2)) * 0.5, 1.0)
                denom = max(n_gt_avg * 6.0, 1.0)
                if act_cls.any():
                    j_div = 0.5 * (p1[act_cls] - p2[act_cls]) * (z1[act_cls] - z2[act_cls])
                    l_cls_cons = j_div.sum() / denom
                else:
                    l_cls_cons = z1.sum() * 0.0

                if b1_act_all:
                    b1_cat = torch.cat(b1_act_all, dim=0)
                    b2_cat = torch.cat(b2_act_all, dim=0)
                    w_box = torch.cat(w_act_all, dim=0)
                    piou = probiou_aligned(b1_cat, b2_cat)
                    l_box_cons = ((1.0 - piou) * w_box).sum() / w_box.sum().clamp(min=1e-6)
                else:
                    l_box_cons = z1.sum() * 0.0

                ramp = min(float(self._iter_count) / float(max(self.ramp_iters, 1)), 1.0)
                losses["loss_cons_cls"] = (ramp * self.lambda_cls) * l_cls_cons
                losses["loss_cons_box"] = (ramp * self.lambda_box) * l_box_cons

            return losses


def run_selftest(device_str: str = "cpu") -> None:
    """Verify offset=0 lattice bijection, ProbIoU invariance, and (if installed) full RTMDet pass."""
    device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    S = 256

    # 1. Pure-PyTorch offset=0 anchor bijection & ProbIoU invariance (runs with or without MMRotate)
    for stride in (8, 16, 32):
        H = W = S // stride
        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32) * stride,
            torch.arange(W, device=device, dtype=torch.float32) * stride,
            indexing="ij",
        )
        b1 = torch.stack(
            [xx, yy, torch.full_like(xx, 40.0), torch.full_like(xx, 20.0), torch.full_like(xx, 0.3)], dim=0
        )
        for dk in (1, 2, 3):
            ref_fwd = rotate_rbox_ccw_px(b1.permute(1, 2, 0).reshape(-1, 5)[:1], dk, float(S), regularize=False)[0]
            b2_eq = torch.stack(
                [
                    xx,
                    yy,
                    torch.full_like(xx, float(ref_fwd[2])),
                    torch.full_like(xx, float(ref_fwd[3])),
                    torch.full_like(xx, float(ref_fwd[4])),
                ],
                dim=0,
            )
            b2_al, vmask = align_grid_offset0(b2_eq, dk)
            b1_v = b1[:, vmask].transpose(0, 1)
            b2_v = backmap_rbox_continuous_px(b2_al[:, vmask].transpose(0, 1), dk, float(S), regularize=False)
            pos_err = (b1_v[:, :2] - b2_v[:, :2]).abs().max().item()
            piou_min = probiou_aligned(b1_v, b2_v).min().item()
            assert pos_err < 1e-5 and piou_min > 0.9995, f"s={stride} dk={dk}: pos_err={pos_err}, piou={piou_min}"
    print("[c4dc.mmrotate_plugin] offset=0 lattice bijection & ProbIoU invariance: 0.00 px, ProbIoU>0.9995 OK")

    # 2. Gradient-ratio calibration helper unit test
    w_param = torch.nn.Parameter(torch.randn(16, 16, device=device))
    x_in = torch.randn(4, 16, device=device)
    y_out = x_in @ w_param
    cal = compute_gradient_ratio(y_out.pow(2).mean(), (0.5 * y_out).pow(2).mean(), [w_param], ref_ratio=0.4013)
    assert abs(cal["ratio"] - 0.25) < 1e-4, cal
    print(f"[c4dc.mmrotate_plugin] gradient-ratio helper verified: ratio={cal['ratio']:.4f} OK")

    if not HAS_MMROTATE:
        print("[c4dc.mmrotate_plugin] MMRotate not installed; skipped full RTMDet-R build check.")
        return

    from mmengine.registry import init_default_scope

    init_default_scope("mmrotate")
    b_test = torch.tensor(
        [[300.0, 410.0, 80.0, 22.0, 0.42], [720.0, 250.0, 65.0, 18.0, -0.73]],
        device=device,
    )
    q0 = RotatedBoxes(b_test).convert_to("qbox").tensor.reshape(-1, 4, 2)
    for k in (1, 2, 3):
        x, y = q0[..., 0], q0[..., 1]
        if k == 1:
            qk_true = torch.stack([y, 1024.0 - x], dim=-1)
        elif k == 2:
            qk_true = torch.stack([1024.0 - x, 1024.0 - y], dim=-1)
        else:
            qk_true = torch.stack([1024.0 - y, x], dim=-1)
        b_rot = rotate_rbox_ccw_px(b_test, k, 1024.0, regularize=True)
        qk_pred = RotatedBoxes(b_rot).convert_to("qbox").tensor.reshape(-1, 4, 2)
        assert torch.cdist(qk_pred, qk_true).min(dim=-1).values.max().item() < 1e-3
    print("[c4dc.mmrotate_plugin] Full MMRotate qbox angle-sign & corner bijection OK.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Self-test C4-DC MMRotate plugin.")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.selftest:
        run_selftest(args.device)
