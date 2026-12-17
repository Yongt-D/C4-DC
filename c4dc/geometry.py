"""Exact continuous-coordinate C4 and SO(2) geometry transforms.

Box coordinates in oriented object detectors (Ultralytics YOLO-OBB and OpenMMLab
MMRotate) follow the continuous pixel-extent convention where pixel index ``i``
spans ``[i, i + 1)``, so an image of shape ``(H, W)`` covers ``[0, W] x [0, H]``.
Accordingly, the exact inverse of counter-clockwise ``np.rot90(img, k)`` uses
``W - y`` and ``H - x`` rather than the integer pixel-index inverse ``W - 1 - y``.

This module depends only on NumPy (and OpenCV inside the optional SO(2) selftest),
so it can be imported identically in both Ultralytics and MMRotate environments.
"""
from __future__ import annotations

import math
import numpy as np


def rotate_points(points: np.ndarray, k: int, width: int, height: int) -> np.ndarray:
    """Forward-map continuous coordinates from the canonical image into ``np.rot90(img, k)``.

    Args:
        points: Array of shape ``(..., 2)`` in ``(x, y)`` order.
        k: Number of 90-degree counter-clockwise turns in ``{0, 1, 2, 3}``.
        width: Original (unrotated) image width ``W``.
        height: Original (unrotated) image height ``H``.
    """
    k = int(k) % 4
    out = np.array(points, dtype=np.float64, copy=True)
    if k == 0 or out.size == 0:
        return out
    x = out[..., 0].copy()
    y = out[..., 1].copy()
    if k == 1:
        out[..., 0], out[..., 1] = y, width - x
    elif k == 2:
        out[..., 0], out[..., 1] = width - x, height - y
    else:  # k == 3
        out[..., 0], out[..., 1] = height - y, x
    return out


def inverse_rotate_points(points: np.ndarray, k: int, width: int, height: int) -> np.ndarray:
    """Exact continuous inverse mapping from ``np.rot90(img, k)`` back to ``[0, W] x [0, H]``.

    Args:
        points: Array of shape ``(..., 2)`` in rotated-view ``(x, y)`` coordinates.
        k: Counter-clockwise quarter-turn count ``{0, 1, 2, 3}`` used to rotate the image.
        width: Original image width ``W``.
        height: Original image height ``H``.
    """
    k = int(k) % 4
    out = np.array(points, dtype=np.float64, copy=True)
    if k == 0 or out.size == 0:
        return out
    x = out[..., 0].copy()
    y = out[..., 1].copy()
    if k == 1:
        out[..., 0], out[..., 1] = width - y, x
    elif k == 2:
        out[..., 0], out[..., 1] = width - x, height - y
    else:  # k == 3
        out[..., 0], out[..., 1] = y, height - x
    return out


def inverse_rotate_points_pixel_index(points: np.ndarray, k: int, width: int, height: int) -> np.ndarray:
    """Pixel-index inverse (``W - 1 - y``, ``H - 1 - x``) for ablation comparison only.

    Exact for discrete pixel indices, but introduces a deterministic 1-pixel offset
    on continuous bounding-box coordinates: ``(-1, 0)`` at 90 deg, ``(-1, -1)`` at
    180 deg, and ``(0, -1)`` at 270 deg.
    """
    k = int(k) % 4
    out = np.array(points, dtype=np.float64, copy=True)
    if k == 0 or out.size == 0:
        return out
    x = out[..., 0].copy()
    y = out[..., 1].copy()
    if k == 1:
        out[..., 0], out[..., 1] = (width - 1.0) - y, x
    elif k == 2:
        out[..., 0], out[..., 1] = (width - 1.0) - x, (height - 1.0) - y
    else:  # k == 3
        out[..., 0], out[..., 1] = y, (height - 1.0) - x
    return out


def canvas_size_for_angle(side: int, deg: float, stride: int = 32) -> int:
    """Stride-aligned circumscribed square canvas preventing border clipping at 1.0x scale."""
    rad = math.radians(deg)
    raw = side * (abs(math.cos(rad)) + abs(math.sin(rad)))
    if abs(raw - round(raw)) < 1e-6:
        raw = round(raw)
    return int(math.ceil(raw / stride) * stride)


def forward_warp_matrix_cv2(h: int, w: int, deg: float, w_out: int) -> np.ndarray:
    """2x3 OpenCV affine matrix rotating pixel centers CCW by ``deg`` around ``(w/2, h/2)``."""
    rad = math.radians(deg)
    c, sn = math.cos(rad), math.sin(rad)
    cx_in = w / 2.0 - 0.5
    cy_in = h / 2.0 - 0.5
    cx_out = w_out / 2.0 - 0.5
    tx = cx_out - (c * cx_in + sn * cy_in)
    ty = cx_out - (-sn * cx_in + c * cy_in)
    return np.array([[c, sn, tx], [-sn, c, ty]], dtype=np.float64)


def forward_poly_continuous(pts_can: np.ndarray, h: int, w: int, deg: float, w_out: int) -> np.ndarray:
    """Exact continuous forward rotation from ``[0, w] x [0, h]`` into ``w_out x w_out``."""
    pts = np.asarray(pts_can, dtype=np.float64)
    if pts.size == 0:
        return pts.copy()
    rad = math.radians(deg)
    c, sn = math.cos(rad), math.sin(rad)
    x = pts[..., 0] - w / 2.0
    y = pts[..., 1] - h / 2.0
    xr = c * x + sn * y + w_out / 2.0
    yr = -sn * x + c * y + w_out / 2.0
    return np.stack([xr, yr], axis=-1)


def backmap_poly_continuous(pts_rot: np.ndarray, h: int, w: int, deg: float, w_out: int) -> np.ndarray:
    """Exact continuous inverse mapping from rotated ``w_out x w_out`` canvas back to ``[0, w] x [0, h]``."""
    pts = np.asarray(pts_rot, dtype=np.float64)
    if pts.size == 0:
        return pts.copy()
    rad = math.radians(deg)
    c, sn = math.cos(rad), math.sin(rad)
    x = pts[..., 0] - w_out / 2.0
    y = pts[..., 1] - w_out / 2.0
    x0 = c * x - sn * y + w / 2.0
    y0 = sn * x + c * y + h / 2.0
    return np.stack([x0, y0], axis=-1)


def backmap_rot90_rect(pts_rot: np.ndarray, h: int, w: int, k: int) -> np.ndarray:
    """Alias for exact continuous inverse of ``np.rot90(img[h, w], k)``."""
    return inverse_rotate_points(pts_rot, k, width=w, height=h)


def selftest() -> None:
    """Verify exact C4 continuous vs. pixel-index geometry and SO(2) round-trip accuracy."""
    rng = np.random.default_rng(2027)
    shapes = ((7, 11), (11, 7), (8, 8), (5, 9), (1024, 1024), (1024, 525), (863, 1024))
    expected_offset = {1: (1.0, 0.0), 2: (1.0, 1.0), 3: (0.0, 1.0)}

    for height, width in shapes:
        for k in range(4):
            img = np.zeros((height, width), dtype=np.uint8)
            x0 = int(rng.integers(0, width - 1))
            y0 = int(rng.integers(0, height - 1))
            x1 = int(rng.integers(x0 + 1, width + 1))
            y1 = int(rng.integers(y0 + 1, height + 1))
            img[y0:y1, x0:x1] = 1

            rows, cols = np.nonzero(np.rot90(img, k))
            rx0, ry0, rx1, ry1 = int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1
            corners = np.array([[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]], dtype=np.float64)
            back = inverse_rotate_points(corners, k, width, height)
            got = (back[:, 0].min(), back[:, 1].min(), back[:, 0].max(), back[:, 1].max())
            assert got == (x0, y0, x1, y1), f"C4 inverse mismatch for k={k} on {height}x{width}: {got}"

            fwd = rotate_points(np.array([[x0, y0], [x1, y1]], dtype=np.float64), k, width, height)
            assert (fwd[:, 0].min(), fwd[:, 1].min(), fwd[:, 0].max(), fwd[:, 1].max()) == (rx0, ry0, rx1, ry1)

            pts = rng.uniform(0.0, 1.0, (32, 4, 2)) * np.array([width, height], dtype=np.float64)
            err = np.abs(inverse_rotate_points(rotate_points(pts, k, width, height), k, width, height) - pts).max()
            assert err < 1e-9, f"Round-trip error {err}"
            if k > 0:
                diff = inverse_rotate_points(pts, k, width, height) - inverse_rotate_points_pixel_index(
                    pts, k, width, height
                )
                assert np.abs(diff.reshape(-1, 2) - np.array(expected_offset[k])).max() < 1e-9

    # Verify SO(2) analytic round-trip and OpenCV pixel identity at 0/90 deg if cv2 is installed
    rect = np.array([[220.0, 310.0], [340.0, 310.0], [340.0, 390.0], [220.0, 390.0]], dtype=np.float64)
    for h, w in ((1024, 1024), (917, 1024)):
        for deg in (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0):
            w_out = canvas_size_for_angle(max(h, w), deg)
            rec = backmap_poly_continuous(forward_poly_continuous(rect, h, w, deg, w_out), h, w, deg, w_out)
            assert float(np.abs(rec - rect).max()) < 1e-11

    try:
        import cv2

        s = 256
        img_rgb = rng.integers(0, 256, size=(s, s, 3), dtype=np.uint8)
        for deg, k in ((0.0, 0), (90.0, 1)):
            w_out = canvas_size_for_angle(s, deg)
            assert w_out == s
            M = forward_warp_matrix_cv2(s, s, deg, w_out)
            warped = cv2.warpAffine(
                img_rgb, M, (w_out, w_out), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114),
            )
            assert int(np.abs(warped.astype(int) - np.rot90(img_rgb, k).astype(int)).max()) == 0
    except ImportError:
        pass

    print(f"[c4dc.geometry] selftest passed: {len(shapes)} shapes x 4 C4 turns + 7-angle SO(2) verified.")


if __name__ == "__main__":
    selftest()
