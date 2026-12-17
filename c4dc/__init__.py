"""Relative-C4 Dense Consistency (C4-DC) for Oriented Object Detection."""

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "rotate_points",
    "inverse_rotate_points",
    "inverse_rotate_points_pixel_index",
    "canvas_size_for_angle",
    "forward_warp_matrix_cv2",
    "forward_poly_continuous",
    "backmap_poly_continuous",
    "backmap_rot90_rect",
]


def __getattr__(name: str):
    if name in __all__:
        from c4dc import geometry

        return getattr(geometry, name)
    raise AttributeError(f"module 'c4dc' has no attribute {name!r}")
