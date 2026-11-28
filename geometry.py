"""Helpers that turn pixels + depth into 3D points and distances."""

import math

import numpy as np


def focal_length_px(image_width: int, hfov_deg: float) -> float:
    """Focal length in pixels from the horizontal field of view."""
    return (image_width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def object_depth(depth_map: np.ndarray, box, central_fraction: float = 0.5) -> float:
    """Median depth (m) of the central part of a box.

    Using only the center avoids picking up background pixels near the box edges.
    """
    h, w = depth_map.shape
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half_w = (x2 - x1) * central_fraction / 2.0
    half_h = (y2 - y1) * central_fraction / 2.0

    xa = int(min(max(cx - half_w, 0), w - 1))
    xb = int(min(max(cx + half_w, xa + 1), w))
    ya = int(min(max(cy - half_h, 0), h - 1))
    yb = int(min(max(cy + half_h, ya + 1), h))

    return float(np.median(depth_map[ya:yb, xa:xb]))


def point_3d(u: float, v: float, z: float, fx: float, fy: float, cx: float, cy: float):
    """Pixel (u, v) with depth z -> 3D point (X, Y, Z) in meters, camera at the origin."""
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.array([x, y, z], dtype=float)


def distance_3d(p1, p2) -> float:
    return float(np.linalg.norm(np.asarray(p1) - np.asarray(p2)))
