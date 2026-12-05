"""Shared crown frame from observable preparation and cervical margin only.

Coordinates are in millimetres. No design crown, template, weights or scanner
orientation is required for crown direction. The frame columns are X,Y,Z.
"""
from __future__ import annotations

import numpy as np


def _points(value, name):
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError(f"{name} 必须是至少三个有限三维点")
    return points


def _margin_center(points):
    # Length-weighted closed polyline center: independent of sampling density,
    # cyclic start, winding and a duplicate closing point.
    following = np.roll(points, -1, axis=0)
    lengths = np.linalg.norm(following - points, axis=1)
    total = float(lengths.sum())
    if total <= 1e-6:
        raise ValueError("颈缘线长度过小")
    return ((points + following) * (.5 * lengths[:, None])).sum(0) / total


def get_crown_direction(margin_line, preparation_points):
    """Return cervical center -> preparation center unit vector.

    The preparation centroid is the arithmetic mean of its input points.
    Both arrays must use the same coordinate system. Do not silently guess a
    direction when the preparation center coincides with the margin center.
    """
    line = _points(margin_line, "margin_line")
    prep = _points(preparation_points, "preparation_points")
    origin = _margin_center(line)
    prep_center = prep.mean(axis=0)
    delta = prep_center - origin
    length = float(np.linalg.norm(delta))
    if length <= .1:
        raise ValueError("预备牙中心与颈缘中心距离过小，无法可靠确定冠向")
    return delta / length


def get_preparation_frame(margin_line, preparation_points, *, x_hint=None):
    """Return a right-handed frame for training and inference.

    Z is exactly the margin-center to preparation-center direction.
    A neighbor/arch direction may be provided as x_hint. Without it, use the
    dominant projected margin direction; near-symmetric margins have an
    ambiguous roll and are explicitly marked for review. No GT is accepted.
    """
    line = _points(margin_line, "margin_line")
    prep = _points(preparation_points, "preparation_points")
    origin = _margin_center(line)
    z = get_crown_direction(line, prep)
    a = line - origin
    following = np.roll(a, -1, axis=0)
    lengths = np.linalg.norm(following - a, axis=1)
    # Exact second moment of a piecewise linear closed curve.
    cov = (np.einsum("n,ni,nj->ij", lengths, a, a)
           + np.einsum("n,ni,nj->ij", lengths, following, following)) / 3
    cov += (np.einsum("n,ni,nj->ij", lengths, a, following)
            + np.einsum("n,ni,nj->ij", lengths, following, a)) / 6
    projection = np.eye(3) - np.outer(z,z)
    values, vectors = np.linalg.eigh(projection @ cov @ projection)
    if values[-2] <= 1e-8:
        raise ValueError("颈缘线投影退化，无法构建二维坐标系")
    ratio = float(values[-1] / values[-2])
    x = vectors[:,-1]
    review = False
    if x_hint is not None:
        hint = np.asarray(x_hint, dtype=np.float64)
        if hint.shape != (3,) or not np.isfinite(hint).all():
            raise ValueError("x_hint 必须为有限三维方向")
        x = projection @ hint
        if np.linalg.norm(x) <= 1e-6:
            raise ValueError("x_hint 与冠向平行")
        source = "preparation_center_with_x_hint"
    else:
        # Fix sign using projected preparation asymmetry, not point ordering.
        q = (prep - origin) @ x
        third = float(np.mean(q**3))
        scale = max(float(np.mean(q**2))**1.5, 1e-12)
        if abs(third) > .03 * scale:
            if third < 0:x = -x
        else:
            # Geometry can be symmetric; deterministic world-axis fallback is
            # not an anatomical MD/BL sign and is not rotation invariant.
            if x[np.argmax(np.abs(x))] < 0:x = -x
            review = True
        review = review or ratio < 1.10
        source = "preparation_center_margin_pca"
    x = projection @ x
    x /= np.linalg.norm(x)
    y = np.cross(z,x)
    y /= np.linalg.norm(y)
    frame = np.column_stack((x,y,z))
    matrix = np.eye(4)
    matrix[:3,:3] = frame.T
    matrix[:3,3] = -frame.T @ origin
    return {"origin":origin,"frame":frame,"transform":matrix,
            "direction":z,"preparation_center":prep.mean(0),
            "frame_source":source,"roll_requires_review":bool(review),
            "margin_axis_ratio":ratio}
