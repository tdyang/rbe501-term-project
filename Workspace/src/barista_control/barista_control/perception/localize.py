"""Localize the mug and pitcher in an overhead RGB-D frame.

    world_points(depth, K, T_wc)       per-pixel world xyz (nan where no depth)
    color_masks(rgb)                   {'cup': red, 'pitcher': unsaturated (any brightness)}
    localize(mask, pts, ...)           (x, y, z_top, yaw) of the best-matching blob

A blob is the color mask gated to z > z_min (drops the table and scale plate),
hole-filled (the open top shows the inside), then scored by its inscribed radius
(the distance-transform peak, which ignores the handle/spout) against the
expected rim radius. The farthest blob pixel from that center marks the handle
or spout, giving the yaw.
"""
import cv2
import numpy as np


def world_points(depth, K, T_wc):
    """(H, W, 3) world points from a metric depth image (optical frame, z forward)."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=-1)
    return p @ T_wc[:3, :3].T + T_wc[:3, 3]


def color_masks(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((h < 10) | (h > 170)) & (s > 120) & (v > 40)
    return {'cup': red, 'pitcher': s < 80}      # depth gating does the rest


def localize(mask, pts, K, T_wc, radius, z_min=0.79, tol=0.35):
    """Best blob whose inscribed radius is within `tol` (relative) of `radius`.
    Returns (x, y, z_top, yaw, r_inscribed) in world, or None. The center ray is
    intersected with the rim plane (the center pixel may see the vessel floor)."""
    cam = T_wc[:3, 3]
    m = (mask & (np.nan_to_num(pts[..., 2], nan=-1.0) > z_min)).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best, best_err = None, tol
    for c in contours:
        blob = np.zeros_like(m)
        cv2.drawContours(blob, [c], -1, 1, cv2.FILLED)
        xyz = pts[blob.astype(bool)]
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        if len(xyz) < 20:
            continue
        z_top = np.percentile(xyz[:, 2], 95)
        dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        v, u = np.unravel_index(np.argmax(dist), dist.shape)
        ray = T_wc[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        centre = cam + ray * (z_top - cam[2]) / ray[2]
        r_in = dist[v, u] * (cam[2] - z_top) / K[0, 0]      # pixels -> m at the rim plane
        err = abs(r_in / radius - 1)
        if err < best_err:
            d = xyz[:, :2] - centre[:2]
            far = d[np.argmax(np.einsum('ij,ij->i', d, d))]
            best, best_err = (centre[0], centre[1], z_top, np.arctan2(far[1], far[0]), r_in), err
    return best
