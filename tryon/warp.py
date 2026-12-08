"""Smooth landmark warp (thin-plate spline) so a flat-lay garment follows the mannequin."""
from __future__ import annotations
import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator


def tps_maps(src_pts, dst_pts, H, W, smoothing=3.0, step=6):
    """Inverse sampling maps (map_x, map_y): dst pixel -> src position, TPS through landmarks."""
    src = np.array(src_pts, np.float64)
    dst = np.array(dst_pts, np.float64)
    pins = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1],
                     [W // 2, 0], [W // 2, H - 1], [0, H // 2], [W - 1, H // 2]], np.float64)
    rbf = RBFInterpolator(np.vstack([dst, pins]), np.vstack([src, pins]),
                          kernel="thin_plate_spline", smoothing=smoothing)
    nx, ny = -(-W // step), -(-H // step)
    cxs = (np.arange(nx) + 0.5) * step - 0.5
    cys = (np.arange(ny) + 0.5) * step - 0.5
    gx, gy = np.meshgrid(cxs, cys)
    out = rbf(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(gy.shape + (2,)).astype(np.float32)
    mx = cv2.resize(out[..., 0], (nx * step, ny * step), interpolation=cv2.INTER_LINEAR)[:H, :W]
    my = cv2.resize(out[..., 1], (nx * step, ny * step), interpolation=cv2.INTER_LINEAR)[:H, :W]
    return mx, my


def apply_maps(rgb, alpha, map_x, map_y):
    r = cv2.remap(rgb, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.remap(alpha, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                  borderValue=0)
    H, W = alpha.shape
    shift = np.hypot(map_x - np.arange(W)[None, :], map_y - np.arange(H)[:, None])
    mx = float(shift[a > 0.5].max()) if (a > 0.5).any() else 0.0
    return np.clip(r, 0, 255), np.clip(a, 0, 1), mx


def tps_remap(rgb, alpha, src_pts, dst_pts, smoothing=3.0, step=6):
    H, W = alpha.shape
    mx, my = tps_maps(src_pts, dst_pts, H, W, smoothing, step)
    return apply_maps(rgb, alpha, mx, my)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)
