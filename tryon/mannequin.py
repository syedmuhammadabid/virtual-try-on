"""Analyse a mannequin reference: where is the body, the neutral base layers, the arms/legs.

The supplied reference wears a neutral grey tee + shorts ("base layers"). The garment we
render replaces the base layer of its own kind (top replaces the tee, bottom replaces the
shorts); the other base layer stays visible, which is how the reference is meant to be used.
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np
from scipy import ndimage as ndi
from .config import REF_SIZE


def runs(row: np.ndarray, min_gap: int = 2, min_len: int = 2):
    """Half-open [a, b) runs of True in a 1-D bool array; gaps < min_gap are bridged."""
    if not row.any():
        return []
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    out = []
    for a, b in zip(starts, ends):
        if out and a - out[-1][1] < min_gap:
            out[-1] = (out[-1][0], int(b))
        else:
            out.append((int(a), int(b)))
    return [(a, b) for a, b in out if b - a >= min_len]


@dataclass
class Mannequin:
    rgb: np.ndarray            # HxWx3 uint8, untouched reference
    body: np.ndarray           # bool, whole mannequin silhouette (no floor shadow rows >1236)
    tee: np.ndarray            # bool, neutral base top
    shorts: np.ndarray         # bool, neutral base bottom
    sx: float                  # x scale vs the config's REF_SIZE
    sy: float
    cx: int                    # body centre line

    @property
    def size(self):
        return self.rgb.shape[1], self.rgb.shape[0]

    def X(self, v):  # config x -> this mannequin
        return int(round(v * self.sx))

    def Y(self, v):
        return int(round(v * self.sy))


def analyse(rgb: np.ndarray) -> Mannequin:
    h, w = rgb.shape[:2]
    sx, sy = w / REF_SIZE[0], h / REF_SIZE[1]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg = np.median(lab[:20, :20].reshape(-1, 3), axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    body = ndi.binary_opening(dist > 9, iterations=2)
    lbl, n = ndi.label(body)
    if n == 0:
        raise ValueError("mannequin reference: could not find a body against the backdrop")
    body = lbl == (1 + int(np.argmax(ndi.sum(body, lbl, range(1, n + 1)))))
    body[int(1236 * sy):] = False            # drop the floor shadow
    dark = ndi.binary_opening(lab[..., 0] < 135, iterations=2) & body
    lbl, n = ndi.label(dark)
    dark = lbl == (1 + int(np.argmax(ndi.sum(dark, lbl, range(1, n + 1)))))
    split = int(640 * sy)
    yy = np.arange(h)[:, None]
    tee = dark & (yy < split)
    shorts = dark & (yy >= split)
    cx = int(np.where(body.any(0))[0][[0, -1]].mean())
    return Mannequin(rgb, body, tee, shorts, sx, sy, cx)


def _pad_run(a, b, left, right):
    return a - left, b + right


def target_mask(m: Mannequin, cfg: dict) -> np.ndarray:
    """Silhouette the garment should fill, per category (bool HxW)."""
    h, w = m.body.shape
    out = np.zeros((h, w), bool)
    if cfg["kind"] == "top":
        long_sleeve = cfg["box"][0] < 320 * m.sx
        out |= ndi.binary_dilation(m.tee, iterations=3)
        if long_sleeve:
            y_end = m.Y(cfg["box"][3]) - m.Y(8)
            split = int(640 * m.sy)
            for y in range(split, y_end):                 # hem continues straight down
                out[y] = out[split - 1]
            for y in range(m.Y(380), y_end):              # sleeves follow the arms
                for a, b in runs(m.body[y]):
                    mid = (a + b) / 2
                    if abs(mid - m.cx) < m.X(150):
                        continue
                    a2, b2 = (a - m.X(9), b + m.X(1)) if mid < m.cx else (a - m.X(1), b + m.X(9))
                    out[y, max(a2, 0):min(b2, w)] = True
        return out

    # ---- bottoms: smooth, garment-like leg tubes instead of skin-tight muscle outlines
    waist_y, hem_y = m.Y(cfg["waist"][2]), m.Y(cfg["hem"][4])
    crotch_y = m.Y(cfg["crotch_y"])
    short = cfg["hem"][4] < 900
    pad_out, pad_in = (m.X(5), m.X(2)) if short else (m.X(12), m.X(3))
    legs = {}
    for y in range(crotch_y + m.Y(10), hem_y):
        cand = [(a, b) for a, b in runs(m.body[y]) if m.X(395) <= (a + b) / 2 <= m.X(730)
                and b - a > m.X(6)]
        if len(cand) == 2:
            legs[y] = (cand[0][0], cand[0][1], cand[1][0], cand[1][1])
    ys = np.array(sorted(legs))
    arr = np.array([legs[y] for y in ys], float)
    deg = 1 if short else 2
    fit = [np.polyfit(ys, arr[:, k], deg) for k in range(4)]
    for y in range(waist_y, hem_y):
        if y < crotch_y:
            cand = [(a, b) for a, b in runs(m.body[y]) if m.X(395) <= (a + b) / 2 <= m.X(730)
                    and b - a > m.X(60)]
            if cand:
                a, b = cand[0][0], cand[-1][1]
                out[y, a - m.X(4): b + m.X(4)] = True
            continue
        l1, r1, l2, r2 = (np.polyval(f, y) for f in fit)
        if l2 - r1 < m.X(6):                              # keep a visible gap between legs
            mid = (r1 + l2) / 2
            r1, l2 = mid - m.X(3), mid + m.X(3)
        out[y, int(l1 - pad_out): int(r1 + pad_in)] = True
        out[y, int(l2 - pad_in): int(r2 + pad_out)] = True
    return out
