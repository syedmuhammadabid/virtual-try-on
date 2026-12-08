"""Find a handful of structural landmarks on a garment outline.

The *same* detector runs on the product outline and on the mannequin's target silhouette,
so correspondences are consistent by construction.
"""
from __future__ import annotations
import numpy as np
from .mannequin import runs


def _central(rs, cx):
    d = [0 if a <= cx < b else min(abs(a - cx), abs(b - cx)) for a, b in rs]
    return rs[int(np.argmin(d))]


def _rows(mask):
    ys = np.where(mask.any(1))[0]
    return int(ys.min()), int(ys.max())


def split_row(mask, y_from, y_to, min_runs=2, sustain=8, min_len=6):
    """First row in [y_from, y_to) from which the outline stays split in >= min_runs runs."""
    cnt = {}
    for y in range(y_from, min(y_to + sustain, mask.shape[0])):
        cnt[y] = len(runs(mask[y], min_gap=3, min_len=min_len))
    for y in range(y_from, y_to):
        if all(cnt.get(y + k, 0) >= min_runs for k in range(sustain)):
            return y
    return None


def bottom_row_corners(mask, cx, y_top, y_bot):
    """Left/right corners of the central run just above the lowest row of that run."""
    widths, edges = {}, {}
    for y in range(y_top, y_bot + 1):
        rs = runs(mask[y], min_gap=3, min_len=6)
        if rs:
            a, b = _central(rs, cx)
            widths[y], edges[y] = b - a, (a, b)
    med = np.median(list(widths.values()))
    ys = [y for y, wd in widths.items() if wd > 0.7 * med]
    y_h = max(ys) - 2
    return edges[y_h][0], edges[y_h][1], y_h


def top_landmarks(mask, cx, long_sleeve=False, fixed=None):
    """collar, armpit_l/r, tip_l/r, hem_l/r.  `fixed` overrides entries (target side).

    tip = outermost point of the sleeve: for short sleeves the extreme left/right pixel,
    for long sleeves the outer-bottom cuff corner (the lowest row of the outer run).
    """
    y0, y1 = _rows(mask)
    xs0 = np.where(mask[y0 + 1])[0]
    lm = {"collar": (float(xs0.mean()), float(y0 + 1))}
    ar = split_row(mask, y0 + int(0.12 * (y1 - y0)), y0 + int(0.8 * (y1 - y0)))
    if ar is not None:
        rs = runs(mask[ar + 3], min_gap=3, min_len=6)
        lm["armpit_l"] = ((rs[0][1] + rs[1][0]) / 2, float(ar + 3))
        lm["armpit_r"] = ((rs[-2][1] + rs[-1][0]) / 2, float(ar + 3))
        if long_sleeve:
            left = right = None
            for y in range(ar, y1 + 1):
                r = runs(mask[y], min_gap=3, min_len=6)
                if len(r) >= 3:
                    left, right = (r[0][0], y), (r[-1][1] - 1, y)
            if left is not None:
                lm["tip_l"], lm["tip_r"] = (float(left[0]), float(left[1])), (float(right[0]), float(right[1]))
                rb = runs(mask[left[1]], min_gap=3, min_len=6)
                lm["tipi_l"], lm["tipi_r"] = (float(rb[0][1] - 1), float(left[1])), (float(rb[-1][0]), float(left[1]))
                ym = int((ar + left[1]) / 2)
                rm = runs(mask[ym], min_gap=3, min_len=6)
                if len(rm) >= 3:
                    lm["slv_ol"], lm["slv_il"] = (float(rm[0][0]), float(ym)), (float(rm[0][1] - 1), float(ym))
                    lm["slv_ir"], lm["slv_or"] = (float(rm[-1][0]), float(ym)), (float(rm[-1][1] - 1), float(ym))
        else:
            cols = np.where(mask.any(0))[0]
            xl, xr = cols.min(), cols.max()
            lm["tip_l"] = (float(xl), float(np.where(mask[:, xl])[0].mean()))
            lm["tip_r"] = (float(xr), float(np.where(mask[:, xr])[0].mean()))
    hl, hr, hy = bottom_row_corners(mask, cx, y0 + int(0.5 * (y1 - y0)), y1)
    lm["hem_l"], lm["hem_r"] = (float(hl), float(hy)), (float(hr), float(hy))
    if fixed:
        lm.update(fixed)
    if "armpit_l" in lm:                       # shoulder line: outer outline at 2 heights
        ya = lm["armpit_l"][1]
        for k, fr in ((1, 0.4), (2, 0.78)):
            y = int(y0 + fr * (ya - y0))
            r = runs(mask[y], min_gap=3, min_len=6)
            if r:
                lm[f"sh{k}_l"], lm[f"sh{k}_r"] = (float(r[0][0]), float(y)), (float(r[-1][1] - 1), float(y))
    return lm


def bottom_landmarks(mask, cx):
    """waist_l/r, crotch, hem (outer/inner, both legs), mid-leg points."""
    y0, y1 = _rows(mask)
    rs = runs(mask[y0 + 4], min_gap=3, min_len=6)
    lm = {"waist_l": (float(rs[0][0]), float(y0 + 4)), "waist_r": (float(rs[-1][1]), float(y0 + 4))}
    cr = split_row(mask, y0 + int(0.15 * (y1 - y0)), y0 + int(0.8 * (y1 - y0)), 2, 6)
    if cr is None:
        cr = y0 + int(0.4 * (y1 - y0))
    rs = runs(mask[cr + 6], min_gap=3, min_len=4)
    if len(rs) >= 2:
        lm["crotch"] = ((rs[0][1] + rs[-1][0]) / 2, float(cr))
    # hem row = where either leg's width collapses (slanted hems) or the garment ends
    wd = {}
    for y in range(cr + 6, y1 + 1):
        r = runs(mask[y], min_gap=3, min_len=4)
        wd[y] = (r[0][1] - r[0][0], r[-1][1] - r[-1][0]) if len(r) >= 2 else (0, 0)
    y_hem = y1 - 3
    ys = sorted(wd)
    for y in ys:
        prev = [wd[k] for k in range(max(ys[0], y - 25), y)]
        if not prev:
            continue
        if wd[y][0] < 0.6 * max(v[0] for v in prev) or wd[y][1] < 0.6 * max(v[1] for v in prev):
            y_hem = y - 2
            break
    def legs_at(y, tag):
        r = runs(mask[y], min_gap=3, min_len=4)
        if len(r) < 2:
            return
        (a, b), (c, d) = r[0], r[-1]
        lm[f"{tag}_ol"], lm[f"{tag}_il"] = (float(a), float(y)), (float(b), float(y))
        lm[f"{tag}_ir"], lm[f"{tag}_or"] = (float(c), float(y)), (float(d), float(y))
    legs_at(y_hem, "hem")
    legs_at(int((cr + y_hem) / 2), "mid")
    return lm
