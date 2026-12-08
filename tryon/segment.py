"""Garment segmentation for clean flat-lay product photos (CPU only, no model downloads).

Pipeline: estimate backdrop colour from the image border -> colour-distance seed ->
GrabCut refinement -> connected-component / hole cleanup -> soft alpha -> colour
decontamination (so no backdrop-grey halo survives on the edge pixels).
"""
from __future__ import annotations
import cv2
import numpy as np
from scipy import ndimage as ndi


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)


def estimate_backdrop(rgb: np.ndarray, border: int = 6) -> np.ndarray:
    """Median Lab colour of the outer frame (the studio backdrop)."""
    lab = _lab(rgb)
    ring = np.concatenate([
        lab[:border].reshape(-1, 3), lab[-border:].reshape(-1, 3),
        lab[:, :border].reshape(-1, 3), lab[:, -border:].reshape(-1, 3)])
    return np.median(ring, axis=0)


def backdrop_like(lab: np.ndarray, bg: np.ndarray, tau_ab: float = 2.6, shadow_depth: float = 95.0):
    """Pixels that are backdrop *or soft contact shadow on the backdrop*.

    A shadow keeps the backdrop's hue (a*,b* unchanged) and only loses lightness, so
    "neutral chroma and still fairly light" separates it from any coloured garment
    and from dark neutral garments (black/charcoal sit far below `shadow_depth`).
    """
    d_ab = np.abs(lab[..., 1:] - bg[1:]).max(axis=2)
    return (d_ab < tau_ab) & (lab[..., 0] > bg[0] - shadow_depth)


def segment_garment(rgb: np.ndarray, keep_components: int = 2):
    """Return (alpha float32 0..1, info dict). `rgb` is uint8 HxWx3."""
    h, w = rgb.shape[:2]
    lab = _lab(rgb)
    bg = estimate_backdrop(rgb)
    bgl = backdrop_like(lab, bg)
    d_all = np.linalg.norm(lab - bg, axis=2)
    d_all[bgl] = 0.0                       # shadows count as backdrop
    border_mask = np.zeros((h, w), bool)
    border_mask[:6] = border_mask[-6:] = True
    border_mask[:, :6] = border_mask[:, -6:] = True

    sure_fg = ndi.binary_opening(d_all > 18.0, iterations=2)
    sure_bg = bgl | (d_all < 4.0)
    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    gc[d_all > 7.0] = cv2.GC_PR_FGD
    gc[sure_bg] = cv2.GC_BGD
    gc[sure_fg] = cv2.GC_FGD
    gc[border_mask] = cv2.GC_BGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc, None, bgd, fgd, 3,
                cv2.GC_INIT_WITH_MASK)
    hard = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    hard &= ~(bgl & ~sure_fg)              # never let GrabCut keep shadow/backdrop

    lbl, n = ndi.label(hard)
    if n == 0:
        return np.zeros((h, w), np.float32), {"error": "no foreground found"}
    sizes = ndi.sum(hard, lbl, range(1, n + 1))
    order = np.argsort(sizes)[::-1]
    keep = [i + 1 for i in order[:keep_components] if sizes[i] >= 0.05 * sizes[order[0]]]
    hard = np.isin(lbl, keep)
    hard = ndi.binary_closing(hard, iterations=1)

    # Holes: fill pinholes caused by pale trims/zips, but KEEP real openings
    # (the gap between a sleeve and the torso, between the legs, ...).
    holes = ndi.binary_fill_holes(hard) & ~hard
    hl, hn = ndi.label(holes)
    kept_gaps = 0
    for i in range(1, hn + 1):
        comp = hl == i
        frac_bg = float(bgl[comp].mean())
        if frac_bg < 0.5 or comp.sum() < 30:
            hard |= comp
        else:
            kept_gaps += 1
    hard = ndi.binary_opening(hard, iterations=1)
    lbl, n = ndi.label(hard)
    if n > 1:
        sizes = ndi.sum(hard, lbl, range(1, n + 1))
        order = np.argsort(sizes)[::-1]
        keep = [i + 1 for i in order[:keep_components] if sizes[i] >= 0.05 * sizes[order[0]]]
        hard = np.isin(lbl, keep)

    # Grey fringe: on coloured garments, drop low-chroma pixels hugging the outline
    # (backdrop shading trapped in gaps / along edges). Neutral garments are left alone.
    chroma = np.linalg.norm(lab[..., 1:] - 128.0, axis=2)
    interior = ndi.binary_erosion(hard, iterations=6)
    if interior.any():
        g_chroma = float(np.median(chroma[interior]))
        g_l = float(np.median(lab[..., 0][interior]))
        if g_chroma > 14:
            fringe = hard & ~interior & (chroma < 0.3 * g_chroma) & (lab[..., 0] > g_l + 20)
            hard = hard & ~ndi.binary_dilation(fringe, iterations=1)
            hard = ndi.binary_opening(hard, iterations=1)

    # Soft alpha: ~1px feather centred half a pixel inside the hard edge.
    dist_in = ndi.distance_transform_edt(hard)
    dist_out = ndi.distance_transform_edt(~hard)
    signed = np.where(hard, dist_in - 0.5, -(dist_out - 0.5))
    alpha = np.clip(signed + 0.5, 0.0, 1.0).astype(np.float32)
    alpha = np.clip((alpha - 0.15) / 0.85, 0, 1)
    info = {"backdrop_lab": bg.round(1).tolist(), "components": int(len(keep)),
            "real_gaps_kept": kept_gaps}
    return alpha, info


def decontaminate(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Replace edge/transparent colours with the nearest fully-opaque interior colour.

    Removes backdrop bleed (halos) from semi-transparent pixels and gives fully
    transparent pixels a sane colour too (viewers that ignore alpha show no ghost).
    """
    core = ndi.binary_erosion(alpha > 0.995, iterations=1)
    if not core.any():
        core = alpha > 0.5
    _, (iy, ix) = ndi.distance_transform_edt(~core, return_indices=True)
    filled = rgb[iy, ix]
    out = rgb.copy()
    edge = ~core
    out[edge] = filled[edge]
    return out
