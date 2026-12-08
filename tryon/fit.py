"""Place a segmented garment on the mannequin canvas.

1. Coarse placement: tight garment bbox -> category target box (bottoms get a separate
   waist->crotch and crotch->hem vertical scale so the leg split lands on the mannequin's).
2. Silhouette fit: every row is stretched horizontally (piecewise-linear, run by run) so the
   garment fills the mannequin's silhouette -- shoulders, sleeves, hips, legs -- with no
   neutral base layer left showing round the edges.
Both steps resample RGB and alpha separately (RGB was colour-decontaminated beforehand),
so edges never pick up backdrop colour.
"""
from __future__ import annotations
import cv2
import numpy as np
from scipy import ndimage as ndi
from .mannequin import Mannequin, runs, target_mask
from .landmarks import top_landmarks, bottom_landmarks
from .warp import tps_remap, tps_maps, apply_maps, smoothstep


def _bbox(alpha, thr=0.02):
    ys, xs = np.where(alpha > thr)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _resize(img, size, is_alpha=False):
    tw, th = size
    h, w = img.shape[:2]
    if tw * th < w * h:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_CUBIC if not is_alpha else cv2.INTER_LINEAR
    return cv2.resize(img, (max(tw, 1), max(th, 1)), interpolation=interp)


def _crotch_row(alpha_crop):
    """First row (from the top) from which the garment stays split into two legs."""
    h = alpha_crop.shape[0]
    split = np.array([len(runs(alpha_crop[y] > 0.5, min_gap=3, min_len=4)) >= 2 for y in range(h)])
    for y in range(int(h * 0.15), h):
        if split[y:].mean() > 0.97:
            return y
    return int(h * 0.4)


def _armpit_row(alpha_crop):
    """First row where the outline splits into sleeve | torso (| sleeve) and stays split."""
    h = alpha_crop.shape[0]
    cnt = np.array([len(runs(alpha_crop[y] > 0.5, min_gap=3, min_len=6)) for y in range(h)])
    for y in range(int(h * 0.12), int(h * 0.8)):
        if (cnt[y:y + 8] >= 2).all():
            return y
    return None


def coarse_place(rgb, alpha, m: Mannequin, cfg):
    """Return (rgb_canvas float32 HxWx3, alpha_canvas float32 HxW, info)."""
    H, W = m.body.shape
    x0, y0, x1, y1 = _bbox(alpha)
    crop_rgb = rgb[y0:y1, x0:x1].astype(np.float32)
    crop_a = alpha[y0:y1, x0:x1]
    can_rgb = np.zeros((H, W, 3), np.float32)
    can_a = np.zeros((H, W), np.float32)
    info = {"src_bbox": [int(x0), int(y0), int(x1), int(y1)]}
    if cfg["kind"] == "top":
        bx0, by0, bx1, by1 = (m.X(cfg["box"][0]), m.Y(cfg["box"][1]),
                              m.X(cfg["box"][2]), m.Y(cfg["box"][3]))
        ar = _armpit_row(crop_a)
        info["src_armpit_row"] = None if ar is None else int(ar + y0)
        if ar is None:
            bands = [(0, crop_a.shape[0], by0, by1)]
        else:
            uy = m.Y(cfg["underarm_y"])
            bands = [(0, ar, by0, uy), (ar, crop_a.shape[0], uy, by1)]
        for sa, sb, da, db in bands:
            can_rgb[da:db, bx0:bx1] = _resize(crop_rgb[sa:sb], (bx1 - bx0, db - da))
            can_a[da:db, bx0:bx1] = _resize(crop_a[sa:sb], (bx1 - bx0, db - da), True)
        info["dst_box"] = [bx0, by0, bx1, by1]
        return can_rgb, can_a, info
    wl, wr, wy = cfg["waist"]
    hl1, hl2, hr1, hr2, hy = cfg["hem"]
    bx0, bx1 = m.X(min(wl, hl1)), m.X(max(wr, hr2))
    top, crotch, bottom = m.Y(wy), m.Y(cfg["crotch_y"]), m.Y(hy)
    cr = _crotch_row(crop_a)
    info["src_crotch_row"] = int(cr + y0)
    # keep the crotch inside a sane band so a mis-detection can't squash a leg to nothing
    cr = int(np.clip(cr, 0.2 * crop_a.shape[0], 0.75 * crop_a.shape[0]))
    for (sa, sb, da, db) in ((0, cr, top, crotch), (cr, crop_a.shape[0], crotch, bottom)):
        r = _resize(crop_rgb[sa:sb], (bx1 - bx0, db - da))
        a = _resize(crop_a[sa:sb], (bx1 - bx0, db - da), True)
        can_rgb[da:db, bx0:bx1] = r
        can_a[da:db, bx0:bx1] = a
    info["dst_box"] = [bx0, top, bx1, bottom]
    return can_rgb, can_a, info


def _top_targets(m: Mannequin, cfg, tgt):
    by0 = m.Y(cfg["box"][1])
    long_sleeve = cfg["box"][0] < 320 * m.sx
    if long_sleeve:
        dst = top_landmarks(tgt, m.cx, long_sleeve=True)
        dst["collar"] = (float(m.cx), float(by0))
        return dst
    uy = m.Y(cfg["underarm_y"]) + m.Y(8)
    dst = top_landmarks(tgt, m.cx, fixed={
        "collar": (float(m.cx), float(by0)),
        "armpit_l": (float(m.X(432)), float(uy)), "armpit_r": (float(m.X(682)), float(uy))})
    # sleeve tips: outermost tee pixels in the sleeve rows
    sl = tgt.copy()
    sl[m.Y(440):] = False
    cols = np.where(sl.any(0))[0]
    for tag, x in (("tip_l", cols.min()), ("tip_r", cols.max())):
        dst[tag] = (float(x), float(np.where(sl[:, x])[0].mean()))
    return dst


def _sleeve_axis(mask, armpit, side):
    """Cuff centre of one sleeve: the garment pixels farthest from the armpit joint."""
    ax, ay = armpit
    ys, xs = np.where(mask)
    keep = (xs < ax - 8) if side < 0 else (xs > ax + 8)
    keep &= ys > ay - 10
    ys, xs = ys[keep], xs[keep]
    d = np.hypot(xs - ax, ys - ay)
    far = d >= 0.94 * d.max()
    return float(xs[far].mean()), float(ys[far].mean())


def _rot_scale(vs, vt):
    """2x2 matrix rotating+scaling vector vs onto vt."""
    ls, lt = np.hypot(*vs), np.hypot(*vt)
    th = np.arctan2(vt[1], vt[0]) - np.arctan2(vs[1], vs[0])
    c, sn = np.cos(th), np.sin(th)
    return (lt / ls) * np.array([[c, -sn], [sn, c]]), th


def fit_long_sleeve(can_rgb, can_a, m, cfg, tgt, src_lm, dst_lm, info):
    """Torso: TPS on collar/shoulders/hem.  Sleeves: rotated about the armpit onto the arm axis,
    blended into the torso map with a smooth weight so no seam or tear appears."""
    H, W = can_a.shape
    src_mask = can_a > 0.5
    torso_keys = [k for k in ("collar", "hem_l", "hem_r", "sh1_l", "sh1_r", "sh2_l", "sh2_r",
                              "armpit_l", "armpit_r") if k in src_lm and k in dst_lm]
    tx, ty = tps_maps([src_lm[k] for k in torso_keys], [dst_lm[k] for k in torso_keys], H, W)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mx, my = tx.copy(), ty.copy()
    angles, ws, arm_src = {}, {}, {}
    for side, tag in ((-1, "l"), (1, "r")):
        a_s, a_d = src_lm[f"armpit_{tag}"], dst_lm[f"armpit_{tag}"]
        c_s = _sleeve_axis(src_mask, a_s, side)
        c_d = ((dst_lm[f"tip_{tag}"][0] + dst_lm[f"tipi_{tag}"][0]) / 2,
               (dst_lm[f"tip_{tag}"][1] + dst_lm[f"tipi_{tag}"][1]) / 2)
        Mx, th = _rot_scale((c_s[0] - a_s[0], c_s[1] - a_s[1]), (c_d[0] - a_d[0], c_d[1] - a_d[1]))
        Minv = np.linalg.inv(Mx)
        qx, qy = X - a_d[0], Y - a_d[1]
        sx = a_s[0] + Minv[0, 0] * qx + Minv[0, 1] * qy
        sy = a_s[1] + Minv[1, 0] * qx + Minv[1, 1] * qy
        y_ar = a_d[1]
        y_sh = y_ar - 0.45 * (y_ar - dst_lm["collar"][1])
        w_v = smoothstep(y_sh, y_ar + 14, Y)
        edge = min(a_d[0], dst_lm["hem_l"][0]) if side < 0 else max(a_d[0], dst_lm["hem_r"][0])
        w_s = 1 - smoothstep(edge - 2, edge + 8, X) if side < 0 else smoothstep(edge - 8, edge + 2, X)
        # only borrow pixels that really are sleeve (outside the torso column in the SOURCE)
        on_sleeve = (sx < a_s[0] - 4) if side < 0 else (sx > a_s[0] + 4)
        on_sleeve = cv2.GaussianBlur(on_sleeve.astype(np.float32), (0, 0), 2.0)
        w = (w_v * w_s * on_sleeve).astype(np.float32)
        mx = (1 - w) * mx + w * sx.astype(np.float32)
        my = (1 - w) * my + w * sy.astype(np.float32)
        ws[tag], arm_src[tag] = w, a_s
        angles[tag] = round(float(np.degrees(th)), 1)
    # The torso map must not re-draw sleeve pixels (the cuff sits next to the hem in the flat-lay).
    bad = np.zeros((H, W), np.float32)
    for side, tag in ((-1, "l"), (1, "r")):
        ax, ay = arm_src[tag]
        sleeve_src = (mx < ax - 4) if side < 0 else (mx > ax + 4)
        bad = np.maximum(bad, ((ws[tag] < 0.5) & sleeve_src & (my > ay - 10)).astype(np.float32))
    bad = cv2.GaussianBlur(bad, (0, 0), 1.2)
    info["sleeve_rotation_deg"] = angles
    info["landmarks"] = torso_keys + ["sleeve_axis_l", "sleeve_axis_r"]
    r, a, sh = apply_maps(can_rgb, can_a, mx, my)
    return r, a * (1 - bad), sh


def fit_garment(rgb, alpha, m: Mannequin, cfg):
    can_rgb, can_a, info = coarse_place(rgb, alpha, m, cfg)
    tgt = target_mask(m, cfg)
    src_mask = can_a > 0.5
    long_sleeve = cfg["kind"] == "top" and cfg["box"][0] < 320 * m.sx
    if cfg["kind"] == "top":
        src_lm, dst_lm = top_landmarks(src_mask, m.cx, long_sleeve=long_sleeve), _top_targets(m, cfg, tgt)
    else:
        src_lm, dst_lm = bottom_landmarks(src_mask, m.cx), bottom_landmarks(tgt, m.cx)
    needed = ("armpit_l", "armpit_r", "tip_l", "tipi_l", "tip_r", "tipi_r")
    if long_sleeve and all(k in src_lm and k in dst_lm for k in needed):
        out_rgb, out_a, shift = fit_long_sleeve(can_rgb, can_a, m, cfg, tgt, src_lm, dst_lm, info)
    else:
        keys = [k for k in src_lm if k in dst_lm]
        info["landmarks"] = keys
        out_rgb, out_a, shift = tps_remap(can_rgb, can_a, [src_lm[k] for k in keys],
                                           [dst_lm[k] for k in keys])
        if long_sleeve:
            info["fallback"] = "sleeve landmarks not found; plain TPS used"
    info["max_warp_shift_px"] = round(shift, 1)
    return out_rgb, out_a, tgt, info
