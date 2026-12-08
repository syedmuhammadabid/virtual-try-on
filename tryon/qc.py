"""Automatic quality checks + review flags + preview images."""
from __future__ import annotations
import cv2
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw


def _lab(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)


def evaluate(prod, ref, m, cfg, cat, seg_info, fit_info, A, G, base, man_png, resid, product, details):
    H, W = A.shape
    checks, flags = {}, []
    checks["canvas_matches_reference"] = (man_png.shape[1], man_png.shape[0]) == (ref.shape[1], ref.shape[0])

    # 1. opaque pixels identical in both outputs (and overlay on the mannequin reproduces it)
    op = A == 255
    checks["opaque_pixels"] = int(op.sum())
    checks["opaque_max_diff_vs_mannequin"] = int(np.abs(man_png[op].astype(int) - G[op].astype(int)).max()) if op.any() else 0
    # transparent PNG laid on the mannequin OUTPUT: identical everywhere the garment is opaque,
    # and any difference is confined to the 1px anti-aliased edge (those pixels get blended twice)
    on_out = composite_ref(G, A, man_png)
    d_out = np.abs(on_out.astype(int) - man_png.astype(int)).max(axis=2)
    checks["overlay_on_output_diff_on_opaque_px"] = int(d_out[op].max()) if op.any() else 0
    checks["overlay_on_output_diff_outside_edge_px"] = int(d_out[~((A > 0) & (A < 255))].max())
    # transparent PNG laid on the ORIGINAL reference: must reproduce the output except where
    # leftover base-layer pixels were repainted
    on_ref = composite_ref(G, A, ref)
    d_ref = np.abs(on_ref.astype(int) - man_png.astype(int)).max(axis=2)
    checks["overlay_on_reference_px_differing"] = int((d_ref > 0).sum())
    checks["overlay_on_reference_px_differing_outside_repaired"] = int(((d_ref > 0) & ~resid).sum())

    # 2. edges: colour bleed from the product backdrop into semi-transparent pixels
    semi = (A > 0) & (A < 255)
    if semi.any():
        bg = np.array(seg_info["backdrop_lab"], np.float32)
        d = np.linalg.norm(_lab(G)[semi] - bg, axis=1)
        checks["edge_pixels"] = int(semi.sum())
        checks["edge_backdrop_bleed_pct"] = round(float((d < 10).mean() * 100), 2)
    else:
        checks["edge_pixels"] = 0
        checks["edge_backdrop_bleed_pct"] = 0.0

    # 3. coverage / residue of the neutral base layer
    checks["repaired_base_pixels"] = int(resid.sum())
    checks["repaired_base_pct_of_canvas"] = round(float(resid.mean() * 100), 3)
    ys, xs = np.where(A > 127)
    checks["garment_bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    lbl, n = ndi.label(A > 127)
    sizes = ndi.sum(A > 127, lbl, range(1, n + 1)) if n else []
    checks["components"] = int(sum(s > 0.005 * A.size for s in sizes))
    checks["max_warp_shift_px"] = fit_info.get("max_warp_shift_px")
    checks["sleeve_rotation_deg"] = fit_info.get("sleeve_rotation_deg")

    # ---- flags -> REVIEW
    if not checks["canvas_matches_reference"]:
        flags.append("output size differs from the reference")
    if checks["overlay_on_reference_px_differing_outside_repaired"] != 0:
        flags.append("overlay on the reference differs from the output outside repaired pixels")
    if checks["opaque_max_diff_vs_mannequin"] != 0:
        flags.append("opaque pixels differ between the two PNGs")
    if checks["edge_backdrop_bleed_pct"] > 15:
        flags.append(f"{checks['edge_backdrop_bleed_pct']}% of edge pixels look like backdrop (possible halo)")
    if checks["repaired_base_pct_of_canvas"] > 0.6:
        flags.append("garment leaves a lot of the mannequin's base layer uncovered (repainted)")
    if checks["components"] > (2 if cfg["kind"] == "bottom" else 1):
        flags.append(f"garment split into {checks['components']} pieces")
    if (fit_info.get("max_warp_shift_px") or 0) > 130:
        flags.append("heavy warp needed (garment shape differs a lot from the mannequin)")
    if fit_info.get("fallback"):
        flags.append(fit_info["fallback"])
    if cfg.get("review"):
        flags.append(cfg["desc"])
    h, w = prod.shape[:2]
    if min(h, w) < 500:
        flags.append(f"low-resolution product photo ({w}x{h}); fine detail will be soft")
    gw = fit_info["src_bbox"][2] - fit_info["src_bbox"][0]
    gh = fit_info["src_bbox"][3] - fit_info["src_bbox"][1]
    if max(gw, gh) < 0.55 * max(h, w):
        flags.append("garment fills little of the photo; detail may be insufficient")
    ml = np.array(seg_info["backdrop_lab"])
    if abs(ml[1] - 128) > 6 or abs(ml[2] - 128) > 6:
        flags.append("backdrop is strongly coloured; segmentation less reliable")
    return {"status": "REVIEW" if flags else "OK", "review_reasons": flags, "checks": checks,
            "segmentation": seg_info, "fit": {k: v for k, v in fit_info.items()
                                              if k not in ("landmarks_src", "landmarks_dst")},
            "detail_views": [{"file": n, "size": f"{s[1]}x{s[0]}",
                              "note": "validated; not used for rendering in this version"} for n, s in details],
            "source_size": f"{w}x{h}"}


def composite_ref(G, A, base):
    a = A.astype(np.uint16)[..., None]
    return ((G.astype(np.uint16) * a + base.astype(np.uint16) * (255 - a) + 127) // 255).astype(np.uint8)


def _checker(h, w, s=16):
    yy, xx = np.mgrid[0:h, 0:w]
    c = ((yy // s + xx // s) % 2).astype(np.uint8)
    return np.where(c[..., None] == 0, 235, 200).astype(np.uint8).repeat(3, 2)[..., :3]


def write_previews(out_dir, name, prod, ref, base, A, G, man_png):
    H, W = A.shape
    light = composite_ref(G, A, np.full((H, W, 3), 245, np.uint8))
    dark = composite_ref(G, A, np.full((H, W, 3), 24, np.uint8))
    chk = composite_ref(G, A, _checker(H, W))
    on_man = composite_ref(G, A, ref)                # transparent PNG laid on the ORIGINAL reference
    diff = np.abs(on_man.astype(int) - man_png.astype(int)).max(axis=2)
    ndiff = int((diff > 0).sum())

    def fit(img, h=560):
        s = h / img.shape[0]
        return cv2.resize(img, (int(img.shape[1] * s), h), interpolation=cv2.INTER_AREA)

    def label(img, text):
        im = Image.fromarray(img)
        ImageDraw.Draw(im).rectangle([0, 0, 260, 22], fill=(0, 0, 0))
        ImageDraw.Draw(im).text((6, 5), text, fill=(255, 255, 255))
        return np.array(im)

    cells = [label(fit(prod), "product photo"), label(fit(ref), "mannequin reference"),
             label(fit(man_png), "mannequin output"), label(fit(chk), "transparent (checker)"),
             label(fit(light), "transparent on light"), label(fit(dark), "transparent on dark"),
             label(fit(on_man), f"overlay on reference ({ndiff}px differ)")]
    sheet = np.hstack(cells)
    Image.fromarray(sheet).save(out_dir / f"{name}_overlay_preview.png")

    # 200% zoom of the hardest edge: the strongest-gradient alpha boundary segment
    gx = cv2.Sobel(A.astype(np.float32), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(A.astype(np.float32), cv2.CV_32F, 0, 1)
    mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 25)
    y, x = np.unravel_index(np.argmax(mag), mag.shape)
    r = 90
    y0, x0 = int(np.clip(y - r, 0, H - 2 * r)), int(np.clip(x - r, 0, W - 2 * r))
    sl = (slice(y0, y0 + 2 * r), slice(x0, x0 + 2 * r))
    z = [cv2.resize(t[sl], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) for t in (light, dark, man_png)]
    Image.fromarray(np.hstack(z)).save(out_dir / f"{name}_edge_zoom_200.png")
