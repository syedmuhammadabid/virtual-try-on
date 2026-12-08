from __future__ import annotations
import json
import re
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi

from .config import CATEGORIES, KEYWORDS
from .errors import InputError
from .io import load_rgb, save_png
from . import mannequin as mq
from .segment import segment_garment, decontaminate
from .fit import fit_garment
from . import qc


def infer_category(path: Path, explicit: str | None) -> str:
    if explicit:
        if explicit not in CATEGORIES:
            raise InputError(f"unknown category '{explicit}'. Choose one of: {', '.join(CATEGORIES)}")
        return explicit
    hay = "/".join([path.parent.name, path.stem]).lower()
    for kw in ("belt", "sock", "cap", "beanie", "hat", "shoe"):
        if kw in hay and not explicit:
            raise InputError(f"'{kw}' accessories are not supported in this version "
                             "(tops, trousers/pants and shorts are).")
    for kw, cat in KEYWORDS:
        if kw in hay:
            return cat
    raise InputError("could not infer the garment category from the file/folder name; "
                     f"pass --category ({', '.join(CATEGORIES)})")


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def clean_alpha(alpha: np.ndarray) -> np.ndarray:
    """Drop thin warp slivers / stray specks but keep the soft anti-aliased edge."""
    hard = alpha > 0.5
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kept = cv2.morphologyEx(hard.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    lbl, n = ndi.label(kept)
    if n > 1:
        sizes = ndi.sum(kept, lbl, range(1, n + 1))
        kept = np.isin(lbl, [i + 1 for i, s in enumerate(sizes) if s >= 0.02 * sizes.max()])
    near = ndi.binary_dilation(kept, iterations=2)
    return np.where(near, alpha, 0.0).astype(np.float32)


def composite_u8(g: np.ndarray, a: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Integer alpha blend: A=255 -> exactly the garment pixel, A=0 -> exactly the base pixel."""
    A = a.astype(np.uint16)[..., None]
    return ((g.astype(np.uint16) * A + base.astype(np.uint16) * (255 - A) + 127) // 255).astype(np.uint8)


def run(product, mannequin_path, out_dir, category=None, name=None, details=(), keep_debug=True):
    product, mannequin_path, out_dir = Path(product), Path(mannequin_path), Path(out_dir)
    prod = load_rgb(product, "product photo")
    ref = load_rgb(mannequin_path, "mannequin reference")
    cat = infer_category(product, category)
    cfg = CATEGORIES[cat]
    det = [(Path(d).name, load_rgb(d, "detail view").shape[:2]) for d in details]
    out_dir.mkdir(parents=True, exist_ok=True)
    name = slugify(name) if name else slugify(product.stem)

    m = mq.analyse(ref)
    alpha, seg_info = segment_garment(prod)
    if "error" in seg_info or alpha.sum() < 1000:
        raise InputError("could not find a garment against the backdrop. Use a front view on a "
                         "plain, evenly lit background.")
    rgb = decontaminate(prod, alpha)
    g_rgb, g_a, tgt, fit_info = fit_garment(rgb, alpha, m, cfg)
    g_a = clean_alpha(g_a)

    A = np.clip(np.round(g_a * 255), 0, 255).astype(np.uint8)
    G = np.clip(np.round(g_rgb), 0, 255).astype(np.uint8)
    G[A == 0] = 0

    # Neutral base layer of the SAME kind the garment replaces; wherever the garment leaves it
    # uncovered it is repainted from the surrounding mannequin so no residue is left.
    base_layer = m.tee if cfg["kind"] == "top" else m.shorts
    resid = ndi.binary_dilation(base_layer, iterations=1) & (A < 250)
    base = m.rgb.copy()
    if resid.any():
        bgr = cv2.cvtColor(m.rgb, cv2.COLOR_RGB2BGR)
        bgr = cv2.inpaint(bgr, resid.astype(np.uint8) * 255, 4, cv2.INPAINT_TELEA)
        base = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mannequin_png = composite_u8(G, A, base)
    transparent = np.dstack([G, A])

    f_man = out_dir / f"{name}_mannequin.png"
    f_tr = out_dir / f"{name}_transparent.png"
    save_png(mannequin_png, f_man)
    from PIL import Image
    Image.fromarray(transparent, "RGBA").save(f_tr)

    report = qc.evaluate(prod, ref, m, cfg, cat, seg_info, fit_info, A, G, base, mannequin_png,
                         resid, product, det)
    report.update({"product": str(product), "mannequin": str(mannequin_path), "category": cat,
                   "outputs": {"mannequin": f_man.name, "transparent": f_tr.name}})
    qc.write_previews(out_dir, name, prod, ref, base, A, G, mannequin_png)
    (out_dir / f"{name}_report.json").write_text(json.dumps(report, indent=2))
    return report
