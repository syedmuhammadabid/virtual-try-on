from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
from .errors import InputError

ALLOWED = {".png", ".jpg", ".jpeg"}
MAX_SIDE = 6000
MIN_SIDE = 200


def load_rgb(path, what="image") -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise InputError(f"{what}: file not found: {p}")
    if p.suffix.lower() not in ALLOWED:
        raise InputError(f"{what}: unsupported file type '{p.suffix or '(none)'}' for {p.name}. "
                         "Use JPEG or PNG.")
    try:
        with Image.open(p) as im:
            im.load()
            if im.format not in ("PNG", "JPEG"):
                raise InputError(f"{what}: {p.name} is really a {im.format} file; use JPEG or PNG.")
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im)
            rgb = np.array(im.convert("RGB"))
    except InputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise InputError(f"{what}: could not read {p.name} ({e.__class__.__name__}: {e}). "
                         "The file may be corrupt or truncated.") from None
    h, w = rgb.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise InputError(f"{what}: {p.name} is only {w}x{h}px; need at least {MIN_SIDE}px per side.")
    if max(h, w) > MAX_SIDE:
        raise InputError(f"{what}: {p.name} is {w}x{h}px; maximum is {MAX_SIDE}px per side.")
    return rgb


def save_png(arr: np.ndarray, path):
    Image.fromarray(arr).save(path, format="PNG", optimize=False)
