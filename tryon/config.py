"""Per-category fitting targets, expressed in the mannequin reference's pixel space.

Coordinates are for the supplied men's mannequin (1122 x 1402). They are normalised by
the reference size at load time, so a mannequin rendered at a different resolution but
with the same pose/proportions works unchanged (see `scale_targets`).
"""
REF_SIZE = (1122, 1402)  # (w, h) the numbers below were measured on

# kind: top | bottom.  box = (x0, y0, x1, y1) the garment's tight bounding box lands in.
# For bottoms, `legs` gives the hem x-ranges of each leg and `crotch_y` where the legs split.
CATEGORIES = {
    "top_short": dict(kind="top", box=(349, 196, 765, 652), underarm_y=402,
                      desc="short-sleeve top (polo, tee)"),
    "top_long": dict(kind="top", box=(296, 196, 816, 664), underarm_y=402,
                     desc="long-sleeve top / half-zip midlayer"),
    "top_hooded": dict(kind="top", box=(296, 170, 816, 664), underarm_y=402, review=True,
                       desc="hoodie (hood overlaps the mannequin head: always flagged)"),
    "bottom_long": dict(kind="bottom", waist=(433, 683, 628), crotch_y=745,
                        hem=(428, 503, 612, 686, 1232),
                        desc="long trousers / pants / joggers"),
    "bottom_short": dict(kind="bottom", waist=(433, 683, 628), crotch_y=745,
                         hem=(424, 541, 574, 692, 846),
                         desc="shorts"),
}

# Folder / file-name keywords -> category (used when --category is not given)
KEYWORDS = [
    ("hoodie", "top_hooded"), ("half_zip", "top_long"), ("midlayer", "top_long"),
    ("fleece", "top_long"), ("sweater", "top_long"), ("polo", "top_short"),
    ("tee", "top_short"), ("t_shirt", "top_short"), ("shorts", "bottom_short"),
    ("jogger", "bottom_long"), ("trouser", "bottom_long"), ("pants", "bottom_long"),
    ("chino", "bottom_long"),
]
