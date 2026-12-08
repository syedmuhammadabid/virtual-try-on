from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from .errors import InputError
from .config import CATEGORIES


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tryon", description="Garment photo -> mannequin PNG + transparent PNG")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process one garment")
    r.add_argument("--product", required=True, help="primary front-view photo (JPEG/PNG)")
    r.add_argument("--detail", action="append", default=[], help="optional detail view (repeatable)")
    r.add_argument("--mannequin", required=True, help="mannequin reference PNG/JPEG")
    r.add_argument("--category", choices=list(CATEGORIES), help="garment type (inferred from folder/file name if omitted)")
    r.add_argument("--name", help="output base name, e.g. midnight_pique")
    r.add_argument("--out", default="out", help="output directory")
    b = sub.add_parser("batch", help="process every product under a folder tree")
    b.add_argument("--products", required=True, help="folder with category sub-folders, e.g. samples/products")
    b.add_argument("--mannequin", required=True)
    b.add_argument("--out", default="out")
    s = sub.add_parser("serve", help="simple upload UI (Flask)")
    s.add_argument("--mannequins", default="mannequins", help="folder of selectable mannequin references")
    s.add_argument("--port", type=int, default=5000)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "run":
            from .pipeline import run
            rep = run(a.product, a.mannequin, a.out, a.category, a.name, a.detail)
            print(json.dumps({k: rep[k] for k in ("status", "review_reasons", "outputs")}, indent=2))
        elif a.cmd == "batch":
            from .pipeline import run, slugify
            rows = []
            for p in sorted(Path(a.products).glob("*/*")):
                if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                    continue
                try:
                    folder = slugify(p.parent.name)
                    rep = run(p, a.mannequin, Path(a.out) / folder, None, f"{folder}-{p.stem}")
                    rows.append((p.name, rep["category"], rep["status"], "; ".join(rep["review_reasons"])))
                except InputError as e:
                    rows.append((p.name, "-", "SKIPPED", str(e)))
            for row in rows:
                print(" | ".join(row))
        else:
            from .server import serve
            serve(a.mannequins, a.port)
    except InputError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
