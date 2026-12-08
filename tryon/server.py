"""Minimal upload UI: pick a mannequin, upload the front photo (+ optional details), get both PNGs."""
from __future__ import annotations
import tempfile
import uuid
from pathlib import Path
from flask import Flask, request, send_from_directory, render_template_string, abort
from .pipeline import run
from .errors import InputError
from .config import CATEGORIES

PAGE = """<!doctype html><meta charset=utf-8><title>Virtual try-on</title>
<style>body{font:15px system-ui;max-width:980px;margin:2rem auto;padding:0 1rem}
label{display:block;margin:.8rem 0 .2rem;font-weight:600}img{max-width:100%;background:
repeating-conic-gradient(#e8e8e8 0 25%,#fff 0 50%) 50%/16px 16px}
.err{background:#fde8e8;padding:.7rem;border-radius:6px}.rev{background:#fff4d6;padding:.7rem;border-radius:6px}
.ok{background:#e4f6e8;padding:.7rem;border-radius:6px}.row{display:flex;gap:1rem}.row>div{flex:1}</style>
<h1>Virtual try-on</h1>
<form method=post enctype=multipart/form-data>
<label>Mannequin<select name=mannequin>{% for m in mannequins %}<option>{{m}}</option>{% endfor %}</select></label>
<label>Garment type<select name=category><option value="">auto (from file name)</option>
{% for k,v in cats.items() %}<option value="{{k}}">{{k}} - {{v}}</option>{% endfor %}</select></label>
<label>Front photo (JPEG/PNG)<input type=file name=product required></label>
<label>Optional detail views<input type=file name=detail multiple></label>
<p><button>Generate</button></p></form>
{% if error %}<p class=err><b>Error:</b> {{error}}</p>{% endif %}
{% if rep %}<p class="{{'ok' if rep.status=='OK' else 'rev'}}"><b>{{rep.status}}</b>
{% for r in rep.review_reasons %}<br>- {{r}}{% endfor %}</p>
<div class=row><div><h3>Mannequin PNG</h3><img src="/files/{{job}}/{{rep.outputs.mannequin}}"></div>
<div><h3>Transparent PNG</h3><img src="/files/{{job}}/{{rep.outputs.transparent}}"></div></div>
<h3>Overlay preview</h3><img src="/files/{{job}}/{{prev}}">
<p><a href="/files/{{job}}/{{rep.outputs.mannequin}}" download>download mannequin</a> |
<a href="/files/{{job}}/{{rep.outputs.transparent}}" download>download transparent</a></p>{% endif %}"""


def serve(mannequin_dir="mannequins", port=5000):
    mdir = Path(mannequin_dir)
    work = Path(tempfile.mkdtemp(prefix="tryon_"))
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024

    @app.route("/", methods=["GET", "POST"])
    def index():
        names = sorted(p.name for p in mdir.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        ctx = dict(mannequins=names, cats={k: v["desc"] for k, v in CATEGORIES.items()},
                   error=None, rep=None, job=None, prev=None)
        if request.method == "POST":
            job = uuid.uuid4().hex[:10]
            d = work / job
            d.mkdir()
            try:
                f = request.files.get("product")
                if not f or not f.filename:
                    raise InputError("choose a product photo")
                prod = d / Path(f.filename).name
                f.save(prod)
                dets = []
                for i, df in enumerate(request.files.getlist("detail")):
                    if df and df.filename:
                        pth = d / f"detail{i}_{Path(df.filename).name}"
                        df.save(pth)
                        dets.append(pth)
                mname = request.form.get("mannequin")
                if mname not in names:
                    raise InputError("unknown mannequin")
                rep = run(prod, mdir / mname, d / "out", request.form.get("category") or None, None, dets)
                ctx.update(rep=_Obj(rep), job=job, prev=f"out/{prod.stem.lower()}_overlay_preview.png")
                ctx["rep"].outputs = _Obj({k: f"out/{v}" for k, v in rep["outputs"].items()})
            except InputError as e:
                ctx["error"] = str(e)
        return render_template_string(PAGE, **ctx)

    @app.route("/files/<job>/<path:fn>")
    def files(job, fn):
        d = work / Path(job).name
        if not d.is_dir():
            abort(404)
        return send_from_directory(d, fn)

    print(f"Open http://127.0.0.1:{port}")
    app.run(port=port)


class _Obj(dict):
    __getattr__ = dict.get
    def __setattr__(self, k, v):
        self[k] = v
