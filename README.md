# Virtual try-on image automation (free, CPU-only)

Turns a flat-lay apparel photo into **(1)** the garment worn on a supplied mannequin and
**(2)** the same rendered garment on a true alpha canvas, pixel-aligned and at the
mannequin reference's native size (1122 x 1402 for the supplied reference).

No GPU, no paid API, no model download, no network access: classical segmentation +
landmark-driven warping. **Cost per garment: $0. Typical time: about 3 s on one CPU core.**

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy, scipy, opencv-headless, Pillow (+Flask for the UI)
```
No environment variables are needed.

## Use
```bash
# one garment (category is inferred from the folder/file name, or pass --category)
python -m tryon run --product samples/products/01_men_polo/midnight_pique.png \
                    --mannequin mannequins/men_mannequin.png --out out/ --name midnight_pique
# optional detail views:   --detail path/to/detail1.jpg --detail path/to/detail2.jpg

# everything in a folder tree
python -m tryon batch --products samples/products --mannequin mannequins/men_mannequin.png --out out_all/

# simple upload UI (choose mannequin, upload photos, see both PNGs + overlay) at http://127.0.0.1:5000
python -m tryon serve --mannequins mannequins/

# verify the pixel-match guarantee on any outputs
python tests_check.py examples/*/
```
Categories: `top_short`, `top_long`, `bottom_long`, `bottom_short` (`top_hooded` is experimental).
Outputs per garment: `<name>_mannequin.png`, `<name>_transparent.png`, `<name>_report.json`,
`<name>_overlay_preview.png` (product | reference | output | checker | light | dark | overlay),
`<name>_edge_zoom_200.png` (hardest edge at 200% on light / dark / mannequin).

Bad inputs return a one-line message and exit code 2 (wrong type, corrupt/truncated file,
too small/large, no garment found, unsupported accessory, unknown category).

## How it works
1. **Segmentation** (`segment.py`). Backdrop colour is read from the photo border. Soft contact
   shadows keep the backdrop's hue and only lose lightness, so "neutral chroma and still fairly
   light" is classed as backdrop; GrabCut then refines the edge. Real openings (sleeve/torso gap,
   leg gap) are kept, pin-holes from light trims are filled, a grey-fringe filter removes backdrop
   shading on coloured garments, and edge colours are **decontaminated** (replaced by the nearest
   fully opaque interior colour) so no backdrop halo can survive.
2. **Fit** (`fit.py`, `landmarks.py`, `warp.py`, `mannequin.py`).
   * Coarse placement of the garment bbox into the category's target box (bottoms: separate
     waist-to-crotch and crotch-to-hem scales so the leg split lands on the mannequin's).
   * The *same* landmark detector runs on the garment outline and on the mannequin's target
     silhouette (collar, armpits, shoulders, cuffs, hem, crotch, mid-leg), then a thin-plate-spline
     warp moves the garment's landmarks onto the mannequin's. Smooth by construction, so it cannot tear.
   * Long sleeves hang at a different angle in a flat-lay than on the mannequin's arms, so they
     are rotated about the armpit onto the arm axis and blended into the torso warp (two-bone skinning).
   * Pixels are only moved, never repainted: colour, texture, seams, zips, trims and logos are the
     product's own pixels (RGB and alpha are resampled separately).
3. **Compositing** (`pipeline.py`). Integer alpha blend: where alpha = 255 the output pixel *is*
   the garment pixel, so the two PNGs match pixel for pixel. The reference ships wearing a neutral
   grey base tee and shorts; the base layer of the same kind the garment replaces is repainted
   wherever the garment leaves it uncovered, so no mannequin residue shows. The other base layer
   stays (a top shows over the reference's grey shorts and vice versa).
4. **Quality gate** (`qc.py`). Every run writes `report.json` and a status `OK` / `REVIEW`:
   canvas size equals reference; opaque pixels identical in both PNGs; transparent PNG laid on
   the mannequin output (differs only on the 1 px anti-aliased edge, by design) and laid on the
   original reference (differs only in repainted pixels); backdrop-colour bleed on edge pixels;
   uncovered/repainted base-layer area; garment fragmentation; warp magnitude; sleeve landmarks
   found; source resolution; garment size within the photo; backdrop colour. Any failure lists
   the reason under `review_reasons` so a human reviews instead of silently shipping.

## Written explanation (assessment item 3)
* **Fit:** landmark-matched TPS + sleeve skinning, measured against the mannequin's own silhouette.
  Shoulder seams, collars, cuffs and waistbands are anchored explicitly.
* **Fidelity:** no generative step, so nothing is invented or lost; closures (zip, buttons) are
  the product's own pixels. Trade-off: no synthesized fabric folds / shading from the body.
* **Alpha:** shadow-aware segmentation, gap-preserving hole logic, decontaminated colours, sliver
  removal. **Alignment:** transparent PNG is derived from the same arrays as the mannequin PNG,
  never rendered separately.
* **Difficult case:** the half-zip's sleeves hang angled away from the body in the flat-lay.
  Plain stretching tore the sleeves; the first TPS made bell sleeves and duplicated cuff pixels
  beside the hem. Fixed with armpit-pivot sleeve rotation, a narrow torso/sleeve blend band, and
  suppressing torso-map samples that land on sleeve pixels. Hoodies are not solved (hood overlaps
  the head, no sleeve gap to detect) and are always flagged `REVIEW`.
* **Models / services:** none (OpenCV GrabCut + SciPy thin-plate splines). Free, offline.
* **Time / cost:** about 3 s per garment on 1 CPU core, $0 per garment.

## Limits (honest list)
* Front flat-lay on a plain light backdrop only. Detail views are accepted and validated but not
  used for rendering in this version (reported as such).
* Tops, trousers/pants/joggers and shorts. Hoodies experimental; belts, socks, caps, beanies not supported.
* Tuned to the supplied mannequin pose (A-pose, front). Another reference needs its category
  targets in `tryon/config.py` re-measured (they scale with image size, not with pose).
* Fabric drape is the flat-lay's; shorts with dark hem trim keep that trim, which reads as a thin
  dark edge on the mannequin.

## Layout
`tryon/` code, `mannequins/` selectable references, `samples/` the supplied product photos,
`examples/` short-sleeve top, zippered midlayer, shorts and trousers (inputs, both PNGs, overlay
preview, report) plus `gallery_all_garments.png`, `tests_check.py` pixel-match check.

## Walkthrough script (for the recording)
1. `python -m tryon serve`, pick the mannequin, upload a product photo, Generate.
2. Open both PNGs; open the transparent PNG over the mannequin PNG in any editor at the same
   coordinates (no resize/move) and toggle it.
3. Zoom 200% into `*_edge_zoom_200.png` (sleeve/torso gap) on light and dark backdrops.
4. Show `report.json` and run `python tests_check.py examples/*/`.
