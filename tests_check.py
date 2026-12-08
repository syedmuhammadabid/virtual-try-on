"""Invariant checks on generated outputs: python tests_check.py examples/*/ """
import sys, glob
import numpy as np
from PIL import Image
ref = Image.open("mannequins/men_mannequin.png")
ok = True
for d in sys.argv[1:]:
    for t in glob.glob(f"{d}/*_transparent.png"):
        m = t.replace("_transparent", "_mannequin")
        T, M = np.array(Image.open(t)), np.array(Image.open(m))
        assert Image.open(t).size == ref.size == Image.open(m).size, "size mismatch"
        assert Image.open(t).mode == "RGBA" and T[..., 3].min() == 0, "no real transparency"
        op = T[..., 3] == 255
        same = (T[..., :3][op] == M[op]).all()
        print(f"{t}: size ok, opaque px {op.sum()}, identical to mannequin PNG: {same}")
        ok &= bool(same)
sys.exit(0 if ok else 1)
