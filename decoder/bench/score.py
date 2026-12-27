"""Score decoders on the same shots. usage: score.py CASE OURS.bin
Tesseract = its own answer on the shots in ref_*.npz (the ambiguous ones), and the correlated answer on the easy rest.
The Tesseract comparison covers only the first n shots, the range tess_ref.py was run on."""
import sys, json, glob, pathlib, math, numpy as np
c = pathlib.Path(sys.argv[1]); O = np.fromfile(c / "obs.b8", np.uint8) & 1; n = len(O)
us = np.fromfile(sys.argv[2], np.uint8)[:n]; co = np.load(c / "pred_corr.npy")[:n]; r = dict(case=c.name, shots=n, ours=int((us != O).sum()), corr=int((co != O).sum()))
def pair(a, b):
    x, y = int(((a != O) & (b == O)).sum()), int(((a == O) & (b != O)).sum()); m = x + y
    p = min(1.0, 2 * sum(math.comb(m, k) for k in range(min(x, y) + 1)) / 2 ** m) if m else 1.0
    return dict(only_ours_wrong=x, only_other_wrong=y, p=round(p, 5))
r["vs_corr"] = pair(us, co)
f = sorted(glob.glob(str(c / "ref_*.npz")))
if f:
    t = co.copy(); k = tot = 0; m = min(int(np.load(g)["n"]) if "n" in np.load(g) else n for g in f)
    for g in f:
        z = np.load(g); t[z["idx"]] = z["pred"]; k += len(z["idx"]); tot += int(z["total"])
    us, t, O = us[:m], t[:m], O[:m]
    r.update(tesseract_range=m, ours_there=int((us != O).sum()), tesseract=int((t != O).sum()), ref_done=f"{k}/{tot}", vs_tesseract=pair(us, t))
print(json.dumps(r))
