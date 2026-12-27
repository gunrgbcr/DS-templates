"""Estimate strong Tesseract's total failures on a case and compare with OURS. usage: strong_score.py CASE OURS.bin
Failures on the 'someone was wrong' shots are counted; on the other ambiguous shots they are scaled up from a random sample.
The easy rest (nobody wrong, large gap) is taken as right for both."""
import sys, glob, json, pathlib, numpy as np
c = pathlib.Path(sys.argv[1]); O = np.fromfile(c / "obs.b8", np.uint8) & 1; us = np.fromfile(sys.argv[2], np.uint8)[:len(O)]
Z = [np.load(f) for f in sorted(glob.glob(str(c / "strong_*.npz")))]; i, p, k = (np.concatenate([z[q] for z in Z]) for q in ("idx", "pred", "kind"))
A, B = int(Z[0]["size_a"]), int(Z[0]["size_b"]); w = p != O[i]; a, b = k == 0, k == 1; sa, sb = A / a.sum(), B / b.sum()
x = w[a].astype(float) - (us[i] != O[i])[a]            # per-shot difference, Tesseract minus ours
fa, fb = w[a].sum() * sa, w[b].sum() * sb
diff = x.sum() * sa + fb
rng = np.random.default_rng(1); bs = [x[rng.integers(0, len(x), len(x))].sum() * sa + rng.poisson(w[b].sum()) * sb for _ in range(4000)]
print(json.dumps(dict(case=c.name, ours=int((us != O).sum()), strong_tesseract=round(fa + fb, 1), counted=int(w[a].sum()), in_random_sample=f"{int(w[b].sum())} of {int(b.sum())} (stands for {B})",
    covered=f"{int(a.sum())}/{A}", tess_minus_ours=round(diff, 1), ci95=[round(float(q), 1) for q in np.percentile(bs, [2.5, 97.5])],
    only_tess_wrong=int(((x == 1)).sum()), only_ours_wrong=int((x == -1).sum()))))
