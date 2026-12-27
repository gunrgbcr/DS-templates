"""Tesseract reference on the ambiguous shots, plus a random sample of the rest to check nothing is missed there.
usage: tess_ref.py CASE max_shots fraction extra part parts -> CASE/ref_PART.npz (idx, pred, kind)"""
import sys, json, time, pathlib, numpy as np, stim, tesseract_decoder.tesseract as T
case, n, frac, extra, part, parts = pathlib.Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
nd = json.load(open(case / "meta.json"))["detectors"]; nb = (nd + 7) // 8
D = np.fromfile(case / "dets.b8", np.uint8, count=n * nb).reshape(n, nb); O = np.fromfile(case / "obs.b8", np.uint8, count=n) & 1
g = np.load(case / "gap.npy")[:n]; pl = np.load(case / "pred_plain.npy")[:n]; co = np.load(case / "pred_corr.npy")[:n]
amb = np.zeros(n, bool); amb[np.argsort(g, kind="stable")[:int(frac * n)]] = 1; amb |= (pl != co) | (co != O)
rest = np.random.default_rng(5).permutation(np.flatnonzero(~amb))[:extra]
idx = np.concatenate([np.flatnonzero(amb), rest]); kind = np.r_[np.zeros(amb.sum(), np.uint8), np.ones(len(rest), np.uint8)]
order = np.random.default_rng(6).permutation(len(idx)); idx, kind = idx[order][part::parts], kind[order][part::parts]
dec = T.TesseractConfig(dem=stim.DetectorErrorModel.from_file(str(case / "model.dem")), det_beam=5, no_revisit_dets=True).compile_decoder()
pred = np.zeros(len(idx), np.uint8); t0 = time.time()
for i in range(0, len(idx), 100):
    j = idx[i:i + 100]; pred[i:i + 100] = np.asarray(dec.decode_batch(np.unpackbits(D[j], axis=1, bitorder="little")[:, :nd].astype(bool)))[:, 0]
    np.savez(case / f"ref_{part}.npz", idx=idx[:i + 100], pred=pred[:i + 100], kind=kind[:i + 100], total=len(idx), n=n, sec=time.time() - t0)
print("done", case.name, part, len(idx), time.time() - t0)
