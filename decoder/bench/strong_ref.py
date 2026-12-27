"""Tesseract at a strong setting (beam 20 with climbing, 21 detector orders) on a fair subset of a case.
Runs (a) every shot that any fast decoder, light Tesseract or OURS got wrong, and (b) a random sample of the other ambiguous shots,
so its total can be estimated as failures(a) + failures(b) * size/sampled.
With CONF=x in the environment, every shot on which OURS was less confident than x joins (a), which leaves far less to estimate.
usage: strong_ref.py CASE OURS.bin fraction sample part parts seconds -> CASE/strong_PART.npz"""
import os, sys, json, time, glob, pathlib, numpy as np, stim, tesseract_decoder.tesseract as T, tesseract_decoder.utils as U
c, ours, frac, sample, part, parts, lim = pathlib.Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
nd = json.load(open(c / "meta.json"))["detectors"]; nb = (nd + 7) // 8; O = np.fromfile(c / "obs.b8", np.uint8) & 1; n = len(O)
D = np.memmap(c / "dets.b8", np.uint8, "r").reshape(-1, nb); wrong = np.fromfile(ours, np.uint8)[:n] != O
co, pl = np.load(c / "pred_corr.npy"), np.load(c / "pred_plain.npy"); wrong |= (co != O) | (pl != O)
for g in glob.glob(str(c / "ref_*.npz")): z = np.load(g); wrong[z["idx"]] |= z["pred"] != O[z["idx"]]
if os.environ.get("CONF"): wrong |= np.fromfile(ours + ".conf", np.float32)[:n] < float(os.environ["CONF"])
amb = np.zeros(n, bool); amb[np.argsort(np.load(c / "gap.npy"), kind="stable")[:int(frac * n)]] = 1; amb |= pl != co
b = np.flatnonzero(amb & ~wrong); rng = np.random.default_rng(11); pr = rng.random(n); sb = b[np.argsort(pr[b])[:sample]]; a = np.flatnonzero(wrong)
idx = np.r_[a, sb]; kind = np.r_[np.zeros(len(a), np.uint8), np.ones(len(sb), np.uint8)]; o = rng.permutation(len(idx)); idx, kind = idx[o][part::parts], kind[o][part::parts]
dem = stim.DetectorErrorModel.from_file(str(c / "model.dem"))
dec = T.TesseractConfig(dem=dem, det_beam=20, beam_climbing=True, no_revisit_dets=True, pqlimit=1000000, det_orders=U.build_det_orders(dem, 21, method=U.DetOrder.DetIndex, seed=2384753)).compile_decoder()
p = []; t = time.time(); old = {}  # answers from earlier runs (strong_*.npz moved to cache_*.npz) are reused
for f in glob.glob(str(c / "cache_*.npz")): z = np.load(f); old.update(zip(z["idx"].tolist(), z["pred"].tolist()))
for i, j in enumerate(idx.tolist()):
    p.append(old[j]) if j in old else p.append(int(dec.decode(np.unpackbits(np.asarray(D[j]), bitorder="little")[:nd].astype(bool))[0]))
    if i % 20 == 19 or i == len(idx) - 1 or time.time() - t > lim:
        np.savez(c / f"strong_{part}.npz", idx=idx[:i + 1], pred=np.array(p, np.uint8), kind=kind[:i + 1], total=len(idx), size_a=len(a), size_b=len(b), sample_b=len(sb))
        if time.time() - t > lim: break
print(c.name, part, len(p), "of", len(idx), "a", len(a), "b", len(b), round((time.time() - t) / len(p), 3), "s each")
