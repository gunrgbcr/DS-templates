"""Confidence of plain matching per shot: weight difference between the best answers with and without a logical flip.
usage: gap.py CASE [max_shots] -> CASE/gap.npy (small = ambiguous). Used only to pick shots for the slow reference."""
import sys, json, pathlib, numpy as np, stim, pymatching
case = pathlib.Path(sys.argv[1]); m = json.load(open(case / "meta.json")); nd = m["detectors"]
n = min(m["shots"], int(sys.argv[2]) if len(sys.argv) > 2 else m["shots"]); nb = (nd + 7) // 8
D = np.fromfile(case / "dets.b8", np.uint8, count=n * nb).reshape(n, nb)
out = stim.DetectorErrorModel()
for e in stim.DetectorErrorModel.from_file(str(case / "model.dem")):
    if e.type != "error": continue
    t = []
    for part in e.target_groups():
        if t: t.append(stim.target_separator())
        t += [stim.target_relative_detector_id(nd) if x.is_logical_observable_id() else x for x in part]
    out.append("error", e.args_copy(), t)
M = pymatching.Matching.from_detector_error_model(out)
W = []
for bit in (0, 1):
    X = np.zeros((n, (nd + 1 + 7) // 8), np.uint8); X[:, :nb] = D; X[:, nd // 8] |= bit << (nd % 8)
    W.append(M.decode_batch(X, bit_packed_shots=True, return_weights=True)[1])
np.save(case / "gap.npy", np.abs(W[0] - W[1]).astype(np.float32)); print(case.name, n, "done")
