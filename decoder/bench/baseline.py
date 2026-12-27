"""Run an existing decoder on a case. usage: baseline.py CASE plain|corr|tesseract [max_shots]
Writes CASE/pred_NAME.npy and prints failures and time on one core."""
import sys, json, time, pathlib, numpy as np, stim
case, name = pathlib.Path(sys.argv[1]), sys.argv[2]
m = json.load(open(case / "meta.json")); n = min(m["shots"], int(sys.argv[3]) if len(sys.argv) > 3 else m["shots"])
nb = (m["detectors"] + 7) // 8
D = np.fromfile(case / "dets.b8", np.uint8, count=n * nb).reshape(n, nb); O = np.fromfile(case / "obs.b8", np.uint8, count=n) & 1
dem = stim.DetectorErrorModel.from_file(str(case / "model.dem"))
if name in ("plain", "corr"):
    import pymatching
    k = dict(enable_correlations=True) if name == "corr" else {}
    M = pymatching.Matching.from_detector_error_model(dem, **k)
    M.decode_batch(D[:2000], bit_packed_shots=True, **k)
    t = time.perf_counter(); P = M.decode_batch(D, bit_packed_shots=True, bit_packed_predictions=True, **k)[:, 0] & 1; t = time.perf_counter() - t
else:
    import tesseract_decoder.tesseract as T
    dec = T.TesseractConfig(dem=dem, det_beam=5).compile_decoder()
    X = np.unpackbits(D, axis=1, bitorder="little")[:, :m["detectors"]].astype(bool)
    t = time.perf_counter(); P = np.array([dec.decode(x)[0] for x in X], np.uint8); t = time.perf_counter() - t
np.save(case / f"pred_{name}.npy", P)
print(json.dumps(dict(case=case.name, decoder=name, shots=n, failures=int((P != O).sum()), us_per_shot=round(t / n * 1e6, 3), us_per_round=round(t / n / m["rounds"] * 1e6, 3))))
