"""Make one test case: circuit, flattened error model and shots.
usage: gen.py OUTDIR d p shots seed   ->  OUTDIR/{model.dem,dets.b8,obs.b8,meta.json}
dets.b8 / obs.b8 are stim's b8 format: each shot is ceil(bits/8) bytes, bit k of byte k//8, little-endian."""
import sys, json, pathlib, stim
out, d, p, shots, seed = pathlib.Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=d, after_clifford_depolarization=p,
    before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)
dem = c.detector_error_model(decompose_errors=True).flattened()
(out / "model.dem").write_text(str(dem))
c.compile_detector_sampler(seed=seed).sample_write(shots, filepath=str(out / "dets.b8"), format="b8",
    obs_out_filepath=str(out / "obs.b8"), obs_out_format="b8")
json.dump(dict(d=d, rounds=d, p=p, shots=shots, seed=seed, detectors=dem.num_detectors, errors=dem.num_errors), open(out / "meta.json", "w"))
print(json.load(open(out / "meta.json")))
