"""Turn one Willow recording (Zenodo 13273331, a folder like d7_at_q6_7/X/r10) into a case the decoder reads.
The true answers go to truth.npy; obs.b8, which the program can see, is all zeros. usage: willow_case.py SRC_DIR CASE rl_optimized|si1000"""
import sys,json,shutil,pathlib,numpy as np,stim
s,o,pr=pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]),sys.argv[3]; o.mkdir(parents=True,exist_ok=True); m=json.load(open(s/'metadata.json')); n=m['shots']
dem=stim.DetectorErrorModel.from_file(str(s/f'decoding_results/correlated_matching_decoder_with_{pr}_prior/error_model.dem')).flattened(); dem.to_file(str(o/'model.dem')); nd=dem.num_detectors
shutil.copy(s/'detection_events.b8',o/'dets.b8'); assert (o/'dets.b8').stat().st_size==n*((nd+7)//8); np.zeros(n,np.uint8).tofile(o/'obs.b8'); np.save(o/'truth.npy',np.fromfile(s/'obs_flips_actual.b8',np.uint8)&1)
json.dump(dict(shots=n,detectors=nd,rounds=m['rounds'],distance=m['distance']),open(o/'meta.json','w'))
D=np.unpackbits(np.fromfile(o/'dets.b8',np.uint8).reshape(n,-1),axis=1,bitorder='little')[:,:nd]; print(nd,'detectors, share lit',round(D.mean(),4),'mean lit per shot',round(D.sum()/n,1), 'errors',dem.num_errors)
