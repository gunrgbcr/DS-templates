"""Strong Tesseract on the hard shots of a Willow case: any decoder wrong, or our confidence below 5.5. The rest counts as right for it.
usage: willow_tesseract.py SRC_DIR CASE part parts seconds"""
import sys,time,json,glob,numpy as np,stim,tesseract_decoder.tesseract as T, tesseract_decoder.utils as U
s,c,k,K,lim=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5])
nd=json.load(open(c+'/meta.json'))['detectors'];nb=(nd+7)//8;D=np.memmap(c+'/dets.b8',np.uint8,'r').reshape(-1,nb);O=np.load(c+'/truth.npy');dem=stim.DetectorErrorModel.from_file(c+'/model.dem')
q=np.fromfile(c+'/ours.bin',np.uint8);w=(q!=O)|(np.fromfile(c+'/ours.bin.conf',np.float32)<5.5)
for g in glob.glob(s+'/decoding_results/*/obs_flips_predicted.b8'): w|=(np.fromfile(g,np.uint8)&1)!=O
i=np.random.default_rng(2).permutation(np.flatnonzero(w));tot=len(i);i=i[k::K]
d=T.TesseractConfig(dem=dem,det_beam=20,beam_climbing=True,no_revisit_dets=True,pqlimit=1000000,det_orders=U.build_det_orders(dem,21,method=U.DetOrder.DetIndex,seed=2384753)).compile_decoder();t=time.time();p=[]
for n,j in enumerate(i):
    p.append(int(d.decode(np.unpackbits(np.asarray(D[j]),bitorder='little')[:nd].astype(bool))[0]))
    if n%50==49 or n==len(i)-1: np.savez(c+f'/hard_{k}.npz',idx=i[:n+1],pred=np.array(p,np.uint8),total=tot)
    if time.time()-t>lim:break
print(c,k,len(p),'of',len(i),'total',tot,round((time.time()-t)/len(p),3))
