"""Score OURS.bin against the answers Google stored for the same shots. usage: willow_score.py SRC_DIR CASE OURS.bin"""
import sys,glob,numpy as np
from math import comb
s,c,f=sys.argv[1:4]; O=np.load(c+'/truth.npy'); q=np.fromfile(f,np.uint8); n=len(q); O=O[:n]; e=(q!=O); r=[f'{c} shots {n} ours {e.sum()}']
for g in sorted(glob.glob(s+'/decoding_results/*/obs_flips_predicted.b8')):
    p=(np.fromfile(g,np.uint8)[:n]&1)!=O; a,b=int((e&~p).sum()),int((~e&p).sum()); m=a+b; pv=min(1,2*sum(comb(m,k) for k in range(min(a,b)+1))/2**m) if m else 1
    r.append(f"  {g.split('/')[-2].replace('_decoder_with','').replace('_optimized_prior','').replace('_prior','')}: {p.sum()}  only ours/only theirs wrong {a}/{b} p={pv:.1g}")
print('\n'.join(r))
