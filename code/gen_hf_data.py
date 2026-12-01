import numpy as np, time
import hf_model as hm
rng=np.random.default_rng(2026)
out={}
for name,n in [('train',800),('cal',300),('test',500)]:
    X=hm.sample_inputs(n,rng)
    t=time.time(); h,e,sr=hm.fields(X); print(name,time.time()-t)
    out[name+'_X']=X; out[name+'_h']=h; out[name+'_e']=e; out[name+'_sr']=sr
# single-query HF latency
lat=[]
for i in range(10):
    t=time.perf_counter(); hm.fields(out['test_X'][i:i+1]); lat.append(time.perf_counter()-t)
out['hf_lat']=np.array(lat); print('HF single latency',np.mean(lat),np.std(lat))
np.savez_compressed('data/hf_data.npz',**out)
