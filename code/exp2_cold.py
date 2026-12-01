import numpy as np, pickle, sys, collections, json
from multiprocessing import Pool
sys.path.insert(0,'/home/claude/code')
import twin_ops as T
L=T.load_line()
def one(a):
    n,ntr,c=a; RO,P=pickle.load(open("data/ro_podgp%d.pkl"%ntr,"rb"))
    O=T.run_gate(L,RO,(P[0].copy(),P[1].copy()),c); m=O["metrics"]
    return n,ntr,c.get('seed'),round(m['cost'],4),m['FA'],m['FR'],round(m['hold'],2),round(m['esc'],2),round(m['dec_yield'],1),round(m['miscov'],2)
jobs=[]
for s in (11, 12, 13):
    for ntr in (40,):
        jobs+=[("RO-only",ntr,dict(policy="ro_only",refresh=True,refresh_audit=True,seed=s)),
               ("VoI+",ntr,dict(policy="voi",budget=0.05,refresh=True,refresh_audit=True,seed=s,shadow=True,risk_voi=True)),
               ("VoI",ntr,dict(policy="voi",budget=0.05,refresh=True,refresh_audit=True,seed=s))]
with Pool(2) as p: R=p.map(one,jobs)
for r in R: print(*r, flush=True)
json.dump(R,open('results/exp2_cold_raw.json','w'))
