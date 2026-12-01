import numpy as np, pickle, json, twin_ops as T
from sklearn.metrics import roc_auc_score
L=T.load_line(); ro,P=pickle.load(open('data/ro_podgp200.pkl','rb'))
a=T.run_gate(L,ro,(P[0].copy(),P[1].copy()),dict(policy='voi',M=100,lam0=0.0,eta=0.0,c_hf=0.0,refresh=False))
e=np.where(a['esc'])[0]; e=e[e>=300]; dec=np.isin(a['dec'][e],['A','R'])
sig=np.max(a['sd_ro'][e]/np.array([0.006,0.0008,0.2]),1)
mu,sd=a['mu_ro'][e],a['sd_ro'][e]
from scipy.stats import norm
pc=np.prod([norm.cdf((mu[:,0]-T.SPEC_LO[0])/sd[:,0]),norm.cdf((mu[:,1]-T.SPEC_LO[1])/sd[:,1]),norm.cdf((T.SPEC_HI[2]-mu[:,2])/sd[:,2])],0)
out=dict(n=int(len(e)),decisive=float(dec.mean()),auc_voi=float(roc_auc_score(dec,a['score'][e])),auc_sigma=float(roc_auc_score(dec,sig)),auc_ambig=float(roc_auc_score(dec,np.minimum(pc,1-pc))))
print(out); json.dump(out,open('results/auc.json','w'))
