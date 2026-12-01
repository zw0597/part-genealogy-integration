import numpy as np, pickle, json, twin_ops as T, tracing as TR, hf_model as hm
L=T.load_line(); ro,P=pickle.load(open('data/ro_podgp200.pkl','rb'))
ents=TR.entity_table(L); key={(e[0],e[1]):j for j,e in enumerate(ents)}
rng=np.random.default_rng(77)
Y,(ft,fid),on=TR.inject(L,'lub',rng,L['plant_fields'])
Lf=dict(L); Lf['Yplant']=Y
fz=max(300,int(1000*np.floor((on-100)/1000)))
O=T.run_gate(Lf,None,(P[0].copy(),P[1].copy()),dict(policy='ro_only',refresh=False,freeze_at=fz))
meas=O['meas'].copy(); meas[:300]=False
Rf=np.nan_to_num(O['rf']); m1=meas.copy(); m1[:fz]=False; m1[on:]=False
if m1.sum()<30: m1=meas.copy(); m1[:fz]=False; m1[fz+400:]=False
R=(Rf-Rf[m1].mean(0))/Rf[m1].std(0); post=np.arange(len(Y))>=fz
ref=np.arange(300,min(on,2300)); ref=ref[O['meas'][ref]]
Z=(Y-Y[ref].mean(0))/Y[ref].std(0); refm=meas.copy(); refm[on:]=False
vsZ=TR.heterogeneity(ents,Z,refm)
te=key[(ft,fid)]; H=list(range(25,1201,25)); tr=[]; raw=[]
for h in H:
    a=meas.copy(); a[on+h:]=False
    s=TR.score_bf(ents,R,a&post); p=np.exp(s-s.max()); p/=p.sum(); tr.append(p)
    s=TR.score_bf(ents,Z,a,vs=vsZ); p=np.exp(s-s.max()); p/=p.sum(); raw.append(p[te])
tr=np.array(tr); top=np.argsort(-tr.max(0))[:5]
ex=dict(h=H,post={"%s-%d"%(ents[j][0],ents[j][1]):tr[:,j].tolist() for j in top},true="%s-%d"%(ft,fid),onset=int(on),raw_true=raw)
E=json.load(open('results/exp5_tracing.json')); E['example']=ex; json.dump(E,open('results/exp5_tracing.json','w'),indent=1)
print(ex['true'], list(ex['post'].keys()), [round(x,2) for x in tr[::8,te]])
