import h5py,glob,numpy as np,sys,os
os.chdir(sys.argv[1])
fs=sorted(glob.glob('[0-9]*.h5'))
P=[];Q=[];TH=[];SB=[];IDX=[]
keys=['geometry','blankholder_force','sheet_metal_thickness','friction_coefficient','bottom_radius','curvature_radius','wall_angle']
for fn in fs:
    f=h5py.File(fn,'r');a=f.attrs
    P.append([1.0 if a['geometry']=='convex' else 0.0]+[float(a[k]) for k in keys[1:]]);IDX.append(int(a['index']))
    b=f['OP10/blank'];th=b['element_shell_thickness'][-1];t0=float(a['sheet_metal_thickness'])
    ep=b['element_shell_effective_plastic_strain'][-1].max()
    X=b['node_coordinates'][:];D=b["node_displacement"][-1]-b["node_coordinates"][:]
    edge=(np.abs(X[:,0]-X[:,0].max())<1e-6);mid=edge&(X[:,1]<5);cor=np.argmax(X[:,0]+X[:,1])
    din_mid=-D[mid,0].mean();din_cor=-(D[cor,0]+D[cor,1])/np.sqrt(2)
    d2=f['OP20/blank/node_displacement'][:];sb=d2[1]-d2[0]
    Q.append([1-th.min()/t0,ep,din_mid,din_cor,np.abs(sb).max(),np.abs(sb[:,2]).max(),np.sqrt((sb**2).sum(1).mean())])
    TH.append(th.astype(np.float32));SB.append(sb[:,2].astype(np.float32) if sb.shape[0]==4213 else np.full(4213,np.nan,np.float32))
np.savez_compressed('_E4_ddacs_extract.npz',P=np.array(P),Q=np.array(Q),TH=np.array(TH),SB=np.array(SB),idx=np.array(IDX),
  pcols=np.array(['convex']+keys[1:]),qcols=np.array(['thinning','epsp_max','drawin_mid','drawin_corner','sb_max','sb_z_max','sb_rms']))
print(len(fs),np.array(Q).mean(0),np.array(Q).std(0))
