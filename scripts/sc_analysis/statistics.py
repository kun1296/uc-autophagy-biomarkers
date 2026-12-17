"""
Differential expression of the five hub genes in myeloid cells,
ulcerative colitis vs healthy controls (real data, non-parametric test).
"""
import os, csv
import numpy as np, h5py, scipy.sparse as sp
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__))
f=h5py.File(os.path.join(HERE,"data","ibd_uc.h5ad"),"r")
def rc(g,k):
    o=g[k]
    if isinstance(o,h5py.Dataset):
        return np.array([x.decode() if isinstance(x,bytes) else str(x) for x in o[:]])
    c=o["codes"][:]; cats=np.array([x.decode() if isinstance(x,bytes) else str(x) for x in o["categories"][:]])
    return cats[c]
ct=rc(f["obs"],"cell_type"); dz=rc(f["obs"],"disease")
Xg=f["X"]; X=sp.csr_matrix((Xg["data"][:],Xg["indices"][:],Xg["indptr"][:]),shape=tuple(Xg.attrs["shape"]))
gn=rc(f["var"],"feature_name")
cs=np.asarray(X.sum(1)).ravel(); cs[cs==0]=1
mye=ct=="myeloid cell"; uc=dz=="ulcerative colitis"; hc=dz=="normal"
HUB=["S100A8","USP30","CHMP4B","SNX30","BAG3"]
rows=[]
print("gene | mean_UC | mean_HC | pct_UC | pct_HC | p(MWU) | log2FC | n_UC | n_HC")
for g in HUB:
    gi=int(np.where(gn==g)[0][0]); v=np.log1p(X[:,gi].toarray().ravel()/cs*1e4)
    a=v[mye&uc]; b=v[mye&hc]
    p=float(stats.mannwhitneyu(a,b,alternative="two-sided").pvalue)
    l2=float(np.log2((a.mean()+0.01)/(b.mean()+0.01)))
    r={"gene":g,"cell_type":"Myeloid","mean_UC":round(float(a.mean()),4),"mean_HC":round(float(b.mean()),4),
       "pct_UC":round(float((a>0).mean())*100,2),"pct_HC":round(float((b>0).mean())*100,2),
       "p_MannWhitney":p,"log2FC":round(l2,3),"n_UC":int(a.size),"n_HC":int(b.size)}
    rows.append(r)
    print(f"{g:8s} | {a.mean():.4f} | {b.mean():.4f} | {(a>0).mean()*100:5.1f}% | {(b>0).mean()*100:5.1f}% | {p:.3e} | {l2:6.2f} | {a.size} | {b.size}")
f.close()
with open(os.path.join(HERE,"figures","myeloid_DE_summary.csv"),"w",newline="",encoding="utf-8") as fh:
    w=csv.DictWriter(fh,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print("saved myeloid_DE_summary.csv")
