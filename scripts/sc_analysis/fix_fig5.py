"""Regenerate Fig5 heatmap correctly (colorbar attached to the right figure)."""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
H5AD = os.path.join(HERE, "data", "ibd_uc.h5ad")
HUB = ["S100A8","USP30","CHMP4B","SNX30","BAG3"]
CT_ORDER=["colon epithelial cell","myeloid cell","T cell of anorectum",
          "plasma cell","stromal cell of lamina propria of colon"]
CT_SHORT={"colon epithelial cell":"Epithelial","myeloid cell":"Myeloid",
          "T cell of anorectum":"T cell","plasma cell":"Plasma",
          "stromal cell of lamina propria of colon":"Stromal"}

def read_cat(group,key):
    obj=group[key]
    if isinstance(obj,h5py.Dataset):
        return np.array([x.decode() if isinstance(x,bytes) else str(x) for x in obj[:]])
    codes=obj["codes"][:]; cats=np.array([x.decode() if isinstance(x,bytes) else str(x) for x in obj["categories"][:]])
    return cats[codes]

# Read summary csv (already computed) to rebuild matrices
rows=list(csv.DictReader(open(os.path.join(FIG,"expression_summary.csv"),encoding="utf-8")))
CT_IN=[CT_SHORT[c] for c in CT_ORDER]
M={g:{} for g in HUB}
for r in rows:
    M[r["gene"]].setdefault(r["cell_type"],{})[r["group"]]=float(r["mean_log1p_CP10K"])

def matrix(grp):
    A=np.zeros((len(CT_IN),len(HUB)))
    for k,ct in enumerate(CT_IN):
        for j,g in enumerate(HUB):
            A[k,j]=M[g].get(ct,{}).get(grp,0.0)
    return A

plt.rcParams.update({"font.family":"sans-serif","font.size":9,"savefig.dpi":300,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False})
HC=matrix("HC"); UC=matrix("UC")
vmax=max(HC.max(),UC.max())
fig,axes=plt.subplots(1,3,figsize=(12.2,4.4),gridspec_kw={"width_ratios":[1,1,0.12]})
for ax,A,title in [(axes[0],HC,"Healthy controls"),(axes[1],UC,"Ulcerative colitis")]:
    im=ax.imshow(A,cmap="Reds",aspect="auto",vmin=0,vmax=vmax)
    ax.set_xticks(range(len(HUB))); ax.set_xticklabels(HUB,rotation=45,ha="right")
    ax.set_yticks(range(len(CT_IN))); ax.set_yticklabels(CT_IN)
    ax.set_title(title)
cb=fig.colorbar(im,cax=axes[2]); cb.set_label("Mean log1p(CP10K)")
fig.suptitle("Cell-type-resolved expression of hub genes",y=1.0,fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(FIG,"Fig5_GroupComparison.png"),bbox_inches="tight",dpi=300)
fig.savefig(os.path.join(FIG,"Fig5_GroupComparison.pdf"),bbox_inches="tight")
plt.close(fig)
print("Fig5 regenerated, vmax=",round(float(vmax),3))
