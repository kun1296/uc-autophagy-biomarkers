"""
Single-cell localization of five autophagy-related hub genes in ulcerative
colitis, using a REAL public dataset from CELLxGENE (derived from GSE214695 /
GSE235236 / GSE234713, Nat Commun 2023, DOI 10.1038/s41467-023-40156-6).

Dataset: 46,700 cells x 32,354 genes; 18 donors (6 UC, 6 CD, 6 healthy).
The .h5ad ships with cell-type annotations and UMAP coordinates, so no
re-clustering is required. We compute log1p(CPM) expression of the five hub
genes and visualize their cell-type-specific localization under UC.

Outputs (figures/):
  Fig1_UMAP_celltypes.png/.pdf     UMAP colored by cell type
  Fig2_DotPlot_hub_genes.png/.pdf  dot plot: expression x fraction, by cell type
  Fig3_FeaturePlot.png/.pdf        UMAP feature plots of 5 hub genes
  Fig4_Violin_UC_vs_HC.png/.pdf    violin plots UC vs healthy, per cell type
  Fig5_GroupComparison.png/.pdf    aggregated expression UC vs HC across cell types
  expression_summary.csv           numeric summary backing the figures
  run_metadata.json                provenance (dataset, versions, checksums)

Only numpy + scipy + matplotlib + h5py are required (no scanpy/pandas/seaborn).
"""
import os, json, hashlib, platform, datetime
import numpy as np
import h5py
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

HERE = os.path.dirname(os.path.abspath(__file__))
H5AD = os.path.join(HERE, "data", "ibd_uc.h5ad")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

HUB = ["S100A8", "USP30", "CHMP4B", "SNX30", "BAG3"]
# friendly short labels for display
HUB_LABEL = {"S100A8":"S100A8","USP30":"USP30","CHMP4B":"CHMP4B","SNX30":"SNX30","BAG3":"BAG3"}

# Because the file uses a categorical `gene_symbols` column, feature_name is the
# primary gene name. We map hub genes via the explicit gene_symbols column if present.

def read_categorical(group, key):
    obj = group[key]
    if isinstance(obj, h5py.Dataset):
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in obj[:]])
    codes = obj["codes"][:]
    cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in obj["categories"][:]])
    return cats[codes]

print("Loading", H5AD)
f = h5py.File(H5AD, "r")

# ---- obs metadata ----
obs = f["obs"]
cell_type = read_categorical(obs, "cell_type")
disease = read_categorical(obs, "disease")
donor = read_categorical(obs, "donor_id")
tissue = read_categorical(obs, "tissue")
n_obs = len(cell_type)
print("cells:", n_obs)
print("cell types:", sorted(set(cell_type)))
print("diseases:", {d:int((disease==d).sum()) for d in sorted(set(disease))})

# ---- X: CSR sparse ----
Xg = f["X"]
X = sp.csr_matrix((Xg["data"][:], Xg["indices"][:], Xg["indptr"][:]),
                  shape=tuple(Xg.attrs["shape"]))
print("X shape:", X.shape, "nnz:", X.nnz)

# ---- gene index for hubs ----
gname = read_categorical(f["var"], "feature_name")
gsym = read_categorical(f["var"], "gene_symbols") if "gene_symbols" in f["var"] else gname
name_arr = gsym if sum(g in gsym for g in HUB) >= sum(g in gname for g in HUB) else gname
gene_idx = {}
for g in HUB:
    m = np.where(name_arr == g)[0]
    if len(m) == 0:
        m = np.where(gname == g)[0]
    gene_idx[g] = int(m[0])
    print(f"  hub {g} -> row {gene_idx[g]} ({name_arr[gene_idx[g]]})")

# ---- UMAP ----
umap = f["obsm/X_umap"][:]
f.close()

# ---- total counts per cell for CPM normalization ----
cell_sums = np.asarray(X.sum(axis=1)).ravel()
cell_sums[cell_sums == 0] = 1

# ---- log1p(CPM) matrix for the 5 hub genes (cells x 5) ----
logexpr = np.zeros((n_obs, len(HUB)), dtype=np.float32)
for j, g in enumerate(HUB):
    col = X[:, gene_idx[g]].toarray().ravel().astype(np.float32)
    cpm = col / cell_sums * 1e4
    logexpr[:, j] = np.log1p(cpm)

# ordered cell types (biological order)
CT_ORDER = ["colon epithelial cell", "myeloid cell", "T cell of anorectum",
            "plasma cell", "stromal cell of lamina propria of colon"]
CT_SHORT = {"colon epithelial cell":"Epithelial", "myeloid cell":"Myeloid",
            "T cell of anorectum":"T cell", "plasma cell":"Plasma",
            "stromal cell of lamina propria of colon":"Stromal"}
CT_ORDER = [c for c in CT_ORDER if c in set(cell_type)] + [c for c in sorted(set(cell_type)) if c not in CT_ORDER]
DIS_ORDER = [d for d in ["normal","ulcerative colitis","Crohn disease"] if d in set(disease)]

# =========================================================
# Global matplotlib style (publication quality)
# =========================================================
plt.rcParams.update({
    "font.family":"sans-serif", "font.sans-serif":["DejaVu Sans"],
    "font.size":9, "axes.titlesize":10, "axes.labelsize":9,
    "xtick.labelsize":8, "ytick.labelsize":8, "legend.fontsize":8,
    "figure.dpi":150, "savefig.dpi":300, "pdf.fonttype":42,
    "axes.linewidth":0.8, "axes.spines.top":False, "axes.spines.right":False,
})

def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  saved", name)

# =========================================================
# Fig 1: UMAP by cell type
# =========================================================
ct_colors = ["#4E79A7","#F28E2B","#E15759","#76B7B2","#59A14F"][:len(CT_ORDER)]
cmap_ct = {c:ct_colors[i] for i,c in enumerate(CT_ORDER)}
fig, ax = plt.subplots(figsize=(5.6,4.6))
for c in CT_ORDER:
    m = cell_type == c
    ax.scatter(umap[m,0], umap[m,1], s=0.35, c=cmap_ct[c], label=CT_SHORT.get(c,c),
               linewidths=0, alpha=0.6, rasterized=True)
ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
ax.set_title("Single-cell map of colonic mucosa")
ax.legend(markerscale=5, frameon=False, loc="upper right")
save(fig, "Fig1_UMAP_celltypes")

# =========================================================
# Fig 2: Dot plot (mean expression = color, fraction expressing = size)
# =========================================================
fig, ax = plt.subplots(figsize=(7.2,4.0))
mat_mean = np.zeros((len(HUB), len(CT_ORDER)))
mat_frac = np.zeros_like(mat_mean)
for i,g in enumerate(HUB):
    for k,c in enumerate(CT_ORDER):
        m = cell_type == c
        vals = logexpr[m, i]
        mat_mean[i,k] = vals.mean()
        mat_frac[i,k] = (vals > 0).mean()
xmax = mat_mean.max() if mat_mean.max()>0 else 1
for i in range(len(HUB)):
    for k in range(len(CT_ORDER)):
        ax.scatter(k, i, s=mat_frac[i,k]*260+12,
                   c=[mat_mean[i,k]], cmap="Reds", vmin=0, vmax=xmax,
                   edgecolors="none")
ax.set_xticks(range(len(CT_ORDER)))
ax.set_xticklabels([CT_SHORT.get(c,c) for c in CT_ORDER], rotation=30, ha="right")
ax.set_yticks(range(len(HUB))); ax.set_yticklabels(HUB)
ax.set_xlim(-0.6, len(CT_ORDER)-0.4); ax.set_ylim(-0.6, len(HUB)-0.4)
cb = plt.colorbar(ax.collections[0] if len(ax.collections)>0 else plt.cm.ScalarMappable(norm=Normalize(0,xmax),cmap="Reds"),
                  ax=ax, fraction=0.03, pad=0.02)
cb.set_label("Mean log1p(CP10K)")
ax.set_title("Hub-gene expression across cell types")
# size legend
for frac in [0.2,0.5,0.8]:
    ax.scatter([],[], s=frac*260+12, c="gray", alpha=0.6, label=f"{int(frac*100)}%")
ax.legend(title="% expressing", frameon=False, loc="center left", bbox_to_anchor=(1.18,0.5), markerscale=1)
save(fig, "Fig2_DotPlot_hub_genes")

# =========================================================
# Fig 3: Feature plots on UMAP (all cells)
# =========================================================
fig, axes = plt.subplots(1,5, figsize=(17,3.6))
for j,(g,ax) in enumerate(zip(HUB, axes)):
    v = logexpr[:,j]
    ax.scatter(umap[:,0], umap[:,1], c=v, cmap="Reds", s=0.35,
               vmin=0, vmax=np.percentile(v,99.5), linewidths=0, alpha=0.85, rasterized=True)
    ax.set_title(g); ax.set_xlabel("UMAP 1")
    ax.set_xticks([]); ax.set_yticks([])
axes[0].set_ylabel("UMAP 2")
fig.suptitle("Spatial expression of hub genes on UMAP", y=1.02, fontsize=11)
save(fig, "Fig3_FeaturePlot")

# =========================================================
# Fig 4: Violin plots — UC vs healthy, by cell type
# =========================================================
uc_mask = disease == "ulcerative colitis"
hc_mask = disease == "normal"
fig, axes = plt.subplots(2, 3, figsize=(11,6.5))
axes = axes.ravel()
for j,g in enumerate(HUB):
    ax = axes[j]
    data_to_plot=[]; labels=[]
    for c in CT_ORDER:
        for mask,lab in [(hc_mask,"HC"),(uc_mask,"UC")]:
            sel = mask & (cell_type==c)
            if sel.sum() >= 5:
                data_to_plot.append(logexpr[sel,j]); labels.append(f"{CT_SHORT[c]}\n{lab}")
    parts = ax.violinplot(data_to_plot, showextrema=False, widths=0.9)
    for idx,body in enumerate(parts["bodies"]):
        is_uc = labels[idx].endswith("UC")
        body.set_facecolor("#E15759" if is_uc else "#4E79A7")
        body.set_alpha(0.55); body.set_edgecolor("none")
    ax.set_xticks(range(1,len(labels)+1))
    ax.set_xticklabels([l.replace("\n"," ") for l in labels], rotation=60, ha="right", fontsize=6)
    ax.set_ylabel("log1p(CP10K)"); ax.set_title(g)
axes[-1].axis("off")
fig.suptitle("Hub-gene expression: ulcerative colitis vs healthy, by cell type", y=1.0, fontsize=11)
fig.tight_layout()
save(fig, "Fig4_Violin_UC_vs_HC")

# =========================================================
# Fig 5: Mean expression heatmap UC vs HC across cell types
# =========================================================
fig, axes = plt.subplots(1,2, figsize=(10.5,4.2), sharey=True)
for ax_idx,(mask,title) in enumerate([(hc_mask,"Healthy controls"),(uc_mask,"Ulcerative colitis")]):
    M = np.zeros((len(CT_ORDER), len(HUB)))
    for k,c in enumerate(CT_ORDER):
        sel = mask & (cell_type==c)
        for i in range(len(HUB)):
            M[k,i] = logexpr[sel,i].mean() if sel.sum()>0 else 0
    im = ax.imshow(M, cmap="Reds", aspect="auto", vmin=0, vmax=max(M.max(),0.1))
    ax.set_xticks(range(len(HUB))); ax.set_xticklabels(HUB, rotation=45, ha="right")
    ax.set_yticks(range(len(CT_ORDER))); ax.set_yticklabels([CT_SHORT.get(c,c) for c in CT_ORDER])
    ax.set_title(title)
    if ax_idx==1:
        cb=plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Mean log1p(CP10K)")
fig.suptitle("Cell-type-resolved expression of hub genes", y=1.0, fontsize=11)
save(fig, "Fig5_GroupComparison")

# =========================================================
# Numeric summary table
# =========================================================
rows=[]
for c in CT_ORDER:
    for g_i,g in enumerate(HUB):
        for mask,grp in [(hc_mask,"HC"),(uc_mask,"UC")]:
            sel = mask & (cell_type==c)
            if sel.sum()==0: continue
            v = logexpr[sel,g_i]
            rows.append({"cell_type":CT_SHORT.get(c,c),"gene":g,"group":grp,
                         "n_cells":int(sel.sum()),"pct_expressing":round(float((v>0).mean())*100,2),
                         "mean_log1p_CP10K":round(float(v.mean()),4)})
import csv
with open(os.path.join(FIG,"expression_summary.csv"),"w",newline="",encoding="utf-8") as fh:
    w=csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print("  saved expression_summary.csv")

# =========================================================
# Provenance metadata
# =========================================================
sha = hashlib.sha256()
with open(H5AD,"rb") as fh:
    for chunk in iter(lambda: fh.read(1<<20), b""): sha.update(chunk)
meta = {
  "dataset_title":"IBD and HC 10x Single-cell transcriptomics data",
  "collection_id":"7c7bd6c2-925b-4034-baab-620ef1b760e1",
  "dataset_id":"9bfecd44-e6b5-4072-9b64-cb7f0a117f88",
  "source_geo":["GSE214695","GSE235236","GSE234713"],
  "doi":"10.1038/s41467-023-40156-6",
  "portal":"CELLxGENE Discover (curation/v1)",
  "h5ad_sha256":sha.hexdigest(),
  "n_cells":int(n_obs),"n_genes":int(X.shape[1]),
  "cell_counts_by_disease":{d:int((disease==d).sum()) for d in DIS_ORDER},
  "hub_gene_indices":gene_idx,
  "normalization":"log1p(CPM/1e4) i.e. log1p(counts per 10k)",
  "python":platform.python_version(),
  "numpy":np.__version__,"h5py":h5py.__version__,"scipy":sp.__version__ if hasattr(sp,'__version__') else __import__('scipy').__version__,
  "run_time":datetime.datetime.now().isoformat(),
  "note":"X_umap and cell_type labels shipped in the h5ad were used directly; no re-clustering."
}
with open(os.path.join(FIG,"run_metadata.json"),"w",encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2, ensure_ascii=False)
print("  saved run_metadata.json")
print("DONE. Figures in", FIG)
