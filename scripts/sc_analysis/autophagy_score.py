#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Autophagy gene-set scoring in colonic mucosa single-cell data.
Dataset: CELLxGENE IBD/healthy-control (GSE214695/GSE235236/GSE234713), 46,700 cells.
Gene set: GO:0006914 (autophagy), human, from QuickGO (549 genes matched in matrix).

Two complementary scores:
  1) AUCell-style: recovery AUC of gene set in each cell's expression rank (rank-based, scale-free).
  2) Control-corrected module score: mean expression of gene set minus mean of 100
     expression-binned size-matched random gene sets (Seurat AddModuleScore style).

Only numpy/scipy/h5py/matplotlib required. Produces publication figures + stats tables.
"""
import os, sys, json, hashlib
import h5py
import numpy as np
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
H5 = os.path.join(BASE, "data", "ibd_uc.h5ad")
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)

RNG_SEED = 20261212
NCTRL = 100
NBINS = 25

def read_series(g, k):
    o = g[k]
    if isinstance(o, h5py.Dataset):
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in o[:]])
    codes = o["codes"][:]
    cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in o["categories"][:]])
    return cats[codes]

print("Loading h5ad ...")
fh = h5py.File(H5, "r")
Xgrp = fh["X"]
X = sp.csr_matrix((Xgrp["data"][:], Xgrp["indices"][:], Xgrp["indptr"][:]),
                  shape=tuple(Xgrp.attrs["shape"])).astype(np.float32)
cell_type = read_series(fh["obs"], "cell_type")
disease = read_series(fh["obs"], "disease")
donor = read_series(fh["obs"], "donor_id")
mayo = read_series(fh["obs"], "endoscopic_mayo_score")
genes = read_series(fh["var"], "feature_name")
umap = np.array(fh["obsm"]["X_umap"][:])
fh.close()
n_cells, n_genes = X.shape
print("Matrix:", X.shape, "nnz:", X.nnz)

# log1p(CPM/1e4) normalization, consistent with prior analyses
rowsum = np.asarray(X.sum(axis=1)).ravel()
rowsum[rowsum == 0] = 1
Xn = X.multiply((1e4 / rowsum).astype(np.float32)[:, None]).tocsr()
Xn.data = np.log1p(Xn.data)

# ---- Gene set ----
gset = json.load(open(os.path.join(BASE, "data", "autophagy_geneset.json")))
gene_index = {}
for i, g in enumerate(genes):
    gene_index.setdefault(g, i)
autogenes = [g for g in gset["experimental"] if g in gene_index]
gidx = np.array([gene_index[g] for g in autogenes], dtype=int)
print("Autophagy genes (GO:0006914, experimental-backed, matched):", len(gidx))

# ---- AUCell-style score (rank-based) ----
# For each cell: rank all expressed genes by expression; AUC = recovery of gene set
# in the top-ranked genes, normalized to gene-set size (K = gene set size by convention).
print("Computing AUCell-style scores ...")
indptr = Xn.indptr
indices = Xn.indices
data = Xn.data
auc = np.zeros(n_cells, dtype=np.float32)
K = len(gidx)
# AUCell: rank ALL gene-set genes (including non-expressed ones, which rank lowest)
# against each cell's expression ranking. AUC = mean relative rank of gene-set genes.
for c in range(n_cells):
    s, e = indptr[c], indptr[c + 1]
    vals_c = data[s:e]
    n_exp = vals_c.size
    if n_exp == 0:
        auc[c] = 0.0
        continue
    sorted_vals = np.sort(vals_c)[::-1]
    neg_sorted = -sorted_vals
    gs_c = np.asarray(Xn[c, gidx].toarray()).ravel()  # expression of all K gene-set genes
    # For v>0: rank = #genes with higher expression + 1. For v=0: place at bottom (n_exp).
    ranks = np.searchsorted(neg_sorted, -gs_c, side="left") + 1
    ranks = np.minimum(ranks, n_exp)
    auc[c] = np.mean((n_exp - ranks + 1.0) / n_exp)

# ---- Control-corrected module score (AddModuleScore style) ----
print("Computing control-corrected module scores ...")
mean_expr = np.asarray(Xn.mean(axis=0)).ravel()
logmean = np.log1p(mean_expr)
bins = np.digitize(logmean, np.percentile(logmean[logmean > 0], np.linspace(0, 100, NBINS + 1)[1:-1]))
gene_pool_by_bin = {}
for b in range(NBINS + 1):
    pool = np.where(bins == b)[0]
    pool = pool[~np.isin(pool, gidx)]
    if pool.size > 0:
        gene_pool_by_bin[b] = pool
rng = np.random.default_rng(RNG_SEED)
ctrl_sum = np.zeros(n_cells, dtype=np.float32)
target_mean = np.asarray(Xn[:, gidx].mean(axis=1)).ravel()
for it in range(NCTRL):
    ctrl_idx = np.empty(K, dtype=int)
    for j, g in enumerate(gidx):
        pool = gene_pool_by_bin.get(int(bins[g]))
        ctrl_idx[j] = pool[rng.integers(0, pool.size)] if pool is not None else g
    ctrl_sum += np.asarray(Xn[:, ctrl_idx].mean(axis=1)).ravel()
modscore = target_mean - ctrl_sum / NCTRL

rho, _ = spearmanr(auc, modscore)
print("AUCell vs module score Spearman rho = %.3f" % rho)

# ---- S100A8 expression (for correlation / narrative) ----
s100_idx = gene_index.get("S100A8")
s100 = np.asarray(Xn[:, s100_idx].toarray()).ravel() if s100_idx is not None else np.zeros(n_cells)

# ---- Cell type label cleanup ----
def short_ct(x):
    m = {
        "colon epithelial cell": "Epithelial",
        "myeloid cell": "Myeloid",
        "T cell of anorectum": "T cell",
        "plasma cell": "Plasma cell",
        "stromal cell of lamina propria of colon": "Stromal",
    }
    return m.get(x, x)
ct_short = np.array([short_ct(x) for x in cell_type])
ct_order = ["Epithelial", "Myeloid", "T cell", "Plasma cell", "Stromal"]
dis_short = np.array([{"normal": "HC", "ulcerative colitis": "UC", "Crohn disease": "CD"}.get(x, x) for x in disease])
dis_order = ["HC", "UC", "CD"]

# ---- Statistics ----
summary_rows = []
de_rows = []
corr_rows = []
for ct in ct_order:
    for dis in dis_order:
        m = (ct_short == ct) & (dis_short == dis)
        if m.sum() == 0:
            continue
        summary_rows.append({
            "cell_type": ct, "disease": dis, "n_cells": int(m.sum()),
            "auc_mean": round(float(auc[m].mean()), 4),
            "auc_median": round(float(np.median(auc[m])), 4),
            "modscore_mean": round(float(modscore[m].mean()), 4),
        })
    uc = (ct_short == ct) & (dis_short == "UC")
    hc = (ct_short == ct) & (dis_short == "HC")
    if uc.sum() > 10 and hc.sum() > 10:
        u, p = mannwhitneyu(auc[uc], auc[hc], alternative="two-sided")
        u2, p2 = mannwhitneyu(modscore[uc], modscore[hc], alternative="two-sided")
        de_rows.append({
            "cell_type": ct, "n_UC": int(uc.sum()), "n_HC": int(hc.sum()),
            "auc_UC": round(float(auc[uc].mean()), 4),
            "auc_HC": round(float(auc[hc].mean()), 4),
            "auc_delta": round(float(auc[uc].mean() - auc[hc].mean()), 4),
            "auc_p": float("%.3g" % p),
            "mod_delta": round(float(modscore[uc].mean() - modscore[hc].mean()), 4),
            "mod_p": float("%.3g" % p2),
        })
    for dis in dis_order:
        m = (ct_short == ct) & (dis_short == dis)
        if m.sum() > 50:
            r, pv = spearmanr(auc[m], s100[m])
            corr_rows.append({
                "cell_type": ct, "disease": dis, "n": int(m.sum()),
                "spearman_rho": round(float(r), 4), "p": float("%.3g" % pv),
            })

import csv
def write_csv(name, rows):
    if not rows: return
    with open(os.path.join(FIG, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
write_csv("autophagy_summary.csv", summary_rows)
write_csv("autophagy_UC_vs_HC.csv", de_rows)
write_csv("autophagy_S100A8_corr.csv", corr_rows)

print("\n=== Autophagy score summary (AUCell) ===")
for r in summary_rows:
    print("  %-12s %s  n=%5d  AUC=%.4f  mod=%.4f" % (r["cell_type"], r["disease"], r["n_cells"], r["auc_mean"], r["modscore_mean"]))
print("\n=== UC vs HC differences ===")
for r in de_rows:
    print("  %-12s delta=%+.4f  p=%.3g | mod_delta=%+.4f p=%.3g" % (r["cell_type"], r["auc_delta"], r["auc_p"], r["mod_delta"], r["mod_p"]))
print("\n=== Autophagy vs S100A8 correlation ===")
for r in corr_rows:
    print("  %-12s %s rho=%+.3f p=%.3g" % (r["cell_type"], r["disease"], r["spearman_rho"], r["p"]))

# ---- Figures ----
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 0.8})
COL = {"HC": "#4C72B0", "UC": "#C44E52", "CD": "#8172B2"}

# Fig1: UMAP colored by AUCell score
fig, ax = plt.subplots(figsize=(7.2, 6))
sc = ax.scatter(umap[:, 0], umap[:, 1], c=auc, cmap="viridis", s=1.2, alpha=0.55, linewidths=0)
cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("Autophagy score (AUCell)")
ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
ax.set_title("Autophagy activity across colonic mucosa cells")
ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, "Fig1_Autophagy_UMAP." + ext), dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig2: violin of AUCell score by cell type, split by disease
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
for ax, dis in zip(axes, dis_order):
    parts = []
    for ct in ct_order:
        m = (ct_short == ct) & (dis_short == dis)
        parts.append(auc[m] if m.sum() > 0 else np.array([np.nan]))
    vp = ax.violinplot(parts, positions=range(1, len(ct_order) + 1), showmeans=True,
                       showextrema=False, widths=0.85, points=60)
    for body in vp["bodies"]:
        body.set_facecolor(COL[dis]); body.set_alpha(0.55); body.set_edgecolor("none")
    ax.set_xticks(range(1, len(ct_order) + 1))
    ax.set_xticklabels([c.replace(" ", "\n") for c in ct_order], fontsize=9)
    ax.set_title("%s (n=%d)" % (dis, (dis_short == dis).sum()), color=COL[dis])
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("Autophagy score (AUCell)")
fig.suptitle("Autophagy activity by cell type and disease status", y=1.02, fontsize=13)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, "Fig2_Autophagy_by_celltype_disease." + ext), dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig3: heatmap of mean AUCell score (cell type x disease) + annotation
M = np.full((len(ct_order), len(dis_order)), np.nan)
for i, ct in enumerate(ct_order):
    for j, dis in enumerate(dis_order):
        m = (ct_short == ct) & (dis_short == dis)
        if m.sum() > 0: M[i, j] = auc[m].mean()
fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(M, cmap="viridis", aspect="auto", vmin=np.nanmin(M), vmax=np.nanmax(M))
ax.set_xticks(range(len(dis_order))); ax.set_xticklabels(dis_order)
ax.set_yticks(range(len(ct_order))); ax.set_yticklabels(ct_order)
for i in range(len(ct_order)):
    for j in range(len(dis_order)):
        if not np.isnan(M[i, j]):
            ax.text(j, i, "%.3f" % M[i, j], ha="center", va="center",
                    color="white" if M[i, j] < (np.nanmin(M) + np.nanmax(M)) / 2 else "black", fontsize=10)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("Mean autophagy score")
ax.set_title("Cell-type-resolved autophagy activity")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, "Fig3_Autophagy_heatmap." + ext), dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig4: AUCell vs S100A8 in myeloid cells (UC vs HC)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, dis in zip(axes, ["HC", "UC"]):
    m = (ct_short == "Myeloid") & (dis_short == dis)
    ax.scatter(s100[m], auc[m], s=3, alpha=0.25, color=COL[dis], linewidths=0)
    r, pv = spearmanr(s100[m], auc[m])
    ax.set_xlabel("S100A8 expression (log1p CP10K)")
    ax.set_ylabel("Autophagy score (AUCell)")
    ax.set_title("%s myeloid  rho=%+.3f  p=%.2g  n=%d" % (dis, r, pv, m.sum()))
    ax.grid(alpha=0.25)
fig.suptitle("Autophagy score versus S100A8 in myeloid cells", y=1.02, fontsize=13)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, "Fig4_Autophagy_vs_S100A8." + ext), dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig5: two-score concordance
fig, ax = plt.subplots(figsize=(6, 5.5))
m = rng.choice(n_cells, size=min(6000, n_cells), replace=False)
ax.scatter(auc[m], modscore[m], s=4, alpha=0.3, color="#4C72B0", linewidths=0)
r5, _ = spearmanr(auc[m], modscore[m])
ax.set_xlabel("AUCell score"); ax.set_ylabel("Control-corrected module score")
ax.set_title("Concordance of two scoring methods (rho=%.3f)" % r5)
ax.grid(alpha=0.25)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, "Fig5_Score_concordance." + ext), dpi=300, bbox_inches="tight")
plt.close(fig)

# ---- Metadata ----
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
meta = {
    "dataset": "CELLxGENE IBD/healthy-control; GSE214695/GSE235236/GSE234713 (Nat Commun 2023, 10.1038/s41467-023-40156-6)",
    "h5ad_sha256": sha256(H5),
    "n_cells": int(n_cells), "n_genes": int(n_genes),
    "autophagy_geneset": "GO:0006914, QuickGO human taxon 9606, experimental-backed, matched in matrix",
    "n_autophagy_genes": int(K),
    "normalization": "log1p(counts per 10,000)",
    "scores": {"AUCell": "recovery AUC in per-cell expression rank",
               "module": "mean(geneset) - mean of 100 expression-binned size-matched random sets"},
    "score_concordance_spearman": round(float(rho), 4),
    "seed": RNG_SEED,
    "software": "Python 3.13, numpy, scipy, h5py, matplotlib",
    "date": "2026-12-12",
}
json.dump(meta, open(os.path.join(FIG, "autophagy_run_metadata.json"), "w"), indent=1)
print("\nDONE. Figures in", FIG)
