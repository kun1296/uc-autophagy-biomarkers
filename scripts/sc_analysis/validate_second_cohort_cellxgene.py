"""
Independent second single-cell cohort for S100A8 localization validation.

Dataset: CELLxGENE collection 75e35754-bd21-4562-a4f8-39eaa4dfce36
Dataset ID: 56bbabcb-3968-4206-8e0b-4a7d6bda5195
Title: single-cell RNA sequencing of healthy control, ulcerative colitis,
       and primary sclerosing cholangitis concomitant with ulcerative colitis
       colonic mucosa
DOI: 10.1038/s41467-026-75231-1
Cells: 320,979; genes: 37,490; PSC samples excluded from UC-vs-HC comparisons.

The h5ad is ~2.7 GB with 573,812,741 nonzeros. To keep memory usage modest,
this script streams CSR row blocks, computes cell totals and only a small
panel of marker genes; it never densifies the full matrix.

Outputs go to sc_analysis/second_cohort_figures/.
"""
import os, json, csv, hashlib, platform, datetime, math
import h5py
import numpy as np
from scipy.stats import mannwhitneyu, rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
H5AD = os.path.join(HERE, "data", "colon_hc_uc_psc_uc.h5ad")
OUT = os.path.join(HERE, "second_cohort_figures")
os.makedirs(OUT, exist_ok=True)

MARKERS = ["S100A8", "S100A9", "LYZ", "CD14", "FCN1", "CD3D", "CD3E",
           "MS4A1", "NKG7", "EPCAM", "COL1A1", "PECAM1"]

MYELOID = {"macrophage", "conventional dendritic cell", "dendritic cell",
           "plasmacytoid dendritic cell", "cycling mononuclear phagocyte"}
EPITHELIAL = {"epithelial cell of large intestine", "intestinal crypt stem cell of large intestine",
              "intestine goblet cell", "tuft cell of colon"}
TNK = {"CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell",
       "gamma-delta T cell", "T-helper 17 cell", "regulatory T cell",
       "CD8-positive, alpha-beta memory T cell", "T follicular helper cell",
       "natural killer cell", "group 3 innate lymphoid cell", "cycling T cell"}
BPLASMA = {"memory B cell", "naive B cell", "cycling B cell", "plasma cell"}
STROMAL = {"fibroblast", "myofibroblast cell", "fibroblastic reticular cell",
           "pericyte", "type I enteric glial cell"}
ENDOTHELIAL = {"capillary endothelial cell", "vein endothelial cell", "endothelial cell",
               "endothelial cell of artery", "endothelial cell of lymphatic vessel"}
MAST = {"mast cell"}

CLASS_ORDER = ["Myeloid", "Epithelial", "T/NK/ILC", "B/Plasma", "Stromal", "Endothelial", "Mast", "Other"]
CLASS_LABEL = {c: c for c in CLASS_ORDER}
CLASS_COLORS = {"Myeloid": "#E15759", "Epithelial": "#4E79A7", "T/NK/ILC": "#76B7B2",
                "B/Plasma": "#F28E2B", "Stromal": "#59A14F", "Endothelial": "#B07AA1",
                "Mast": "#FF9DA7", "Other": "#BAB0AC"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
})

def read_cat(group, key):
    obj = group[key]
    if isinstance(obj, h5py.Dataset):
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in obj[:]], dtype=object)
    codes = obj["codes"][:]
    cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in obj["categories"][:]], dtype=object)
    return cats[codes]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  saved", name, flush=True)

def auc_score(pos, neg):
    pos = np.asarray(pos, dtype=float); neg = np.asarray(neg, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = rankdata(np.r_[pos, neg])
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def mw_p(pos, neg):
    if len(pos) < 3 or len(neg) < 3:
        return float("nan")
    try:
        return float(mannwhitneyu(pos, neg, alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")

def fmt_p(p):
    return f"{p:.3g}" if not math.isnan(p) else "NA"

def fmt_auc(a):
    return round(float(a), 3) if not math.isnan(a) else "NA"

print("Loading obs/var metadata", flush=True)
with h5py.File(H5AD, "r") as f:
    obs = f["obs"]
    disease = read_cat(obs, "disease")
    donor = read_cat(obs, "donor_id")
    inflammation = read_cat(obs, "inflammation")
    tissue = read_cat(obs, "tissue")
    cell_type = read_cat(obs, "cell_type")
    author_ct = read_cat(obs, "author_cell_type")
    gene_name = read_cat(f["var"], "feature_name")
    umap = f["obsm/X_umap"][:]
    indptr = f["X/indptr"][:]
    n_cells = len(disease)
    n_genes = len(gene_name)
    nnz = int(f["X/data"].shape[0])

gene_index = {}
for g in MARKERS:
    hits = np.where(gene_name == g)[0]
    if len(hits):
        gene_index[g] = int(hits[0])
        print(f"  {g} -> var row {gene_index[g]}", flush=True)
    else:
        print(f"  WARNING: {g} not found", flush=True)

# Map fine cell types to broad classes for cross-cohort comparability.
cell_class = np.array(["Other"] * n_cells, dtype=object)
for cls, members in [("Myeloid", MYELOID), ("Epithelial", EPITHELIAL), ("T/NK/ILC", TNK),
                     ("B/Plasma", BPLASMA), ("Stromal", STROMAL),
                     ("Endothelial", ENDOTHELIAL), ("Mast", MAST)]:
    cell_class[np.isin(cell_type, list(members))] = cls

# Stream CSR by row blocks: cell totals + marker columns only.
counts = {g: np.zeros(n_cells, dtype=np.float32) for g in gene_index}
totals = np.zeros(n_cells, dtype=np.float32)
block = 8000
print("Streaming expression matrix", flush=True)
with h5py.File(H5AD, "r") as f:
    data_ds = f["X/data"]
    idx_ds = f["X/indices"]
    for start in range(0, n_cells, block):
        end = min(start + block, n_cells)
        p0, p1 = int(indptr[start]), int(indptr[end])
        if p1 <= p0:
            continue
        d = data_ds[p0:p1]
        idx = idx_ds[p0:p1]
        local_ptr = indptr[start:end + 1] - p0
        nz_rows = np.where(np.diff(local_ptr) > 0)[0]
        if len(nz_rows):
            starts = local_ptr[:-1][nz_rows]
            sums = np.zeros(end - start, dtype=np.float32)
            sums[nz_rows] = np.add.reduceat(d, starts)
            totals[start:end] = sums
        row_ids = np.repeat(np.arange(start, end, dtype=np.int32), np.diff(local_ptr))
        for g, gi in gene_index.items():
            m = idx == gi
            if m.any():
                np.add.at(counts[g], row_ids[m], d[m])
        if (start // block) % 10 == 0:
            print("  rows", start, "/", n_cells, flush=True)

denom = totals.copy(); denom[denom == 0] = 1.0
logexpr = {g: np.log1p(counts[g] / denom * 1e4) for g in gene_index}

hc = disease == "normal"
uc = disease == "ulcerative colitis"
psc = disease == "primary sclerosing cholangitis"
inflamed = inflammation == "inflamed"
analysis_mask = hc | uc

fig, ax = plt.subplots(figsize=(6.0, 5.0))
for cls in CLASS_ORDER:
    m = analysis_mask & (cell_class == cls)
    if m.sum() == 0:
        continue
    ax.scatter(umap[m, 0], umap[m, 1], s=0.12, c=[CLASS_COLORS[cls]],
               label=f"{cls} (n={m.sum()})", linewidths=0, alpha=0.55, rasterized=True)
ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
ax.set_title("Second cohort: colon mucosa (HC + UC)")
ax.legend(markerscale=8, frameon=False, loc="upper right")
save(fig, "Second_Fig1_UMAP_cellclasses")

v = logexpr["S100A8"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, mask, title in [(axes[0], hc, "Healthy controls"), (axes[1], uc, "Ulcerative colitis")]:
    ax.scatter(umap[mask, 0], umap[mask, 1], c=v[mask], cmap="Reds", s=0.12,
               vmin=0, vmax=np.percentile(v[analysis_mask], 99), linewidths=0,
               alpha=0.8, rasterized=True)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("S100A8 expression on UMAP (second cohort)", y=1.0)
save(fig, "Second_Fig2_S100A8_featureplot")

# Marker dot plot in UC cells
fig, ax = plt.subplots(figsize=(8.6, 4.5))
markers = [g for g in MARKERS if g in logexpr]
M = np.zeros((len(markers), len(CLASS_ORDER)))
F = np.zeros_like(M)
for i, g in enumerate(markers):
    for k, cls in enumerate(CLASS_ORDER):
        m = uc & (cell_class == cls)
        if m.sum() == 0:
            continue
        M[i, k] = logexpr[g][m].mean()
        F[i, k] = (counts[g][m] > 0).mean()
vmax = max(M.max(), 0.1)
for i in range(len(markers)):
    for k in range(len(CLASS_ORDER)):
        ax.scatter(k, i, s=F[i, k] * 300 + 10, c=[M[i, k]], cmap="Reds",
                   vmin=0, vmax=vmax, edgecolors="none")
ax.set_xticks(range(len(CLASS_ORDER))); ax.set_xticklabels(CLASS_ORDER, rotation=35, ha="right")
ax.set_yticks(range(len(markers))); ax.set_yticklabels(markers)
sm = plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap="Reds")
cb = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Mean log1p(CP10K)")
for frac in [0.2, 0.5, 0.8]:
    ax.scatter([], [], s=frac * 300 + 10, c="gray", alpha=0.6, label=f"{int(frac*100)}%")
ax.legend(title="% expressing", frameon=False, loc="center left", bbox_to_anchor=(1.15, 0.5))
ax.set_title("Second cohort: marker localization in UC mucosa")
save(fig, "Second_Fig3_DotPlot")

# Violin by broad class split by disease
fig, ax = plt.subplots(figsize=(9.2, 5.0))
data_to_plot, labels, colors = [], [], []
for cls in CLASS_ORDER:
    for mask, grp in [(hc, "HC"), (uc, "UC")]:
        m = mask & (cell_class == cls)
        if m.sum() >= 5:
            data_to_plot.append(v[m]); labels.append(f"{cls}\n{grp}")
            colors.append("#4E79A7" if grp == "HC" else "#E15759")
parts = ax.violinplot(data_to_plot, showextrema=False, widths=0.9)
for body, col in zip(parts["bodies"], colors):
    body.set_facecolor(col); body.set_alpha(0.55); body.set_edgecolor("none")
ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=6)
ax.set_ylabel("S100A8 log1p(CP10K)")
ax.set_title("Second cohort: S100A8 across cell classes")
save(fig, "Second_Fig4_S100A8_by_class")

# Myeloid UC vs HC: cell-level and donor-level
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
m_uc = uc & (cell_class == "Myeloid")
m_hc = hc & (cell_class == "Myeloid")
m_inf = m_uc & inflamed
parts = axes[0].violinplot([v[m_hc], v[m_uc], v[m_inf]], showextrema=False, widths=0.7)
for body, col in zip(parts["bodies"], ["#4E79A7", "#E15759", "#B82E2E"]):
    body.set_facecolor(col); body.set_alpha(0.55); body.set_edgecolor("none")
axes[0].set_xticks([1, 2, 3]); axes[0].set_xticklabels([f"HC\nn={m_hc.sum()}", f"UC\nn={m_uc.sum()}", f"UC inflamed\nn={m_inf.sum()}"])
axes[0].set_ylabel("S100A8 log1p(CP10K)"); axes[0].set_title("Cell-level myeloid")

def pseudobulk(mask, grp):
    out = []
    for d in sorted(set(donor[mask])):
        dm = mask & (donor == d)
        if dm.sum() < 20:
            continue
        out.append((d, math.log1p(float(counts["S100A8"][dm].sum()) / float(totals[dm].sum()) * 1e4)))
    return out

pb_hc = pseudobulk(hc & (cell_class == "Myeloid"), "HC")
pb_uc = pseudobulk(uc & (cell_class == "Myeloid"), "UC")
for i, vals, color, label in [(1, pb_hc, "#4E79A7", "HC"), (2, pb_uc, "#E15759", "UC")]:
    y = [x[1] for x in vals]
    axes[1].scatter(np.full(len(y), i), y, c=color, s=40, alpha=0.85, label=label)
axes[1].set_xlim(0.5, 2.5); axes[1].set_xticks([1, 2]); axes[1].set_xticklabels([f"HC\nn={len(pb_hc)}", f"UC\nn={len(pb_uc)}"])
axes[1].set_ylabel("Donor pseudobulk log1p(CP10K)"); axes[1].set_title("Donor-level myeloid"); axes[1].legend(frameon=False)

frac_hc = [(d, float((counts["S100A8"][hc & (cell_class == "Myeloid") & (donor == d)] > 0).mean())) for d in sorted(set(donor[hc & (cell_class == "Myeloid")]))]
frac_uc = [(d, float((counts["S100A8"][uc & (cell_class == "Myeloid") & (donor == d)] > 0).mean())) for d in sorted(set(donor[uc & (cell_class == "Myeloid")]))]
for x, vals, color in [(1, frac_hc, "#4E79A7"), (2, frac_uc, "#E15759")]:
    y = [q for _, q in vals]
    axes[2].scatter(np.full(len(y), x), y, c=color, s=40, alpha=0.85)
axes[2].set_xlim(0.5, 2.5); axes[2].set_xticks([1, 2]); axes[2].set_xticklabels([f"HC\nn={len(frac_hc)}", f"UC\nn={len(frac_uc)}"])
axes[2].set_ylabel("Fraction S100A8+ myeloid cells"); axes[2].set_title("Donor-level S100A8+ fraction")
save(fig, "Second_Fig5_Myeloid_UC_vs_HC")

# Myeloid subtype resolution using author_cell_type annotations
subtype_rows = []
myeloid_mask = cell_class == "Myeloid"
for grp, mask in [("HC", hc), ("UC", uc), ("UC_inflamed", uc & inflamed)]:
    for st in sorted(set(author_ct[myeloid_mask])):
        m = mask & myeloid_mask & (author_ct == st)
        if m.sum() < 10:
            continue
        subtype_rows.append({"group": grp, "author_cell_type": st, "n_cells": int(m.sum()),
                             "pct_S100A8_positive": round(float((counts["S100A8"][m] > 0).mean() * 100), 2),
                             "mean_S100A8_log1p_CP10K": round(float(v[m].mean()), 4)})
with open(os.path.join(OUT, "Second_myeloid_subtype_summary.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(subtype_rows[0].keys())); w.writeheader(); w.writerows(subtype_rows)

uc_subtypes = sorted([r for r in subtype_rows if r["group"] == "UC" and r["n_cells"] >= 20],
                     key=lambda r: r["pct_S100A8_positive"])
if uc_subtypes:
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    y = np.arange(len(uc_subtypes))
    ax.barh(y, [r["pct_S100A8_positive"] for r in uc_subtypes],
            color=[CLASS_COLORS["Myeloid"] if "macrophage" in r["author_cell_type"] else "#76B7B2" for r in uc_subtypes],
            alpha=0.8)
    ax.set_yticks(y); ax.set_yticklabels([f"{r['author_cell_type']} (n={r['n_cells']})" for r in uc_subtypes], fontsize=7)
    ax.set_xlabel("S100A8+ cells (%)"); ax.set_title("Second cohort: S100A8+ myeloid subtypes in UC")
    fig.tight_layout()
    save(fig, "Second_Fig6_Myeloid_subtypes")

# Statistics
stats_rows = []
def add_row(comparison, level, n1, n0, mean1, mean0, pct1, pct0, auc, p):
    stats_rows.append({"comparison": comparison, "level": level,
                       "n_group1": int(n1), "n_group0": int(n0),
                       "mean_group1": round(float(mean1), 4), "mean_group0": round(float(mean0), 4),
                       "pct_pos_group1": round(float(pct1) * 100, 2),
                       "pct_pos_group0": round(float(pct0) * 100, 2),
                       "auc_group1_over_group0": fmt_auc(auc), "p_mannwhitney": fmt_p(p)})

# Localization within UC
pos = v[m_uc]
for cls in ["Epithelial", "T/NK/ILC", "B/Plasma", "Stromal", "Endothelial", "Mast"]:
    neg_mask = uc & (cell_class == cls)
    neg = v[neg_mask]
    if len(neg) < 5:
        continue
    add_row(f"UC myeloid vs {cls}", "cell", len(pos), len(neg), pos.mean(), neg.mean(),
            (counts["S100A8"][m_uc] > 0).mean(), (counts["S100A8"][neg_mask] > 0).mean(),
            auc_score(pos, neg), mw_p(pos, neg))

add_row("UC vs HC myeloid", "cell", len(pos), len(v[m_hc]), pos.mean(), v[m_hc].mean(),
        (counts["S100A8"][m_uc] > 0).mean(), (counts["S100A8"][m_hc] > 0).mean(),
        auc_score(pos, v[m_hc]), mw_p(pos, v[m_hc]))

add_row("UC inflamed vs HC myeloid", "cell", len(v[m_inf]), len(v[m_hc]), v[m_inf].mean(), v[m_hc].mean(),
        (counts["S100A8"][m_inf] > 0).mean(), (counts["S100A8"][m_hc] > 0).mean(),
        auc_score(v[m_inf], v[m_hc]), mw_p(v[m_inf], v[m_hc]))

m_noninf = m_uc & (~inflamed)
add_row("UC inflamed vs non-inflamed myeloid", "cell", len(v[m_inf]), len(v[m_noninf]), v[m_inf].mean(), v[m_noninf].mean(),
        (counts["S100A8"][m_inf] > 0).mean(), (counts["S100A8"][m_noninf] > 0).mean(),
        auc_score(v[m_inf], v[m_noninf]), mw_p(v[m_inf], v[m_noninf]))

m_inflam_mac = uc & myeloid_mask & (author_ct == "macrophage_inflammatory_MMP9+")
m_other_myeloid = uc & myeloid_mask & (author_ct != "macrophage_inflammatory_MMP9+")
if m_inflam_mac.sum() >= 5:
    add_row("UC inflammatory MMP9+ macrophages vs other myeloid", "cell",
            len(v[m_inflam_mac]), len(v[m_other_myeloid]), v[m_inflam_mac].mean(), v[m_other_myeloid].mean(),
            (counts["S100A8"][m_inflam_mac] > 0).mean(), (counts["S100A8"][m_other_myeloid] > 0).mean(),
            auc_score(v[m_inflam_mac], v[m_other_myeloid]), mw_p(v[m_inflam_mac], v[m_other_myeloid]))

m_ida_uc = uc & myeloid_mask & (author_ct == "macrophage_IDA_NRG1+_AREG+")
m_ida_hc = hc & myeloid_mask & (author_ct == "macrophage_IDA_NRG1+_AREG+")
if m_ida_uc.sum() >= 5 and m_ida_hc.sum() >= 5:
    add_row("UC vs HC IDA_NRG1+_AREG+ macrophages", "cell",
            len(v[m_ida_uc]), len(v[m_ida_hc]), v[m_ida_uc].mean(), v[m_ida_hc].mean(),
            (counts["S100A8"][m_ida_uc] > 0).mean(), (counts["S100A8"][m_ida_hc] > 0).mean(),
            auc_score(v[m_ida_uc], v[m_ida_hc]), mw_p(v[m_ida_uc], v[m_ida_hc]))
    add_row("UC IDA_NRG1+_AREG+ macrophages vs other myeloid", "cell",
            len(v[m_ida_uc]), len(v[m_other_myeloid]), v[m_ida_uc].mean(), v[m_other_myeloid].mean(),
            (counts["S100A8"][m_ida_uc] > 0).mean(), (counts["S100A8"][m_other_myeloid] > 0).mean(),
            auc_score(v[m_ida_uc], v[m_other_myeloid]), mw_p(v[m_ida_uc], v[m_other_myeloid]))

pb1 = np.array([x[1] for x in pb_uc]); pb0 = np.array([x[1] for x in pb_hc])
add_row("UC vs HC myeloid", "donor", len(pb1), len(pb0), pb1.mean(), pb0.mean(), 1.0, 1.0,
        auc_score(pb1, pb0), mw_p(pb1, pb0))

f1 = np.array([x[1] for x in frac_uc]); f0 = np.array([x[1] for x in frac_hc])
add_row("UC vs HC myeloid S100A8+ fraction", "donor", len(f1), len(f0), f1.mean(), f0.mean(), 1.0, 1.0,
        auc_score(f1, f0), mw_p(f1, f0))

with open(os.path.join(OUT, "Second_statistics.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(stats_rows[0].keys())); w.writeheader(); w.writerows(stats_rows)

summary_rows = []
for cls in CLASS_ORDER:
    for grp, mask in [("HC", hc), ("UC", uc)]:
        m = mask & (cell_class == cls)
        if m.sum() == 0:
            continue
        summary_rows.append({"cell_class": cls, "group": grp, "n_cells": int(m.sum()),
                             "pct_S100A8_positive": round(float((counts["S100A8"][m] > 0).mean() * 100), 2),
                             "mean_S100A8_log1p_CP10K": round(float(v[m].mean()), 4)})
with open(os.path.join(OUT, "Second_expression_summary.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys())); w.writeheader(); w.writerows(summary_rows)

with open(os.path.join(OUT, "Second_donor_pseudobulk.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["group", "donor", "pseudobulk_log1p_CP10K", "S100A8_positive_fraction"])
    for grp, vals, fracs in [("HC", pb_hc, frac_hc), ("UC", pb_uc, frac_uc)]:
        fmap = dict(fracs)
        for d, y in vals:
            w.writerow([grp, d, round(y, 4), round(fmap.get(d, float("nan")), 4)])

meta = {
    "dataset_title": "single-cell RNA sequencing of healthy control, ulcerative colitis, and PSC-UC colonic mucosa",
    "collection_id": "75e35754-bd21-4562-a4f8-39eaa4dfce36",
    "dataset_id": "56bbabcb-3968-4206-8e0b-4a7d6bda5195",
    "doi": "10.1038/s41467-026-75231-1",
    "portal": "CZ CELLxGENE Discover",
    "n_cells_total": int(n_cells), "n_genes_total": int(n_genes), "nnz_total": int(nnz),
    "n_cells_analysis": int(analysis_mask.sum()),
    "disease_counts": {k: int((disease == k).sum()) for k in ["normal", "ulcerative colitis", "primary sclerosing cholangitis"]},
    "donor_counts": {k: int((donor == k).sum()) for k in sorted(set(donor))},
    "h5ad_sha256": sha256(H5AD),
    "code_sha256": sha256(os.path.abspath(__file__)),
    "normalization": "log1p(counts / cell total counts * 1e4)",
    "stats": "two-sided Mann-Whitney U; AUC by rank formulation; donor pseudobulk requires >=20 cells",
    "python": platform.python_version(), "numpy": np.__version__,
    "h5py": h5py.__version__, "scipy": __import__("scipy").__version__,
    "run_time": datetime.datetime.now().isoformat(),
    "note": "PSC samples were used only for UMAP context in the full dataset but excluded from UC-vs-HC statistics; cell classes were mapped from CELLxGENE cell_type ontology labels.",
}
with open(os.path.join(OUT, "Second_run_metadata.json"), "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2, ensure_ascii=False)

print("DONE", OUT, flush=True)
