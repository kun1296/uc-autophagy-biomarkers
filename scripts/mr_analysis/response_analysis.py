"""
Anti-TNF (infliximab) treatment-response analysis for five hub genes on a REAL
independent cohort: GSE16879 / E-GEOD-16879 (Arijs et al., PLoS ONE 2009).
24 UC colon biopsies BEFORE first infliximab infusion: 8 responders (R),
16 non-responders (NR). Data: EBI BioStudies GCOS-normalized per-sample tables;
probe->gene mapping from Bioconductor hgu133plus2.db (Entrez via MyGene).
Only numpy + scipy + matplotlib required.

Outputs in figures/: Fig1 ROC, Fig2 expression R vs NR, Fig3 score distribution,
Fig4 heatmap, response_results.csv, run_metadata.json.

NOTE: n=24 in-cohort estimate, hypothesis-generating, NOT a validated predictor.
"""
import os, json, csv, hashlib, datetime, platform
import numpy as np
from scipy import stats, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
HUB = ["S100A8", "USP30", "CHMP4B", "SNX30", "BAG3"]

# ---------- load matrix ----------
meta = json.load(open(os.path.join(HERE, "data", "matrix_meta.json")))
cols = meta["samples"]                       # e.g. GSM364633_R
y = np.array([1 if c.endswith("_R") else 0 for c in cols])  # 1 = responder
labels = [c.split("_")[0] for c in cols]
mat_file = os.path.join(HERE, "data", "expression_matrix.tsv")
with open(mat_file, encoding="utf-8") as fh:
    header = fh.readline().rstrip("\n").split("\t")
    probes = []
    vals = []
    for line in fh:
        p = line.rstrip("\n").split("\t")
        probes.append(p[0])
        vals.append([float(x) for x in p[1:]])
vals = np.array(vals, dtype=float)           # 54675 x 24
probe_idx = {p: i for i, p in enumerate(probes)}
print("matrix:", vals.shape, "| responders:", int(y.sum()), "non-responders:", int((1-y).sum()))

# ---------- probe -> gene (via Entrez -> hgu133plus2.db probes) ----------
db = os.path.join(HERE, "data", "annot", "hgu133plus2.db", "inst", "extdata", "hgu133plus2.sqlite")
entrez = json.load(open(os.path.join(HERE, "data", "hub_entrez.json")))["entrez"]
import sqlite3
conn = sqlite3.connect(db)
gene_probes = {}
for g in HUB:
    eid = entrez[g]
    rows = [r[0] for r in conn.execute("select probe_id from probes where gene_id=?", (eid,))]
    rows = [p for p in rows if p in probe_idx]
    gene_probes[g] = rows
    print(f"  {g} (Entrez {eid}): {len(rows)} probes on array -> {rows}")
conn.close()

# ---------- gene-level expression: median of probes, log2 transform ----------
# For each gene take the probe with the highest mean expression across samples
# (common practice when a gene has multiple probes), then log2(x+1).
gene_expr = {}
for g in HUB:
    ps = gene_probes[g]
    if not ps:
        continue
    sub = vals[[probe_idx[p] for p in ps], :]
    means = sub.mean(axis=1)
    best = int(np.argmax(means))
    gene_expr[g] = np.log2(sub[best, :] + 1)
used = [g for g in HUB if g in gene_expr]
print("genes with expression:", used)

# ---------- helpers: AUC (Mann-Whitney), ROC ----------
def auc_score(score, y):
    pos = score[y == 1]; neg = score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))

def roc_curve(score, y):
    thr = np.unique(score)[::-1]
    tpr = []; fpr = []
    npos = int(y.sum()); nneg = int((1-y).sum())
    for t in thr:
        pred = score >= t
        tpr.append(pred[y == 1].mean() if npos else 0)
        fpr.append(pred[y == 0].mean() if nneg else 0)
    return np.array([0] + list(fpr) + [1]), np.array([0] + list(tpr) + [1])

# ---------- per-gene stats ----------
rows = []
aucs = {}
for g in used:
    s = gene_expr[g]
    auc = auc_score(s, y)
    aucs[g] = auc
    r = gene_expr[g][y == 1]; nr = gene_expr[g][y == 0]
    p = float(stats.mannwhitneyu(r, nr, alternative="two-sided").pvalue)
    rows.append({"gene": g, "n_probes": len(gene_probes[g]), "n_R": len(r), "n_NR": len(nr),
                 "mean_log2_R": round(float(r.mean()), 3), "mean_log2_NR": round(float(nr.mean()), 3),
                 "log2FC_R_vs_NR": round(float(r.mean() - nr.mean()), 3),
                 "AUC": round(auc, 3), "p_MannWhitney": p})
    print(f"  {g}: AUC={auc:.3f} log2FC={r.mean()-nr.mean():+.3f} p={p:.4g}")

# ---------- combined signature (LOOCV logistic regression) ----------
X = np.column_stack([gene_expr[g] for g in used])
Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)

def fit_logistic(X, y, lam=1.0):
    n, d = X.shape
    Xb = np.column_stack([np.ones(n), X])
    def nll(w):
        z = Xb @ w
        ll = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * lam * np.sum(w[1:]**2)
        return ll
    def grad(w):
        z = Xb @ w
        pr = 1/(1+np.exp(-z))
        g = Xb.T @ (pr - y); g[1:] += lam * w[1:]
        return g
    w0 = np.zeros(d+1)
    res = optimize.minimize(nll, w0, jac=grad, method="L-BFGS-B")
    return res.x

def predict(X, w):
    return 1/(1+np.exp(-(np.column_stack([np.ones(len(X)), X]) @ w)))

# full-fit score
w_full = fit_logistic(Xz, y)
score_full = predict(Xz, w_full)
auc_full = auc_score(score_full, y)
# LOOCV score
loo = np.zeros(len(y))
for i in range(len(y)):
    m = np.ones(len(y), bool); m[i] = False
    w = fit_logistic(Xz[m], y[m])
    loo[i] = predict(Xz[i:i+1], w)[0]
auc_loo = auc_score(loo, y)
print(f"  combined signature: AUC(full)={auc_full:.3f}  AUC(LOOCV)={auc_loo:.3f}")

# =========================================================
# plotting
# =========================================================
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],
    "font.size":9,"axes.titlesize":10,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,
    "legend.fontsize":8,"figure.dpi":150,"savefig.dpi":300,"pdf.fonttype":42,
    "axes.linewidth":0.8,"axes.spines.top":False,"axes.spines.right":False})
CLR_R = "#C0392B"; CLR_NR = "#2C3E50"

def save(fig, name):
    fig.savefig(os.path.join(FIG, name+".png"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(FIG, name+".pdf"), bbox_inches="tight")
    plt.close(fig); print("  saved", name)

# Fig1 ROC
fig, ax = plt.subplots(figsize=(5,5))
colors = plt.cm.tab10(np.linspace(0,1,len(used)))
for g, c in zip(used, colors):
    fpr, tpr = roc_curve(gene_expr[g], y)
    ax.plot(fpr, tpr, lw=1.6, color=c, label=f"{g} (AUC={aucs[g]:.2f})")
fpr, tpr = roc_curve(loo, y)
ax.plot(fpr, tpr, lw=2.6, color="black", ls="--", label=f"5-gene signature (LOOCV AUC={auc_loo:.2f})")
ax.plot([0,1],[0,1],"k:",lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("Anti-TNF response prediction (GSE16879, n=24)")
ax.legend(loc="lower right", fontsize=7.5)
save(fig, "Fig1_ROC_hub_genes")

# Fig2 expression R vs NR
fig, axes = plt.subplots(1, len(used), figsize=(2.0*len(used), 3.6), sharey=True)
if len(used)==1: axes=[axes]
for ax, g in zip(axes, used):
    r = gene_expr[g][y==1]; nr = gene_expr[g][y==0]
    ax.boxplot([nr, r], positions=[1,2], widths=0.6,
               boxprops=dict(color=CLR_NR), medianprops=dict(color="black"), showfliers=False)
    ax.scatter(np.ones(len(nr))*1 + np.random.default_rng(1).normal(0,.05,len(nr)), nr,
               s=8, color=CLR_NR, alpha=.6, zorder=3)
    ax.scatter(np.ones(len(r))*2 + np.random.default_rng(2).normal(0,.05,len(r)), r,
               s=8, color=CLR_R, alpha=.7, zorder=3)
    ax.set_xticks([1,2]); ax.set_xticklabels(["NR","R"])
    ax.set_title(g)
axes[0].set_ylabel("log2(expr+1)")
fig.suptitle("Hub-gene expression before infliximab: responders vs non-responders", y=1.02, fontsize=10)
save(fig, "Fig2_Expression_R_vs_NR")

# Fig3 score distribution
fig, ax = plt.subplots(figsize=(5.5,3.8))
ax.scatter(np.arange(len(loo))[y==0], loo[y==0], color=CLR_NR, s=28, label="Non-responder", alpha=.85)
ax.scatter(np.arange(len(loo))[y==1], loo[y==1], color=CLR_R, s=28, label="Responder", alpha=.9)
thr = 0.5
ax.axhline(thr, ls="--", lw=1, color="gray")
ax.set_xlabel("Samples"); ax.set_ylabel("LOOCV signature score")
ax.set_title(f"5-gene signature separates R from NR (LOOCV AUC={auc_loo:.2f})")
ax.legend(loc="upper right")
save(fig, "Fig3_ScoreDistribution")

# Fig4 heatmap
order = np.argsort(loo)
Z = Xz[order, :]
fig, ax = plt.subplots(figsize=(8,4.6))
im = ax.imshow(Z.T, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
ax.set_yticks(range(len(used))); ax.set_yticklabels(used)
ax.set_xticks(range(len(order))); ax.set_xticklabels([labels[i] for i in order], rotation=90, fontsize=6)
ax.set_xlabel("Samples (ordered by signature score)")
cbar = fig.colorbar(im, ax=ax, fraction=.03, pad=.02); cbar.set_label("z-score")
ax.set_title("Hub-gene expression across UC pretreatment samples")
save(fig, "Fig4_Heatmap")

# ---------- results ----------
with open(os.path.join(FIG,"response_results.csv"),"w",newline="",encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    fh.write("\n")
    fh.write(f"combined_signature_LOOCV_AUC,{auc_loo:.4f}\n")
    fh.write(f"combined_signature_full_AUC,{auc_full:.4f}\n")

h = hashlib.sha256()
with open(mat_file,"rb") as fh:
    for ch in iter(lambda: fh.read(1<<20), b""): h.update(ch)
md = {
 "dataset":"GSE16879 / E-GEOD-16879 (Arijs et al., PLoS ONE 2009, PMID 19956723)",
 "portal":"EBI BioStudies ArrayExpress",
 "cohort":"UC colon mucosa, BEFORE first infliximab infusion",
 "n_samples":len(y), "n_responders":int(y.sum()), "n_nonresponders":int((1-y).sum()),
 "platform":"Affymetrix HG-U133 Plus 2.0 (A-AFFY-44 / GPL570)",
 "probe_mapping":"Bioconductor hgu133plus2.db 3.13.0; Entrez IDs from MyGene",
 "gene_level":"highest-mean-expression probe per gene, log2(x+1)",
 "expression_matrix_sha256":h.hexdigest(),
 "normalization":"GCOS-normalized signal (as provided by ArrayExpress per-sample tables)",
 "statistics":"Mann-Whitney U for single genes; regularized logistic regression with LOOCV for signature",
 "per_gene_AUC":aucs, "signature_LOOCV_AUC":round(auc_loo,4), "signature_full_AUC":round(auc_full,4),
 "python":platform.python_version(), "numpy":np.__version__,
 "warning":"n=24 in-cohort estimate; exploratory/hypothesis-generating only, not a validated clinical predictor.",
 "run_time":datetime.datetime.now().isoformat()
}
json.dump(md, open(os.path.join(FIG,"run_metadata.json"),"w"), indent=2, ensure_ascii=False)
print("DONE")
