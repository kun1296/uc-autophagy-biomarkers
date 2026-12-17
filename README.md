# Reproducibility package: Autophagy-related diagnostic biomarkers in ulcerative colitis

Analysis scripts, gene sets, metadata and result tables supporting the manuscript
"Screening and validation of autophagy-related diagnostic biomarkers in ulcerative
colitis via integrated bioinformatics and machine learning".

All analyses are reanalyses of publicly available datasets. No new patient samples
or wet-lab experiments were generated.

## Repository contents

```
scripts/sc_analysis/
  analyze_hub_genes.py               # Hub-gene localization in the first scRNA-seq cohort (Fig. 9)
  statistics.py                      # UC vs HC myeloid differential statistics
  autophagy_score.py                 # GO:0006914 autophagy scoring, AUCell + module score (Fig. 11)
  validate_second_cohort_cellxgene.py# S100A8 replication in the second cohort (Fig. 10)
  fix_fig5.py, probe_structure.py    # Figure and h5ad helpers
scripts/mr_analysis/
  build_matrix.py                    # GSE16879 probe-level expression matrix
  response_analysis.py               # Anti-TNF response, AUC / Mann-Whitney / LOOCV (Fig. 12)
data/
  autophagy_geneset.json             # 526 experimental-backed GO:0006914 genes (QuickGO)
  hgu133plus2.sqlite                 # GPL570 probe-to-gene annotation (Bioconductor hgu133plus2.db)
metadata/                            # Run provenance: parameters, checksums, data sources
results_tables/                      # Numerical results behind all figures and tables
```

## Environment

- Python 3.13; numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, h5py 3.16.0, Pillow 13.0.0
- Install: `pip install -r requirements.txt`

## External data (not redistributed; download from the original repositories)

Scripts expect the following large files under `data/`. They are NOT included here
because the sources provide them directly and redistribution is unnecessary.

1. First scRNA-seq cohort (`data/ibd_uc.h5ad`): CZ CELLxGENE Discover,
   collection `7c7bd6c2-925b-4034-baab-620ef1b760e1`,
   dataset `9bfecd44-e6b5-4072-9b64-cb7f0a117f88`
   (underlying GSE214695 / GSE235236 / GSE234713; Garrido-Trigo et al., Nat Commun 2023).
   URL: https://datasets.cellxgene.cziscience.com/9bfecd44-e6b5-4072-9b64-cb7f0a117f88.h5ad

2. Second scRNA-seq cohort (`data/colon_hc_uc_psc_uc.h5ad`): CZ CELLxGENE Discover,
   collection `75e35754-bd21-4562-a4f8-39eaa4dfce36`,
   dataset `56bbabcb-3968-4206-8e0b-4a7d6bda5195`
   (Tearle et al., Nat Commun 2026, doi:10.1038/s41467-026-75231-1).
   URL: https://datasets.cellxgene.cziscience.com/56bbabcb-3968-4206-8e0b-4a7d6bda5195.h5ad

3. Anti-TNF cohort: GEO GSE16879 (Arijs et al., Gut 2009; PLoS One 2009),
   sample tables from ArrayExpress/EBI.

Exact input SHA256 checksums, cell counts, normalization and parameters are recorded
in `metadata/`.

## Running

Scripts are standalone and read inputs relative to their own location. Place the
downloaded h5ad files in `data/`, then run for example:

```
python scripts/sc_analysis/analyze_hub_genes.py
python scripts/sc_analysis/autophagy_score.py
python scripts/sc_analysis/validate_second_cohort_cellxgene.py
python scripts/mr_analysis/build_matrix.py
python scripts/mr_analysis/response_analysis.py
```

Figures and numerical outputs are written to `figures/` directories next to each
script. See the manuscript for figure captions and interpretation.

## Notes on interpretation

Single-cell and treatment-response results are computational reanalyses of public
data. They support cell-type localization and inflammation/cell-state-associated findings but do
not establish protein abundance, autophagic flux, or clinical prediction. See the
Discussion/Limitations section of the manuscript.

## License

MIT (code); gene set and metadata are provided as-is for academic reproducibility.
