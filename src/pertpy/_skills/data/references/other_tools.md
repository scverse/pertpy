# Augur, DIALOGUE, enrichment, CINEMA-OT and scGen

## Augur: which cell types respond

```python
import pertpy as pt

ag = pt.tl.Augur("random_forest_classifier")
loaded = ag.load(adata, label_col="condition", cell_type_col="cell_type")
adata_out, results = ag.predict(loaded, subsample_size=20, n_threads=4)
ranking = results["summary_metrics"].loc["mean_augur_score"].sort_values(ascending=False)
```

- `load` returns a new AnnData whose columns are renamed to `label` and `cell_type`, plus the encoded target `y_`.
  Pass that object to `predict`, not the original.
- With more than two conditions, choose the pair with `condition_label` and `treatment_label` in `load`.
- `predict` returns the AnnData with a per-cell `obs["augur_score"]` and a dict with `summary_metrics` (metrics x cell types), `feature_importances` and `full_results`.
- The Augur score is a cross-validated AUC, so 0.5 means the conditions cannot be told apart in that cell type.
- A cell type needs `subsample_size` cells per condition, otherwise it is left out.
- Augur's authors recommend raw counts, and `load` warns when the input does not look like counts.
- Runs are seeded by default, so repeated runs agree.
- To compare two experiments, run both again with `augur_mode="permute"` and pass all four results to `predict_differential_prioritization`.
- Plots: `ag.plot_lollipop(results)`, `ag.plot_important_features(results)`, `ag.plot_scatterplot(results, other_results)`.

## DIALOGUE: programs shared across cell types

```python
import scanpy as sc

sc.pp.pca(adata)
dl = pt.tl.Dialogue(celltype_key="cell_type", sample_key="sample", cell_quality_key="log_counts", n_programs=3)
dl.fit_programs(adata)
dl.test_celltype_pairs(adata)
dl.refine_scores(adata)
association = dl.test_phenotype_association(adata, condition_key="condition")
genes = dl.get_program_genes(adata, program="MCP1", celltype="T cells")
```

- The three steps run in this order and write into `adata`.
- `cell_quality_key` names a per-cell quality covariate in `obs`, typically the log of the total counts, and defaults to `"cellQ"`.
- The feature space is `obsm["X_pca"]` by default, so run a PCA first.
- Every cell type needs at least two samples with `min_cells_per_sample` (default 15) cells.
  Remove rarer cell types beforehand, otherwise `fit_programs` raises `ValueError`.
- Programs are called `MCP1`, `MCP2`, ... in arguments and results, while the per-cell scores are zero-based: `obs["mcp_0"]`, `obs["mcp_1"]`, ... and `obsm["X_dialogue"]`.
- `test_phenotype_association` returns a DataFrame of cell types (plus `All`) by programs.
- `get_program_genes` returns `{"up": [...], "down": [...]}`.
- Plots: `dl.plot_split_violins(adata, condition_key="condition", program="MCP1")`, `dl.plot_pairplot(adata, color="condition", program="MCP1")`.

## Enrichment

```python
enr = pt.tl.Enrichment()
enr.score(adata, targets={"interferon": ["ISG15", "IFIT1", "MX1"], "cytotoxic": ["GNLY", "NKG7"]})
scores = adata.uns["pertpy_enrichment_score"]
names = adata.uns["pertpy_enrichment_variables"]
```

- `targets` maps a gene set name to its genes.
  Without `targets`, `score` uses drug targets and needs `pt.md.Drug().annotate(adata)` first.
- `score` stores a cells x gene sets array in `uns`, not in `obs` or `obsm`.
- `hypergeometric(adata, targets=targets)` and `gsea(adata, targets=targets)` test the marker genes of each group and need `sc.tl.rank_genes_groups` first.
  Both return a dict with one DataFrame per group.
- `gsea` starts worker processes, so in a script keep the analysis under `if __name__ == "__main__":`.
- `signature_reversal(ps_adata, up_genes=up, down_genes=down)` ranks perturbation profiles by how strongly they reverse a signature and writes `obs["signature_reversal_score"]` and `obs["signature_reversal_rank"]`.
  Give it control-relative profiles, for example from `PseudobulkSpace.compute_control_diff`.
- `pt.md.Cytokine().gene_sets("B_cell")` returns cytokine response gene sets that fit `targets`.
- Plots: `enr.plot_dotplot(adata, groupby="cell_type")`, `enr.plot_gsea(adata, enrichment)`.

## CINEMA-OT: treatment effect per cell

```python
cot = pt.tl.Cinemaot()
de = cot.causaleffect(adata, pert_key="condition", control="control", return_matching=True)
```

- CINEMA-OT needs `pertpy[jax]` and `obsm["X_pca"]`.
- `adata.obsm["cf"]` receives the confounder embedding.
- `de` is an AnnData of the treated cells whose `X` is the effect of the treatment on each cell, with `obsm["X_embedding"]` and the matching to control cells in `obsm["ot"]`.
- `causaleffect_weighted` corrects for differential abundance between the conditions and returns `(adata, de)`.
- `synergy(adata, pert_key="condition", base="control", A="a", B="b", AB="a+b")` returns the non-additive part of a combination.

## scGen: predict the response of a held-out cell type

```python
pt.tl.Scgen.setup_anndata(train, batch_key="condition", labels_key="cell_type")
model = pt.tl.Scgen(train)
model.train(max_epochs=100, batch_size=32, early_stopping=True)
pred, delta = model.predict(ctrl_key="control", stim_key="treated", celltype_to_predict="T cells")
```

- scGen needs `pertpy[jax]`.
  The class is `pt.tl.Scgen`.
- `setup_anndata` is a classmethod that must run before the constructor, with the condition as `batch_key`.
- Train on normalized data that excludes the treated cells of the cell type to predict.
- `pred` is an AnnData of predicted cells whose `obs` is copied from the control cells, so set its condition label yourself.
  `delta` is the shift vector in latent space.
- `model.batch_removal()` returns a corrected AnnData with `obsm["latent"]` and `obsm["corrected_latent"]`.
- `model.save("dir")` and `pt.tl.Scgen.load("dir", adata=train)` store and restore a model.
  `load` needs `adata` unless the model was saved with `save_anndata=True`.
- Report predictions next to simple baselines such as the mean shift of the other cell types.
