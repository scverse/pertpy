# Differential abundance and composition

Proportions are compositional: when one cell type expands, the fractions of all others shrink.
Never test pooled cell counts with Fisher or chi-square tests, which treat cells as replicates.
Both tools below need a column that identifies the biological sample and several samples per condition.

- Use `pt.tl.Sccoda` when cells have reliable cell type labels and the question is which cell types change.
- Use `pt.tl.Milo` when the change may sit inside or between clusters, since it tests neighbourhoods of a kNN graph.
- Use `pt.tl.Tasccoda` when the cell types form a hierarchy.

## Milo

```python
import pertpy as pt
import scanpy as sc

milo = pt.tl.Milo()
mdata = milo.load(adata)
sc.pp.neighbors(mdata["rna"], use="obsm.X_pca", n_neighbors=50)
milo.make_nhoods(mdata["rna"], prop=0.1)
mdata = milo.count_nhoods(mdata, sample_col="sample")
milo.da_nhoods(mdata, design="~batch + condition")
results = mdata["milo"].var
```

- `load` returns a MuData whose `rna` modality is `adata` itself.
  Steps on cells take `mdata["rna"]`, steps on neighbourhoods take `mdata`.
- Build the graph on a batch-corrected representation if batches differ.
  Raise `n_neighbors` when neighbourhoods hold too few cells per sample to be tested.
  Read their sizes from `mdata["rna"].obsm["nhoods"].sum(0)`.
- `count_nhoods` adds the `milo` modality (samples x neighbourhoods).
- `da_nhoods` returns `None` and writes `logFC`, `PValue`, `FDR` and `SpatialFDR` into `mdata["milo"].var`.
  Call neighbourhoods by `SpatialFDR`.
- Design covariates are read from `mdata["rna"].obs` and must be constant within each sample, otherwise the call fails with an `AssertionError`.
- Without `model_contrasts`, the last level of the last design term is tested against that term's first category.
  To choose the reference, make it the first category of that column in `mdata["rna"].obs` with `.cat.reorder_categories`.
- `model_contrasts` refits the design without an intercept.
  Write the difference out, `model_contrasts="conditiontreated-conditioncontrol"` (column name directly followed by the level).
  A lone term such as `"conditiontreated"` is a difference to the reference only if `condition` is not the first design term, otherwise it tests a group mean.
- The default `solver="pydeseq2"` needs `pertpy[de]`, and `solver="edger"` needs R with edgeR and `rpy2`.
  Contrasts that sum several levels need `solver="edger"`.
- A random intercept, `design="~condition + (1 | donor)"`, fits a mixed model and adds `SE`, `tvalue`, `<variable>_variance` and `Converged`.
  Its `logFC` is `NaN` where a group has no cells in a neighbourhood.

Interpretation:

```python
milo.annotate_nhoods(mdata, anno_col="cell_type")  # var["nhood_annotation"], var["nhood_annotation_frac"]
milo.plot_da_beeswarm(mdata, padj_threshold=0.1)
milo.build_nhood_graph(mdata)  # needs mdata["rna"].obsm["X_umap"]
milo.plot_nhood_graph(mdata, padj_threshold=0.1)
```

Treat neighbourhoods with a low `nhood_annotation_frac` as mixed instead of assigning them a cell type.
`milo.de_nhoods` runs differential expression per neighbourhood on raw counts, read from `X` or from `layer`.

## scCODA

```python
sccoda = pt.tl.Sccoda()
mdata = sccoda.load(
    adata,
    type="cell_level",
    generate_sample_level=True,
    cell_type_identifier="cell_type",
    sample_identifier="sample",
    covariate_obs=["condition"],
)
mdata = sccoda.prepare(mdata, modality_key="coda", formula="condition", reference_cell_type="automatic")
sccoda.run_nuts(mdata, modality_key="coda")
sccoda.summary(mdata, modality_key="coda")
credible = sccoda.credible_effects(mdata, modality_key="coda")
effects = sccoda.get_effect_df(mdata, modality_key="coda")
```

- scCODA needs `pertpy[jax]`.
- `load` returns a MuData with `rna` (the cells) and `coda` (samples x cell types counts, covariates in `obs`).
  For a table of counts that is already per sample, pass that AnnData with `type="sample_level"`.
- To model a subset of samples, store it as a new modality, `mdata.mod["coda_sub"] = mdata["coda"][mask].copy()`, and pass `modality_key="coda_sub"` to every call.
- Effects are relative to `reference_cell_type`, which is assumed not to change.
  `"automatic"` picks a cell type with low dispersion that is present in almost all samples.
  Name one yourself when biology suggests a stable population.
- The baseline of a covariate is its first category, or the first level in alphabetical order for a string column.
  Set it with `formula="C(condition, Treatment('control'))"` or by reordering the categories before `load`.
- `run_nuts` writes into the modality and returns `None`.
  Results are in `mdata["coda"].varm["effect_df_<term>"]`, for example `effect_df_condition[T.treated]`, and `varm["intercept_df"]`.
- `credible_effects` returns a boolean Series indexed by covariate and cell type.
  In `get_effect_df`, a `Final Parameter` of 0 means not credible, and `log2-fold change` is the expected change in abundance.
- The default expected FDR is 0.05.
  `sccoda.set_fdr(mdata, est_fdr=0.2)` loosens it without sampling again.
- `run_nuts` is seeded by default, so repeated runs agree; pass `rng` to choose the seed.
- Plots: `sccoda.plot_boxplots(mdata, feature_name="condition")`, `sccoda.plot_stacked_barplot(mdata, feature_name="condition")`, `sccoda.plot_effects_barplot(mdata)`.

## tascCODA

`pt.tl.Tasccoda` needs `pertpy[tcoda]` and shares the scCODA interface, with a tree over the cell types.
Pass the columns that define the hierarchy from coarse to fine to `load` (`levels_orig` for cells, `levels_agg` for per-sample counts whose `var` holds the levels) and the tree key to `prepare(tree_key="tree", pen_args={"phi": 0})`.
`get_node_df` returns the effects on the nodes of the tree.
The tree plots (`plot_draw_tree`, `plot_draw_effects`) use Qt, so set `QT_QPA_PLATFORM=offscreen` on a machine without a display.
