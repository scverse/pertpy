# Pooled CRISPR screens

The order is fixed: assign guides, compute the perturbation signature, then classify (`Mixscape`) or score (`Mixscale`) the cells.
Each step reads what the previous one wrote.

## Guide assignment

`pt.pp.GuideAssignment` works on a cells x guides AnnData of raw guide UMI counts, not on gene expression.

```python
import pertpy as pt

ga = pt.pp.GuideAssignment()
ga.assign_by_threshold(gdo, assignment_threshold=5)  # binary matrix in gdo.layers["assigned_guides"]
ga.assign_to_max_guide(gdo, assignment_threshold=5)  # gdo.obs["assigned_guide"]
ga.assign_mixture_model(gdo, assigned_guides_key="assigned_guide_mixture")
```

- `assign_by_threshold` keeps every guide at or above the threshold, so a cell can carry several, and writes no `obs` column.
- `assign_to_max_guide` keeps the most abundant guide and labels cells below the threshold `"Negative"`.
- `assign_mixture_model` fits a Poisson-Gaussian mixture per guide and needs `pertpy[jax]`.
  It labels cells without a guide `"negative"` (lower case) and joins several guides with `+`.
  Its fit is stored in `gdo.var` (`poisson_rate`, `gaussian_mean`, `gaussian_std`, `threshold`), which is `NaN` for guides that could not be fitted.
- The max guide and the mixture model both write `obs["assigned_guide"]` by default, so set `obs_key` or `assigned_guides_key` to keep both.
- Give the mixture model raw counts.
  It runs on log-transformed counts too, but assigns differently.
- Compare at least two strategies and report the unassigned and multi-guide fractions.
- `ga.plot_heatmap(gdo)` shows the guide counts per cell.

## Perturbation signature

```python
import scanpy as sc

sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, subset=True)

ms = pt.tl.Mixscape()
ms.perturbation_signature(adata, pert_key="perturbation", control="NT", split_by="replicate")
```

- The input must be log-normalized and unscaled.
  Raw counts overflow inside the signature and surface later as `ValueError: Input contains NaN`.
- The signature is written to `adata.layers["X_pert"]`: the difference between each cell and the mean of its nearest control cells.
- `pert_key` only has to separate control cells from the rest here.
- Set `split_by` to the biological replicate so that control neighbors come from the same replicate.

## Mixscape: perturbed or not

```python
ms.mixscape(adata, pert_key="gene_target", control="NT", layer="X_pert")
ms.lda(adata, pert_key="gene_target", control="NT")
```

- `pert_key` is now the column naming the targeted gene of each cell, with the control label for non-targeting cells.
- `mixscape` writes `obs["mixscape_class"]` (`"<gene> KO"`, `"<gene> NP"` or the control label), `obs["mixscape_class_global"]` (`KO`, `NP` or the control label) and `obs["mixscape_class_p_ko"]`, the posterior probability of being perturbed.
- `NP` cells carry the guide but show no perturbation, so drop them before differential expression.
- The labels follow `perturbation_type` (default `"KO"`) and `non_perturbed_label` (default `"NP"`).
- `lda` requires `mixscape` and writes `adata.uns["mixscape_lda"]`.
- In `mixscape`, `layer` is the signature that gets scored, while marker genes are tested on `adata.X` (`de_layer`).
  In `lda` and `ms.plot_heatmap`, `layer` is the matrix of that test, so leave it unset instead of passing `"X_pert"`.
- Plots: `ms.plot_perturbscore(adata, pert_key="gene_target", target_gene="IFNGR2")`, `ms.plot_violin`, `ms.plot_heatmap`, `ms.plot_lda(adata, control="NT")`.
  `ms.plot_barplot` takes the column of guide names as `guide_rna_column` and expects names of the form `<gene>g<number>`.

## Mixscale: how strongly

```python
msc = pt.tl.Mixscale()
msc.mixscale(adata, pert_key="gene_target", control="NT", layer="X_pert")
```

- It needs the same signature and writes a continuous `obs["mixscale_score"]`, which is 0 for control cells.
- Prefer it for CRISPRi, CRISPRa and other graded perturbations, where a binary call discards information.
- `Mixscale` has `perturbation_signature` too, so it does not depend on a `Mixscape` instance.

## The example dataset

`pt.dt.papalexi_2021()` returns a MuData with the modalities `rna`, `adt`, `hto` and `gdo`.
The guide counts in `gdo` are offset by one, so subtract 1 before assigning guides.
