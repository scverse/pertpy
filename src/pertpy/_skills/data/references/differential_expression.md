# Differential expression

Use this to find the genes that change between conditions or perturbations.
With biological replicates, sum raw counts per sample into pseudobulks and fit `pt.tl.PyDESeq2` or `pt.tl.EdgeR`.
The tests on single cells (`pt.tl.WilcoxonTest`, `pt.tl.TTest`, `pt.tl.PermutationTest`) count every cell as a replicate, so use their p-values for ranking only.

## Pseudobulk

```python
import pertpy as pt
import scanpy as sc

adata.layers["counts"] = adata.X.copy()  # raw integer counts, before any normalization
pdata = pt.tl.PseudobulkSpace().compute(
    adata, target_col="sample", groups_col="cell_type", layer_key="counts", mode="sum"
)
```

- `compute` groups by at most two columns.
  If one sample holds several conditions, first build a column that combines sample and condition and pass it as `target_col`.
- `obs` columns that are constant within a pseudobulk (condition, donor, sex) are carried over, next to `n_obs_aggregated`, the number of cells that were summed.
- `target_col` defaults to `"perturbation"` and `mode` to `"sum"`.
- Drop pseudobulks made of few cells, for example `n_obs_aggregated < 10`, and test one cell type at a time.

## Fit and test

```python
sub = pdata[pdata.obs["cell_type"] == "T cells"].copy()
sc.pp.filter_genes(sub, min_counts=10)

model = pt.tl.PyDESeq2(sub, design="~donor + condition")
model.fit()
res = model.test_contrasts(model.contrast(column="condition", baseline="control", group_to_compare="treated"))
```

- `PyDESeq2` and `EdgeR` need raw counts and raise `ValueError: Matrix must be a count matrix` otherwise.
  Pass `layer=` when the counts are not in `X`.
- Put pairing and batch covariates into the design, as `donor` above.
- `res` is a DataFrame sorted by p-value with the columns `variable` (the gene), `log_fc`, `p_value`, `adj_p_value` and `contrast`, plus solver columns such as `baseMean` and `stat`.
- `log_fc` is `group_to_compare` over `baseline`, so a positive value means higher in `group_to_compare`.
- `EdgeR` has the same interface and needs R with edgeR and `rpy2`.
- `mask=` takes the name of a boolean `var` column and restricts the model to those genes.

`compare_groups` is a classmethod that fits `~column`, plus `paired_by` if given, and tests every listed group against the baseline:

```python
res = pt.tl.PyDESeq2.compare_groups(
    sub, column="condition", baseline="control", groups_to_compare=["drug_a", "drug_b"], paired_by="donor"
)
```

The `contrast` column then names the group of each row.

## Contrasts beyond two groups

`cond` returns the coefficient vector of one group, with every variable you leave out held at its reference level.
Subtract such vectors to build any contrast, and pass a dict to test several at once.

```python
model = pt.tl.PyDESeq2(sub, design="~condition * sex")
model.fit()
interaction = (model.cond(condition="treated", sex="f") - model.cond(condition="control", sex="f")) - (
    model.cond(condition="treated", sex="m") - model.cond(condition="control", sex="m")
)
res = model.test_contrasts(
    {"interaction": interaction, "treated": model.cond(condition="treated") - model.cond(condition="control")}
)
```

A contrast that needs a term the design lacks comes out as all zeros and raises `ValueError`, so add the interaction to the design.

## Tests on cells

```python
res = pt.tl.WilcoxonTest.compare_groups(adata, column="condition", baseline="control", groups_to_compare="treated")
```

- The result has a `comparison` column (`treated_vs_control`) instead of `contrast`.
- `log_fc` is `log2(mean(group) / mean(baseline))` of the values you pass, so on log1p data it is not a fold change of expression.
- For cells from several donors, `pt.tl.Statsmodels(adata, design="~condition + (1 | donor)")` fits a linear mixed model with a random intercept per donor on log-normalized data.
  Call `fit()` and `test_contrasts` as above.
  Only `Statsmodels` accepts `(1 | variable)`.

## Plots

Every plot takes the result DataFrame.
`model.plot_volcano(res, log2fc_threshold=0)` defaults to `log2fc_threshold=0.75` and `padj_threshold=0.05`.
`plot_multicomparison_fc(res)` compares several contrasts, `plot_paired(pdata, res, groupby="condition", pairedby="donor")` shows paired samples, and `plot_fold_change(res)` and `plot_ma(res)` complete the set.
