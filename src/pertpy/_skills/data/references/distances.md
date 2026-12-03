# Perturbation distances, tests and spaces

Use this to ask how strongly a perturbation shifts cells, which perturbations differ from control, and which perturbations resemble each other.
Rank perturbations by a transcriptome-wide distance to control, not by the number of differentially expressed genes.

## Distances between groups of cells

```python
import pertpy as pt

distance = pt.tl.Distance("edistance", obsm_key="X_pca")
to_control = distance.onesided_distances(adata, groupby="perturbation", selected_group="control")
pairwise = distance.pairwise(adata, groupby="perturbation")
```

- `Distance()` defaults to the energy distance on `adata.obsm["X_pca"]`, so compute a PCA first.
  Pass either `obsm_key` or `layer_key`, never both.
- `onesided_distances` returns a Series indexed by group, and `pairwise` a symmetric DataFrame.
- With `bootstrap=True` both return a tuple of means and variances.
- `groups=[...]` restricts the computation to a subset of groups.
- Calling the instance on two arrays, `distance(X, Y)`, returns one float.
- Metrics: `edistance`, `mmd`, `wasserstein` (needs `pertpy[jax]`), `mean_pairwise`, `sym_kldiv`, `mahalanobis`, `mean_var_distribution`, `classifier_proba`, `classifier_cp`, `nb_ll`, `t_test`, `ks_test`, and distances between group means: `euclidean`, `root_mean_squared_error`, `mse`, `mean_absolute_error`, `pearson_distance`, `spearman_distance`, `kendalltau_distance`, `cosine_distance`, `r2_distance`.
- `edistance`, `mmd` and `wasserstein` compare distributions and need enough cells per group.
  The mean-based metrics only compare centroids.

## Which perturbations differ from control

```python
etest = pt.tl.DistanceTest("edistance", n_perms=1000, obsm_key="X_pca")
tab = etest(adata, groupby="perturbation", contrast="control")
```

- `contrast` is the control group.
- `tab` is a DataFrame indexed by group with `distance`, `pvalue`, `significant`, `pvalue_adj` and `significant_adj`.
  Call perturbations by `significant_adj`.
- The control row has distance 0 and `pvalue_adj` 1.
- p-values are bounded below by `1 / n_perms`, so raise `n_perms` when many groups are tested.
- The defaults are `correction="holm-sidak"` and `padj_threshold=0.05`.
- The runtime grows with `n_perms` and the number of groups.
- Keep only perturbations that differ from control before embedding or clustering perturbations.

## Perturbation spaces

A perturbation space has one observation per perturbation.
All space classes share `target_col="perturbation"` and `reference_key="control"` as defaults, so pass both when the data use other names.

```python
ps = pt.tl.PseudobulkSpace()
ps_adata = ps.compute(adata, target_col="perturbation", mode="mean")
effects = ps.compute_control_diff(ps_adata, target_col="perturbation", reference_key="control")
```

- `PseudobulkSpace.compute` sums by default (`mode="sum"`), which suits differential expression.
  Use `mode="mean"` on normalized data for profiles and similarities.
- `compute_control_diff` subtracts the control mean and returns a copy unless `copy=False`.
- `pt.tl.CentroidSpace().compute(adata, embedding_key="X_pca")` averages an embedding per perturbation, and defaults to `X_umap`.
- `pt.tl.DistanceSpace().compute(adata, metric="edistance", embedding_key="X_pca")` describes each perturbation by its distance to every other one.
- `pt.tl.EmbeddingSpace().compute(adata, embedding)` takes an external embedding indexed by perturbation name.
- `pt.tl.LRClassifierSpace` and `pt.tl.MLPClassifierSpace` (`pertpy[jax]`) embed perturbations through a classifier.
- `pt.tl.KMeansSpace` and `pt.tl.HDBSCANSpace` cluster cells into `obs["k-means"]` or `obs["hdbscan"]`.
  `HDBSCANSpace.compute` returns a copy by default, `KMeansSpace.compute` annotates the input.

On any space:

- `nearest_perturbations(ps_adata, "<name>", n_neighbors=10)` ranks the other perturbations by proximity.
- `plot_similarity(ps_adata)` draws the similarity matrix.
- `evaluate_combinations(ps_adata, reference_key="control", sep="+")` scores how well single perturbations add up to their combination.
- `add` and `subtract` combine rows linearly.
  Their `reference_key` is the row the sum starts from, while `control` names the control used for differencing.

## Dose response

```python
dose_adata = ps.dose_response(adata, dose_col="dose", reference_key="control", embedding_key="X_pca")
ps.fit_dose_response(dose_adata, dose_col="dose")
ps.plot_dose_response(dose_adata, dose_col="dose")
```

`dose_response` returns one observation per perturbation and dose with the distance to the reference in `obs["distance"]`.
`fit_dose_response` fits a four-parameter Hill curve per perturbation and stores the parameters in `obs` under `distance_*`, such as `distance_ec50`.
Pass a gene name as the second argument to fit that gene instead of the distance.

## Comparing predicted and real perturbations

`pt.tl.PerturbationComparison` takes plain arrays.
`compare_knn(real, simulated, control=control)` and `compare_classification(real, simulated, control)` score how close simulated cells are to real perturbed cells.
`Distance.compare_distance(pert, pred, ctrl)` does the same with any metric.
