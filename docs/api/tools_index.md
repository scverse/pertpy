```{eval-rst}
.. currentmodule:: pertpy
```

# Tools

:::{note}
{class}`~pertpy.tools.Sccoda`, {class}`~pertpy.tools.Tasccoda`, {class}`~pertpy.tools.Cinemaot`, {class}`~pertpy.tools.Scgen`, {class}`~pertpy.tools.MLPClassifierSpace` and the `"wasserstein"` metric of {class}`~pertpy.tools.Distance` need the JAX extra: `pip install 'pertpy[jax]'`, see [installation](../installation.md).
:::

## Differential gene expression

Differential gene expression involves the quantitative comparison of gene expression levels between two or more groups,
such as different cell types, tissues, or conditions to discern genes that are significantly up- or downregulated in response to specific biological contexts or stimuli.
Pertpy enables differential gene expression tests through a common interface that supports complex designs.

```{eval-rst}
.. autosummary::
   :toctree: preprocessing
   :nosignatures:

   tools.PyDESeq2
   tools.EdgeR
   tools.WilcoxonTest
   tools.TTest
   tools.PermutationTest
   tools.Statsmodels
```

Example implementation:

```python
import pertpy as pt

adata = pt.ds.zhang_2021()
adata.layers["counts"] = adata.X.copy()

ps = pt.tl.PseudobulkSpace()
pdata = ps.compute(
    adata,
    target_col="Patient",
    groups_col="Cluster",
    layer_key="counts",
    mode="sum",
)

edgr = pt.tl.EdgeR(pdata, design="~Efficacy+Treatment")
edgr.fit()
res_df = edgr.test_contrasts(edgr.contrast(column="Treatment", baseline="Chemo", group_to_compare="Anti-PD-L1+Chemo"))
```

Inspecting a model summarizes the input data, the design and whether the model has been fitted, rendered as HTML in Jupyter:

```text
>>> edgr
EdgeR
    Data          1,525 obs × 27,085 vars
    Layer         X
    Design        1 + Efficacy + Treatment
    Variables     Efficacy, Treatment
    Coefficients  Intercept, Efficacy[T.PD], Efficacy[T.PR], Efficacy[T.SD], Treatment[T.Chemo]
    Fitted        yes
```

See {doc}`/tutorials/notebooks/differential_gene_expression` tutorial.

## Pooled CRISPR screens

### Perturbation assignment - Mixscape

CRISPR based screens can suffer from off-target effects but also limited efficacy of the guide RNAs.
When analyzing CRISPR screen data, it is vital to know which perturbations were successful and which ones were not
to accurately determine the effect of perturbations.

[Mixscape](https://www.nature.com/articles/s41588-021-00778-2) is a pipeline that aims to determine and remove unsuccessfully perturbed cells {cite}`Papalexi2021`.
First tries to remove confounding sources of variation such as cell cycle or replicate effect by calculating a perturbation signature
Next, it determines which targeted cells were affected by the genetic perturbation (=KO) and which targeted cells were not (=NP) with the use of mixture models.
Finally, it visualizes similarities and differences across different perturbations.

See [Characterizing the molecular regulation of inhibitory immune checkpoints with multimodal single-cell screens](https://www.nature.com/articles/s41588-021-00778-2) for more details on the pipeline.

```{eval-rst}
.. autosummary::
   :toctree: tools

   tools.Mixscape
```

Example implementation:

```python
import pertpy as pt
import scanpy as sc

mdata = pt.ds.papalexi_2021()
sc.pp.normalize_total(mdata["rna"])
sc.pp.log1p(mdata["rna"])
ms = pt.tl.Mixscape()
ms.perturbation_signature(mdata["rna"], "perturbation", "NT", split_by="replicate")
ms.mixscape(mdata["rna"], "gene_target", "NT", layer="X_pert")
ms.lda(mdata["rna"], "gene_target", "NT", layer="X_pert")
ms.plot_lda(mdata["rna"], control="NT")
```

See {doc}`/tutorials/notebooks/perturbation_efficacy` tutorial.

### Perturbation scoring - Mixscale

[Mixscale](https://doi.org/10.1038/s41556-025-01622-z) extends Mixscape with a continuous perturbation score instead of a binary perturbed/non-perturbed call {cite}`Jiang2025`.
Where Mixscape assigns each cell a discrete KO/NP label, Mixscale quantifies how strongly each cell responded to its perturbation.
This is useful for CRISPRi/CRISPRa screens where cells show a gradient of responses, and as input to downstream weighted differential expression and pathway analyses.
Mixscale shares the perturbation signature and differential expression steps with Mixscape, so `perturbation_signature` is available on both classes.

```{eval-rst}
.. autosummary::
   :toctree: tools

   tools.Mixscale
```

Example implementation:

```python
import pertpy as pt
import scanpy as sc

mdata = pt.ds.papalexi_2021()
sc.pp.normalize_total(mdata["rna"])
sc.pp.log1p(mdata["rna"])
ms = pt.tl.Mixscale()
ms.perturbation_signature(mdata["rna"], "perturbation", "NT", split_by="replicate")
ms.mixscale(mdata["rna"], "gene_target", "NT", layer="X_pert")
```

See {doc}`/tutorials/notebooks/perturbation_efficacy` tutorial.

## Compositional analysis

Compositional data analysis focuses on identifying and quantifying variations in cell type composition across
different conditions or samples to uncover biological differences driven by changes in cellular makeup.

Generally, there’s two ways of approaching this question:

1. Without labeled groups using graph based approaches
2. With labeled groups using pure statistical approaches

For a more in-depth explanation we refer to the corresponding [sc-best-practices compositional chapter](https://www.sc-best-practices.org/conditions/compositional.html).

### Without labeled groups - Milo

[Milo](https://www.nature.com/articles/s41587-021-01033-z) enables the exploration of differential abundance of cell types across different biological conditions or spatial locations {cite}`Dann2022`.
It employs a neighborhood-testing approach to statistically assess variations in cell type compositions, providing insights into the microenvironmental and functional heterogeneity within and across samples.

See [Differential abundance testing on single-cell data using k-nearest neighbor graphs](https://www.nature.com/articles/s41587-021-01033-z) for details on the statistical framework.

```{eval-rst}
.. autosummary::
   :toctree: tools

   tools.Milo
```

Example implementation:

```python
import pertpy as pt
import scanpy as sc

adata = pt.ds.stephenson_2021_subsampled()
adata.obs["COVID_severity"] = adata.obs["Status_on_day_collection_summary"].copy()
adata.obs[["patient_id", "COVID_severity"]].drop_duplicates()
adata = adata[adata.obs["Status"] != "LPS"].copy()

milo = pt.tl.Milo()
mdata = milo.load(adata)
sc.pp.neighbors(mdata["rna"], use="obsm.X_scVI", n_neighbors=150, n_pcs=10)
milo.make_nhoods(mdata["rna"], prop=0.1)
mdata = milo.count_nhoods(mdata, sample_col="patient_id")
mdata["rna"].obs["Status"] = mdata["rna"].obs["Status"].cat.reorder_categories(["Healthy", "Covid"])
milo.da_nhoods(mdata, design="~Status")

# Samples collected at the same site are accounted for with a random intercept
milo.da_nhoods(mdata, design="~ Status + (1 | Site)")

# Group differentially abundant neighbourhoods and find their marker genes
milo.build_nhood_graph(mdata)
milo.group_nhoods(mdata)
milo.annotate_cells_from_nhoods(mdata)
```

See {doc}`/tutorials/notebooks/milo` tutorial.

### With labeled groups - scCODA and tascCODA

[scCODA](https://www.nature.com/articles/s41467-021-27150-6) is designed to identify differences in cell type compositions from single-cell sequencing data across conditions for labeled groups {cite}`Büttner2021`.
It employs a Bayesian hierarchical model and Dirichlet-multinomial distribution, using Markov chain Monte Carlo (MCMC) for inference, to detect significant shifts in cell type composition across conditions.

[tascCODA](https://www.frontiersin.org/articles/10.3389/fgene.2021.766405/full) extends scCODA to analyze compositional count data from single-cell sequencing studies, incorporating hierarchical tree information and experimental covariates {cite}`Ostner2021`.
By integrating spike-and-slab Lasso penalization with latent tree-based parameters, tascCODA identifies differential abundance across hierarchical levels, offering parsimonious and predictive insights into compositional changes in cell populations.

See [scCODA is a Bayesian model for compositional single-cell data analysis](https://www.nature.com/articles/s41467-021-27150-6) and [tascCODA: Bayesian Tree-Aggregated Analysis of Compositional Amplicon and Single-Cell Data](https://www.frontiersin.org/articles/10.3389/fgene.2021.766405/full) for more details.

```{eval-rst}
.. autosummary::
   :toctree: tools

   tools.Sccoda
   tools.Tasccoda
```

Example implementation:

```python
import pertpy as pt

haber_cells = pt.ds.haber_2017_regions()
sccoda = pt.tl.Sccoda()
sccoda_data = sccoda.load(
    haber_cells,
    type="cell_level",
    generate_sample_level=True,
    cell_type_identifier="cell_label",
    sample_identifier="batch",
    covariate_obs=["condition"],
)
sccoda_data.mod["coda_salm"] = sccoda_data["coda"][
    sccoda_data["coda"].obs["condition"].isin(["Control", "Salmonella"])
].copy()

sccoda_data = sccoda.prepare(
    sccoda_data,
    modality_key="coda_salm",
    formula="condition",
    reference_cell_type="Goblet",
)
sccoda.run_nuts(sccoda_data, modality_key="coda_salm")
sccoda.summary(sccoda_data, modality_key="coda_salm")
sccoda.plot_effects_barplot(sccoda_data, modality_key="coda_salm", parameter="Final Parameter")
```

See {doc}`/tutorials/notebooks/sccoda`, {doc}`/tutorials/notebooks/sccoda_extended`, and {doc}`/tutorials/notebooks/tasccoda` tutorials.

## Multicellular and gene programs

Multicellular programs are organized interactions and coordinated activities among different cell types within a tissue,
forming complex functional units that drive tissue-specific functions, responses to environmental changes, and pathological states.
These programs enable a higher level of biological organization by integrating signaling pathways, gene expression,
and cellular behaviors across the cellular community to maintain homeostasis and execute collective responses.

### Multicellular programs - DIALOGUE

[DIALOGUE](https://www.nature.com/articles/s41587-022-01288-0) identifies latent multicellular programs by mapping the data into
a feature space where the cell type specific representations are correlated across different samples and environments {cite}`JerbyArnon2022`.
Next, DIALOGUE employs multi-level hierarchical modeling to identify genes that comprise the latent features.

This is a **work in progress (!)** Python implementation of DIALOGUE for the discovery of multicellular programs.

See [DIALOGUE maps multicellular programs in tissue from single-cell or spatial transcriptomics data](https://www.nature.com/articles/s41587-022-01288-0) for more details on the methodology.

```{eval-rst}
.. autosummary::
   :toctree: tools

   tools.Dialogue
```

Example implementation:

```python
import pertpy as pt
import scanpy as sc

adata = pt.ds.dialogue_example()
# every cell type needs at least two samples with min_cells_per_sample cells
adata = adata[adata.obs["cell.subtypes"] != "CD8+ IL17+"].copy()
sc.pp.pca(adata)

dl = pt.tl.Dialogue(
    celltype_key="cell.subtypes",
    sample_key="sample",
    cell_quality_key="cellQ",
    n_programs=3,
)
dl.fit_programs(adata)
dl.test_celltype_pairs(adata)
dl.refine_scores(adata)

# per-cell program scores
adata.obsm["X_dialogue"]
# refined gene signatures
dl.get_program_genes(adata, program="MCP1", celltype="CD8+ IELs")
# phenotype association
dl.test_phenotype_association(adata, condition_key="path_str")
```

See {doc}`/tutorials/notebooks/dialogue` tutorial.

### Enrichment

Enrichment tests for single-cell data assess whether specific biological pathways or gene sets are overrepresented in the expression profiles of individual cells,
aiding in the identification of functional characteristics and cellular states.
While pathway enrichment is a well-studied and commonly applied approach in single-cell RNA-seq, other data sources such as genes targeted by drugs can also be enriched.
Drug2cell performs such enrichment tests and is available in pertpy {cite}`Kanemaru2023`.
The same enrichment interface can also score CMap-style signature reversal on perturbation-level data, ranking perturbations that most strongly oppose a query signature.

```{eval-rst}
.. autosummary::
   :toctree: tools

   tools.Enrichment
```

Example implementation:

```python
import pertpy as pt
import scanpy as sc

adata = sc.datasets.pbmc3k_processed()

pt_enricher = pt.tl.Enrichment()
pt_enricher.score(adata)
```

#### Signature reversal

`Enrichment.signature_reversal` computes a raw [weighted connectivity score (WTCS)](https://clue.io/connectopedia/cmap_algorithms) and stores both connectivity and its negative, the reversal score, in `adata.obs`.
Higher reversal scores indicate stronger transcriptional opposition to the query.
This is not a normalized CMap score: it does not compute NCS, tau, p-values, or false-discovery rates.

The input matrix must contain finite, signed perturbation effects relative to appropriate matched controls, such as z-scores, log-fold changes, or control-subtracted expression.
Do not use raw or pseudobulk mean expression directly.
The up and down sets should represent genes differentially expressed in the query state relative to its reference.
The following example aggregates the cell-level `distance_example()` data and subtracts its control profile:

```python
cell_adata = pt.ds.distance_example()
ps = pt.tl.PseudobulkSpace()
ps_adata = ps.compute(
    cell_adata,
    target_col="perturbation",
    mode="mean",
)
ps_adata = ps.compute_control_diff(
    ps_adata,
    target_col="perturbation",
    reference_key="control",
)
ps_adata = ps_adata[ps_adata.obs["perturbation"] != "control"].copy()

query_profile = -ps_adata[ps_adata.obs["perturbation"] == "p-sgCREB1-2"].to_df().iloc[0]
up_genes = query_profile[query_profile > 0].nlargest(20).index.tolist()
down_genes = query_profile[query_profile < 0].nsmallest(20).index.tolist()

enr = pt.tl.Enrichment()
enr.signature_reversal(
    ps_adata,
    up_genes=up_genes,
    down_genes=down_genes,
)
```

To keep this example self-contained, its query is the opposite of one observed CRISPR perturbation signature.
In a real analysis, use an independently derived disease or state signature.
The [CMap query guidance](https://clue.io/connectopedia/how_to_construct_cmap_queries) recommends approximately 10 to 200 genes per query.
A signed query can also be supplied, but only the sign of each value determines whether a gene belongs to the up or down set.

A high reversal score is a hypothesis for follow-up, not evidence of therapeutic efficacy or safety.
In particular, a perturbation can score highly by suppressing a compensatory or protective stress response.
Results should therefore be interpreted together with biological context and orthogonal phenotypic, viability, and toxicity measurements.

See {doc}`/tutorials/notebooks/enrichment` tutorial.

## Distances and permutation tests

In settings where many perturbations are applied, it is often times unclear which perturbations had a strong effect and should be investigated further.
Differential gene expression poses one option to get candidate genes and p-values.
Determining statistical distances between the perturbations and applying a permutation test is another option {cite}`Peidli2024`.

For more details, we refer to [scPerturb: harmonized single-cell perturbation data](https://www.nature.com/articles/s41592-023-02144-y).

```{eval-rst}
.. autosummary::
   :toctree: tools

   tools.Distance
   tools.DistanceTest
```

`Distance` supports a broad range of metrics including `edistance`, `mmd`, `wasserstein`,
`sym_kldiv`, `mahalanobis`, `mean_var_distribution`, `classifier_proba`, `pearson_distance`,
and more. See {class}`~pertpy.tools.Distance` for the full list.

Example implementation:

```python
import pertpy as pt

adata = pt.ds.distance_example()

# Pairwise distances
distance = pt.tl.Distance(metric="edistance", obsm_key="X_pca")
pairwise_edistance = distance.pairwise(adata, groupby="perturbation")

# E-test (permutation test using E-distance)
etest = pt.tl.DistanceTest("edistance", n_perms=1000, obsm_key="X_pca")
tab = etest(adata, groupby="perturbation", contrast="control")
```

See {doc}`/tutorials/notebooks/distances` and {doc}`/tutorials/notebooks/distance_tests` tutorials.

## Response prediction

Response prediction describes computational models that predict how individual cells or cell populations will respond to
specific treatments, conditions, or stimuli based on their gene expression profiles, enabling insights into cellular behaviors and potential therapeutic strategies.
Such approaches can also order perturbations by their effect on groups of cells.

### Rank perturbations - Augur

[Augur](https://doi.org/10.1038/s41587-020-0605-1) aims to rank or prioritize cell types according to their response to experimental perturbations {cite}`Skinnider2021`.
Cells that respond strongly to perturbations are more easily distinguishable as treated or control in molecular space.
Augur quantifies this by training a classifier to predict experimental labels within each cell type across cross-validation runs.
Cell types are ranked by model accuracy—using AUC for categorical labels and concordance correlation for continuous ones—as a proxy for perturbation response.

For more details we refer to [Cell type prioritization in single-cell data](https://doi.org/10.1038/s41587-020-0605-1).

Example implementation:

```python
import pertpy as pt

adata = pt.ds.sc_sim_augur()
ag = pt.tl.Augur(estimator="random_forest_classifier")
adata = ag.load(adata)
adata, results = ag.predict(adata)

# metrics for each cell type
results["summary_metrics"]
```

See {doc}`/tutorials/notebooks/augur` tutorial.

```{eval-rst}
.. autosummary::
   :toctree: tools
   :nosignatures:

   tools.Augur
```

### Gene expression prediction with scGen

scGen is a deep generative model that leverages autoencoders and adversarial training to integrate single-cell RNA sequencing data from different conditions or tissues,
enabling the generation of synthetic single-cell data for cross-condition analysis and predicting cell-type-specific responses to perturbations {cite}`Lotfollahi2019`.
See [scGen predicts single-cell perturbation responses](https://www.nature.com/articles/s41592-019-0494-8) for more details.

```{eval-rst}
.. autosummary::
   :toctree: tools

   tools.Scgen
```

Example implementation:

```python
import pertpy as pt

train = pt.ds.kang_2018()

train_new = train[~((train.obs["cell_type"] == "CD4 T cells") & (train.obs["label"] == "stim"))]
train_new = train_new.copy()

pt.tl.Scgen.setup_anndata(train_new, batch_key="label", labels_key="cell_type")
scgen = pt.tl.Scgen(train_new)
scgen.train(max_epochs=100, batch_size=32)

pred, delta = scgen.predict(ctrl_key="ctrl", stim_key="stim", celltype_to_predict="CD4 T cells")
pred.obs["label"] = "pred"
```

See {doc}`/tutorials/notebooks/scgen_perturbation_prediction` tutorial.

### Causal perturbation analysis with CINEMA-OT

CINEMA-OT is a causal framework for perturbation effect analysis to identify individual treatment effects and synergy at the single cell level {cite}`Dong2023`.
CINEMA-OT separates confounding sources of variation from perturbation effects to obtain an optimal transport matching that reflects counterfactual cell pairs.
These cell pairs represent causal perturbation responses permitting a number of novel analyses, such as individual treatment effect analysis, response clustering, attribution analysis, and synergy analysis.

See [Causal identification of single-cell experimental perturbation effects with CINEMA-OT](https://www.biorxiv.org/content/10.1101/2022.07.31.502173v3.abstract) for more details.

```{eval-rst}
.. autosummary::
   :toctree: tools

   tools.Cinemaot
```

Example implementation:

```python
import pertpy as pt

adata = pt.ds.cinemaot_example()

model = pt.tl.Cinemaot()
de = model.causaleffect(
    adata,
    pert_key="perturbation",
    control="No stimulation",
    return_matching=True,
    thres=0.5,
    smoothness=1e-5,
    eps=1e-3,
    solver="Sinkhorn",
    preweight_label="cell_type0528",
)
```

See {doc}`/tutorials/notebooks/cinemaot` tutorial.

## Perturbation space

Perturbation spaces depart from the individualistic perspective of cells and instead organize cells into cohesive ensembles.
Every space summarizes all cells of a perturbation into a single representation, yielding an AnnData with one observation per perturbation that can be clustered, compared and combined.
Pertpy offers summary-statistic spaces (pseudobulk, centroid), a distance-based space, discriminative spaces, a space for external per-perturbation embeddings, and clustering spaces.
The shared base class additionally provides operations on the resulting spaces such as control differencing, linear combination, nearest-perturbation queries, additive combination scoring and dose-response quantification.

```{eval-rst}
.. autosummary::
   :toctree: tools

   tools.PseudobulkSpace
   tools.CentroidSpace
   tools.DistanceSpace
   tools.EmbeddingSpace
   tools.LRClassifierSpace
   tools.MLPClassifierSpace
   tools.KMeansSpace
   tools.HDBSCANSpace
   tools.ClusteringSpace
   tools.PerturbationComparison
```

Example implementation:

```python
import pertpy as pt
import scanpy as sc

mdata = pt.ds.papalexi_2021()
sc.pp.pca(mdata["rna"])

# Summarize each perturbation into one observation
ps = pt.tl.PseudobulkSpace()
ps_adata = ps.compute(mdata["rna"], target_col="gene_target", mode="mean")

# Represent each perturbation by its distance to all others and find similar perturbations
ds = pt.tl.DistanceSpace()
ds_adata = ds.compute(mdata["rna"], target_col="gene_target", metric="edistance", embedding_key="X_pca")
similar = ds.nearest_perturbations(ds_adata, "IFNGR2", target_col="gene_target")
```

See {doc}`/tutorials/notebooks/perturbation_space` tutorial.

### Evaluate additive combination effects

{meth}`~pertpy.tools.PseudobulkSpace.evaluate_combinations` compares a measured combination effect with the sum of its single-perturbation effects.
For mean profiles `A`, `B`, and reference `C`, the predicted effect is `(A - C) + (B - C)`; the measured effect is the observed combination profile minus `C`.
Use mean profiles in the same measurement representation, with one row per perturbation in one context.
If aggregation keeps separate cell types, donors, or other contexts, select one before scoring so perturbation labels are unique.
The `.obs` column selected by `target_col` identifies perturbations; observation IDs may differ.

This synthetic example freezes the combination before scoring and keeps its measured profile out of the additive prediction:

```python
import numpy as np
import pandas as pd
from anndata import AnnData
import pertpy as pt

profiles = AnnData(
    X=np.array([[10.0, 20.0, 30.0], [11.0, 18.0, 33.0], [8.0, 21.0, 34.0], [9.0, 19.0, 37.0]]),
    obs=pd.DataFrame(
        {"condition": ["control", "A", "B", "A+B"], "context": ["cell_type_1"] * 4},
        index=["sample_0", "sample_1", "sample_2", "sample_3"],
    ),
)
profiles = profiles[profiles.obs["context"] == "cell_type_1"].copy()
held_out = ["A+B"]
training = profiles[~profiles.obs["condition"].isin(held_out)].copy()
assert set(training.obs["condition"]).isdisjoint(held_out)

scores = pt.tl.PseudobulkSpace().evaluate_combinations(
    profiles,
    target_col="condition",
    combinations=held_out,
    reference_key="control",
    metric="euclidean",
)
assert np.isclose(scores.loc["A+B", "distance"], 0.0)
```

Only the reference and single-perturbation profiles enter the additive prediction; the measured combination is used for scoring.
The function does not fit a model or define a train/test split for you.
Freeze splits and any learned preprocessing separately, and check raw intervention assignments as well as labels before aggregating cells.
Match the reference to the experimental context and verify its meaning from metadata rather than its label alone.
If `reference_key` is absent, the input profiles are used as already-differenced effects.

`metric="pearson"` returns one minus the correlation between predicted and measured effects and is undefined for constant effects.
Correlation can remain high despite incorrect effect magnitude; the result also reports predicted and measured magnitudes.
These scores describe additive agreement on the supplied features and scale, not biological replication or statistical evidence of an interaction.

### Dose-response curve fitting

{meth}`~pertpy.tools.PseudobulkSpace.dose_response` returns an AnnData with one observation per perturbation and dose, holding the mean expression in `X` and the distance from control in `.obs`.
{meth}`~pertpy.tools.PseudobulkSpace.fit_dose_response` fits a four-parameter Hill curve per perturbation to the distance or any gene and stores EC50 and the other curve parameters in `.obs`.
The data need `perturbation` and dose columns, a `control` group and a PCA representation:

```python
import pertpy as pt
import scanpy as sc

adata = pt.ds.srivatsan_2020_sciplex2()
sc.pp.pca(adata)

ps = pt.tl.PseudobulkSpace()
dose_adata = ps.dose_response(adata, dose_col="dose_value", embedding_key="X_pca")
ps.fit_dose_response(dose_adata, dose_col="dose_value")
ps.plot_dose_response(dose_adata, dose_col="dose_value")
```

Assay measurements such as viability can be fit the same way from an AnnData whose `.obs` holds perturbation, dose and response columns.
