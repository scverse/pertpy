---
name: pertpy
description: "Read before writing any pertpy code (`import pertpy as pt`) or analysing single-cell perturbation or case-control data in Python, such as pooled CRISPR screens, drug treatments or disease versus healthy samples. Covers guide assignment, Mixscape and Mixscale, differential expression with replicates, differential abundance and composition (Milo, scCODA), Augur, perturbation distances and spaces, DIALOGUE, enrichment and metadata. pertpy tools are classes whose inputs, call order and result locations differ from scanpy."
---

# pertpy

`import pertpy as pt` exposes `pt.dt` (datasets, also `pt.ds`), `pt.pp` (guide assignment), `pt.tl` (analysis tools) and `pt.md` (metadata annotation).
Every tool is a class: create an instance, then call its methods on an AnnData or MuData.
Most methods write their result into that object and return `None`.
There is no `pt.pl`.
Plots are `plot_*` methods of the tool instance, and `return_fig=True` returns the figure instead of showing it.

## Before you start

- Inspect the data: shape, whether `X` holds raw integer counts or log-normalized values, and which `obs` columns hold the condition or perturbation, the control label, the biological sample and the cell type.
- The code in this skill calls these columns `condition`, `perturbation`, `sample` and `cell_type`, and the labels `"control"` and `"treated"`.
  Substitute the names of the dataset.
- Keep raw counts in `adata.layers["counts"]` before normalizing, because the tools disagree on what they need.
- The replication unit is the biological sample (donor, animal, culture), never the cell.
  Cross-tabulate sample against condition before any test, and describe instead of testing when a condition has fewer than two samples.
- Always pass the control explicitly.
  Its parameter has a different name in each tool (`control`, `baseline`, `reference_key`, `contrast`, `selected_group`) and several default to the literal `"control"`.
- Look up signatures in the installed version with `help(pt.tl.Milo.da_nhoods)`.
  Parameter names in older tutorials and answers are often outdated.

## Pick the tool from the question

  | Question                                                           | Tool                                                      | Input                                 | Read                                    |
  | ------------------------------------------------------------------ | --------------------------------------------------------- | ------------------------------------- | --------------------------------------- |
  | Which genes change between conditions, with replicate samples      | `pt.tl.PyDESeq2` or `pt.tl.EdgeR` on pseudobulks          | raw counts                            | `references/differential_expression.md` |
  | Quick gene ranking on cells, or cells nested in donors             | `pt.tl.WilcoxonTest`, `pt.tl.TTest`, `pt.tl.Statsmodels`  | log-normalized                        | `references/differential_expression.md` |
  | Which cell types change in proportion                              | `pt.tl.Sccoda`, `pt.tl.Tasccoda`                          | cell type labels, sample column       | `references/abundance.md`               |
  | Where abundance changes, without relying on clusters               | `pt.tl.Milo`                                              | kNN graph, sample column              | `references/abundance.md`               |
  | Which guide does each cell carry                                   | `pt.pp.GuideAssignment`                                   | cells x guides raw counts             | `references/crispr_screens.md`          |
  | Which cells were perturbed, and how strongly                       | `pt.tl.Mixscape`, `pt.tl.Mixscale`                        | log-normalized, unscaled              | `references/crispr_screens.md`          |
  | How far is each perturbation from control, and is that significant | `pt.tl.Distance`, `pt.tl.DistanceTest`                    | an embedding such as PCA              | `references/distances.md`               |
  | Which perturbations are similar, combine or follow a dose          | `pt.tl.PseudobulkSpace` and the other perturbation spaces | normalized expression or an embedding | `references/distances.md`               |
  | Which cell types respond most to a perturbation                    | `pt.tl.Augur`                                             | raw counts recommended                | `references/other_tools.md`             |
  | Which programs are coordinated across cell types                   | `pt.tl.Dialogue`                                          | PCA, sample column                    | `references/other_tools.md`             |
  | Are gene sets or drug targets enriched                             | `pt.tl.Enrichment`                                        | log-normalized                        | `references/other_tools.md`             |
  | What is the treatment effect per cell, or the synergy of two       | `pt.tl.Cinemaot`                                          | PCA                                   | `references/other_tools.md`             |
  | How would an unseen cell type respond                              | `pt.tl.Scgen`                                             | normalized                            | `references/other_tools.md`             |
  | Example datasets, cell line, drug and mechanism annotations        | `pt.dt`, `pt.md`                                          |                                       | `references/data.md`                    |

Read the reference of the tool before writing code for it.
Each one lists the required order of calls and where the results are stored.

## Rules across tools

- Comparing conditions across samples means pseudobulk differential expression, not a test on cells.
  Comparing cell type proportions means scCODA or Milo, not a test on pooled cell counts.
- `Milo.load`, `Sccoda.load` and `Tasccoda.load` return a MuData.
  Keep passing that MuData, and select the result modality with `modality_key`.
- Tools that work on cells take an AnnData.
  From a MuData, pass one modality such as `mdata["rna"]`.
- Optional dependencies: `pertpy[de]` for `PyDESeq2`, `EdgeR`, `Statsmodels` and Milo's default solver, `pertpy[jax]` for `Sccoda`, `Cinemaot`, `Scgen`, `MLPClassifierSpace`, the `wasserstein` metric and `GuideAssignment.assign_mixture_model`, and `pertpy[tcoda]` for `Tasccoda`.
  `EdgeR` and Milo's `edger` solver also need R with edgeR and `rpy2`.
  A missing extra raises `ImportError` when the tool is first accessed.
- Several tools are seeded by default through `rng`, or `seed` where only JAX draws random numbers (`assign_mixture_model`, scGen's latent sampling).
  Keep those defaults unless you are assessing stability.
- Datasets from `pt.dt` are cached under `./data` and metadata under `./cache`, relative to the working directory.

## Checks before reporting

- State which label was the reference and the direction of every effect.
  In the differential expression results a positive `log_fc` means higher in `group_to_compare` than in `baseline`.
- Report the number of samples per condition next to any p-value.
- Confirm that a result exists where the reference says it is stored before interpreting it.
- If a call fails, fix the input instead of swapping in a hand-written replacement of the method.
