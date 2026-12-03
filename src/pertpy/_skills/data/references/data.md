# Datasets and metadata

## Datasets

`pt.dt.<name>()` downloads a harmonized perturbation dataset once and returns it, without arguments.
`pt.ds` is an alias of `pt.dt`.

- Files are cached in `scanpy.settings.datasetdir`, which defaults to `./data` relative to the working directory.
  Set it to a shared directory before loading to avoid downloading again.
- Almost all loaders return an AnnData, and `pt.dt.papalexi_2021()` returns a MuData.
- Do not assume what `X` holds.
  Some datasets store raw counts and others log-normalized values, so check `adata.X.max()` and whether the values are integers.
- Column names differ between datasets, so read `adata.obs.columns` before using a recipe.

Datasets that the tutorials use:

  | Loader                             | Content                                                |
  | ---------------------------------- | ------------------------------------------------------ |
  | `kang_2018`                        | PBMCs of 8 donors, control and IFN-beta, raw counts    |
  | `papalexi_2021`                    | ECCITE-seq CRISPR screen, MuData with RNA, ADT, guides |
  | `norman_2019`                      | CRISPRa screen with single and combined perturbations  |
  | `srivatsan_2020_sciplex2`          | Drug treatments at several doses                       |
  | `stephenson_2021_subsampled`       | COVID-19 PBMCs with patient and severity annotations   |
  | `haber_2017_regions`               | Intestinal epithelium under infection, for composition |
  | `zhang_2021`                       | Breast cancer patients under immunotherapy             |
  | `distance_example`, `sc_sim_augur` | Small example data for distances and Augur             |

`pt.dt.__all__` lists every loader.

## Metadata annotation

The `pt.md` classes add annotations from public databases to `obs` or `var`.
They download their tables into `scanpy.settings.cachedir` (`./cache` by default), annotate in place and return the AnnData.

```python
import pertpy as pt

cell_line = pt.md.CellLine()
cell_line.annotate(adata, query_id="DepMap_ID", reference_id="ModelID", fetch=["cell_line_name", "OncotreeLineage"])
pt.md.Moa().annotate(adata, query_id="perturbation")  # obs["moa"], obs["target"]
pt.md.Drug().annotate(adata, source="chembl")  # var["compounds"]
```

- `query_id` is the `obs` column holding the identifiers and `reference_id` the matching column of the database.
- A name in `fetch` that the database lacks raises `ValueError`.
  `cell_line.lookup().available_cell_lines()` prints the available fields and identifiers.
- Identifiers without a match receive `NaN`, and the number of unmatched identifiers is logged.
- `CellLine` also provides `annotate_bulk_rna`, `annotate_protein_expression`, `annotate_from_gdsc` and `annotate_from_prism`, which write into `obsm` or `obs`.
- `pt.md.Compound().annotate_compounds(adata, query_id="perturbation")` queries PubChem and needs network access.
- `pt.md.Cytokine().gene_sets("B_cell")` returns the genes each cytokine regulates in a cell type, as input for `pt.tl.Enrichment`.
