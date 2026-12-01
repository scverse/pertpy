import anndata
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse, stats

import pertpy as pt

NUM_CELLS = 100
NUM_GENES = 100
NUM_CELLS_PER_ID = NUM_CELLS // 4


pt_metadata = pt.md.CellLine()


@pytest.fixture
def adata() -> AnnData:
    X = np.random.default_rng().normal(0, 1, (NUM_CELLS, NUM_GENES))

    obs = pd.DataFrame(
        {
            "DepMap_ID": ["ACH-000016", "ACH-000049", "ACH-001208", "ACH-000956"] * NUM_CELLS_PER_ID,
            "perturbation": ["Midostaurin"] * NUM_CELLS_PER_ID * 4,
        },
        index=[str(i) for i in range(NUM_CELLS)],
    )

    var_data = {"gene_name": [f"gene{i}" for i in range(1, NUM_GENES + 1)]}
    var = pd.DataFrame(var_data).set_index("gene_name", drop=False).rename_axis("index")

    adata = anndata.AnnData(X=sparse.csr_matrix(X), obs=obs, var=var)

    return adata


def test_cell_line_annotation(adata):
    pt_metadata.annotate(adata=adata)
    assert len(adata.obs.columns) == len(pt_metadata.depmap.columns) + 1  # due to the perturbation column
    stripped_cell_line_name = ["SLR21", "HEKTE", "TK10", "22RV1"] * NUM_CELLS_PER_ID
    assert stripped_cell_line_name == list(adata.obs["StrippedCellLineName"])


def test_gdsc_annotation(adata):
    pt_metadata.annotate(adata)
    pt_metadata.annotate_from_gdsc(adata, query_id="StrippedCellLineName")
    assert "ln_ic50_gdsc" in adata.obs
    assert "auc_gdsc" in adata.obs


def test_prism_annotation(adata):
    adata.obs = pd.DataFrame(
        {
            "DepMap_ID": ["ACH-000879", "ACH-000488", "ACH-000488", "ACH-000008"] * NUM_CELLS_PER_ID,
            "perturbation": ["cytarabine", "cytarabine", "secnidazole", "flutamide"] * NUM_CELLS_PER_ID,
        },
        index=[str(i) for i in range(NUM_CELLS)],
    )

    pt_metadata.annotate(adata)
    pt_metadata.annotate_from_prism(adata, query_id="DepMap_ID")
    assert "ic50_prism" in adata.obs
    assert "ec50_prism" in adata.obs
    assert "auc_prism" in adata.obs


def test_protein_expression_annotation(adata):
    pt_metadata.annotate(adata)
    pt_metadata.annotate_protein_expression(adata, query_id="StrippedCellLineName")

    assert len(adata.obsm) == 1
    assert adata.obsm["proteomics_protein_intensity"].shape == (
        NUM_GENES,
        len(pt_metadata.proteomics.uniprot_id.unique()),
    )


def test_bulk_rna_expression_annotation(adata):
    pt_metadata.annotate(adata)
    pt_metadata.annotate_bulk_rna(adata, query_id="DepMap_ID", cell_line_source="broad")

    assert len(adata.obsm) == 1
    assert adata.obsm["bulk_rna_broad"].shape == (
        NUM_GENES,
        pt_metadata.bulk_rna_broad.shape[1],
    )

    pt_metadata.annotate_bulk_rna(adata, query_id="StrippedCellLineName")

    assert len(adata.obsm) == 2
    assert adata.obsm["bulk_rna_sanger"].shape == (
        NUM_GENES,
        pt_metadata.bulk_rna_sanger.shape[1],
    )


def test_correlate_matches_pairwise_pearson(rng):
    X = rng.normal(size=(5, 30))
    adata = AnnData(
        X=X, obs=pd.DataFrame({"DepMap_ID": list("abcde")}), var=pd.DataFrame(index=list(map(str, range(30))))
    )
    metadata = pd.DataFrame(rng.normal(size=X.shape), index=adata.obs_names, columns=adata.var_names)
    metadata.iloc[2:] = np.nan
    adata.obsm["bulk_rna_broad"] = metadata

    corr, _, new_corr, _ = pt_metadata.correlate(adata, identifier="DepMap_ID")

    expected = [[stats.pearsonr(x, m).statistic for m in metadata.to_numpy()[:2]] for x in X]
    np.testing.assert_allclose(np.vstack([corr, new_corr]), expected)


def test_cancerrxgene_annotation_handles_duplicate_stripped_names():
    cl = pt.md.CellLine()
    cl.cancerxgene = pd.DataFrame(
        {
            "Model ID": ["SIDM00619", "SIDM01018", "SIDM00322", "SIDM00484", "SIDM00803"],
            "cell_line_name": ["KMH-2", "KM-H2", "T-T", "TT", "A549"],
            "COSMIC ID": [1298167, 909976, 1299064, 930299, 905949],
            "stripped_cell_line_name": ["KMH2", "KMH2", "TT", "TT", "A549"],
            "Tissue": ["thyroid", "blood", "aero_digestive_tract", "thyroid", "lung"],
        }
    )
    ad = AnnData(
        X=sparse.csr_matrix((3, 2)),
        obs=pd.DataFrame(
            {"stripped_cell_line_name": ["KMH2", "TT", "A549"]},
            index=["cell_0", "cell_1", "cell_2"],
        ),
    )
    annotated = cl.annotate(ad, query_id="stripped_cell_line_name", cell_line_source="Cancerrxgene", copy=True)
    assert list(annotated.obs_names) == ["cell_0", "cell_1", "cell_2"]
    assert annotated.n_obs == 3
    assert list(annotated.obs["Tissue"]) == ["thyroid", "aero_digestive_tract", "lung"]

    ad_exact = AnnData(
        X=sparse.csr_matrix((2, 2)),
        obs=pd.DataFrame({"cell_line_name": ["KMH-2", "KM-H2"]}, index=["c0", "c1"]),
    )
    annotated_exact = cl.annotate(
        ad_exact,
        query_id="cell_line_name",
        reference_id="cell_line_name",
        cell_line_source="Cancerrxgene",
        copy=True,
    )
    assert list(annotated_exact.obs["Tissue"]) == ["thyroid", "blood"]
