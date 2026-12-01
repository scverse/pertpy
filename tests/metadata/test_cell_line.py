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


def test_sanger_bulk_rna_is_numeric_for_correlate_and_h5ad(tmp_path, monkeypatch):
    sanger_csv = tmp_path / "rnaseq_sanger_info.csv"
    sanger_csv.write_text(",G1,G2,G3\nMEC-1,37.0, 121.5 ,3.0\nA549,10.0,20.0,   \n")

    cl = pt.md.CellLine()
    monkeypatch.setattr(cl, "_download_metadata", lambda _file_name: sanger_csv)

    ad = AnnData(
        X=np.array([[1.0, 3.0, 0.5], [2.0, 4.0, 1.0]], dtype=np.float32),
        obs=pd.DataFrame({"cell_line_name": ["MEC-1", "UNMATCHED"]}, index=["c0", "c1"]),
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )
    cl.annotate_bulk_rna(ad, query_id="cell_line_name", cell_line_source="sanger")

    sanger_obsm = ad.obsm["bulk_rna_sanger"]
    assert all(pd.api.types.is_float_dtype(dt) for dt in sanger_obsm.dtypes)
    np.testing.assert_allclose(sanger_obsm.loc["c0"].to_numpy(), [37.0, 121.5, 3.0])
    assert np.isnan(cl.bulk_rna_sanger.loc["A549", "G3"])

    corr, _, new_corr, _ = cl.correlate(ad, identifier="cell_line_name", metadata_key="bulk_rna_sanger")
    expected_c0 = stats.pearsonr(ad.X[0], sanger_obsm.loc["c0"].to_numpy()).statistic
    np.testing.assert_allclose(corr.iloc[0, 0], expected_c0)
    assert new_corr.shape == (1, 1)

    ad.write_h5ad(tmp_path / "sanger_annotated.h5ad")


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
