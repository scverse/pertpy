import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from anndata.acc import A
from scipy import sparse

import pertpy as pt
from pertpy._types import require_dense, require_frame


@pytest.fixture
def adata(rng):
    X = rng.random((69, 50))
    adata = AnnData(X)
    perturbations = np.array(["control", "target1", "target2"] * 22 + ["unknown"] * 3)
    adata.obs["perturbation"] = perturbations
    sc.pp.pca(adata)
    sc.pp.neighbors(adata, use=A.X)
    sc.tl.umap(adata)

    return adata


@pytest.fixture
def adata_simple(rng):
    X = rng.random(size=(10, 5))
    obs = pd.DataFrame(
        {
            "perturbation": [
                "control",
                "target1",
                "target1",
                "target2",
                "target2",
                "target1",
                "target1",
                "target2",
                "target2",
                "target2",
            ]
        }
    )
    adata = AnnData(X, obs=obs)

    return adata


def test_differential_response(adata_simple):
    ps = pt.tl.PseudobulkSpace()
    ps_adata = ps.compute_control_diff(adata_simple, target_col="perturbation")

    expected_diff_matrix = adata_simple.X - adata_simple.X[0, :]
    np.testing.assert_allclose(require_dense(ps_adata.X), expected_diff_matrix, rtol=1e-4)

    with pytest.raises(ValueError):
        ps.compute_control_diff(
            adata_simple,
            target_col="perturbation",
            reference_key="not_found",
            layer_key="counts",
            new_layer_key="counts_diff",
            embedding_key="X_pca",
            new_embedding_key="pca_diff",
        )


def test_pseudobulk_response(adata_simple):
    ps = pt.tl.PseudobulkSpace()
    psadata = ps.compute(adata_simple, mode="mean")

    target1_idx = require_frame(psadata.obs).perturbation == "target1"
    assert target1_idx.sum() == 1
    assert psadata.shape[0] == 3

    adata_simple.obsm["X_umap"] = adata_simple.X
    psadata_emb = ps.compute(adata_simple, embedding_key="X_umap", mode="mean")

    target1_idx_emb = require_frame(psadata_emb.obs).perturbation == "target1"
    assert target1_idx_emb.sum() == 1
    assert psadata_emb.shape[0] == 3

    with pytest.raises(ValueError):
        ps.compute(
            adata_simple,
            target_col="perturbation",
            layer_key="not_found",
        )

    with pytest.raises(ValueError):
        ps.compute(
            adata_simple,
            target_col="perturbation",
            embedding_key="not_found",
        )


def test_pseudobulk_preserves_extra_obs_with_and_without_groups_col(rng):
    """Regression test for https://github.com/scverse/pertpy/issues/1003.

    When `groups_col` is provided, the pseudobulk output's obs index is joined (e.g. "P0_C0"),
    so reindexing extra obs columns must use the grouping columns as keys, not the joined index.
    Otherwise every extra column ends up all-NaN and downstream tools (e.g. PyDESeq2) fail.
    """
    patients = [f"P{i}" for i in range(4)]
    clusters = [f"C{i}" for i in range(2)]
    efficacy_per_patient = {"P0": "SD", "P1": "PR", "P2": "PD", "P3": "SD"}
    n_cells = 200
    patient_choice = rng.choice(patients, size=n_cells)
    cluster_choice = rng.choice(clusters, size=n_cells)
    obs = pd.DataFrame(
        {
            "Patient": pd.Categorical(patient_choice, categories=patients),
            "Cluster": pd.Categorical(cluster_choice, categories=clusters),
            "Efficacy": pd.Categorical(
                [efficacy_per_patient[p] for p in patient_choice], categories=["SD", "PR", "PD"]
            ),
        }
    )
    X = rng.poisson(5, size=(n_cells, 10)).astype(float)
    adata = AnnData(X=X, obs=obs)

    ps = pt.tl.PseudobulkSpace()
    pdata = ps.compute(adata, target_col="Patient", groups_col="Cluster", mode="sum")
    pdata2 = ps.compute(adata, target_col="Patient", mode="sum")

    obs = require_frame(pdata.obs)
    assert obs["Efficacy"].isna().sum() == 0
    for patient, efficacy in zip(obs["Patient"], obs["Efficacy"], strict=True):
        assert efficacy == efficacy_per_patient[patient]

    obs2 = require_frame(pdata2.obs)
    assert obs2["Efficacy"].isna().sum() == 0
    for patient, efficacy in zip(obs2["Patient"], obs2["Efficacy"], strict=True):
        assert efficacy == efficacy_per_patient[patient]


def test_pseudobulk_only_transfers_constant_obs(rng):
    """Regression test for https://github.com/scverse/pertpy/issues/1023.

    Obs columns that take more than one value within a group must not be represented by an arbitrary cell's value.
    """
    obs = pd.DataFrame(
        {
            "perturbation": pd.Categorical(["control"] * 4 + ["target1"] * 4),
            "replicate": pd.Categorical(["R0", "R1"] * 4),
            "condition": pd.Categorical(["untreated"] * 4 + ["treated"] * 4, categories=["untreated", "treated"]),
            "n_counts": rng.integers(100, 200, size=8),
        }
    )
    adata = AnnData(X=rng.poisson(5, size=(8, 5)).astype(float), obs=obs)

    ps = pt.tl.PseudobulkSpace()
    pdata = ps.compute(adata, target_col="perturbation", mode="sum")

    assert "n_counts" not in pdata.obs
    assert "replicate" not in pdata.obs
    assert pdata.obs["condition"].tolist() == ["untreated", "treated"]
    assert pdata.obs["condition"].dtype == adata.obs["condition"].dtype

    pdata_grouped = ps.compute(adata, target_col="perturbation", groups_col="replicate", mode="sum")

    assert "n_counts" not in pdata_grouped.obs


def test_centroid_umap_response():
    X = np.zeros((10, 5))

    pert_index = [
        "control",
        "target1",
        "target1",
        "target2",
        "target2",
        "target1",
        "target1",
        "target2",
        "target2",
        "target2",
    ]

    for i, value in enumerate(pert_index):
        if value == "control":
            X[i, :] = 0
        elif value == "target1":
            X[i, :] = 10
        elif value == "target2":
            X[i, :] = 30

    obs = pd.DataFrame({"perturbation": pert_index})

    adata = AnnData(X, obs=obs)
    adata.obsm["X_umap"] = X

    ps = pt.tl.CentroidSpace()
    psadata = ps.compute(adata, embedding_key="X_umap")

    is_target1 = require_frame(adata.obs).perturbation == "target1"
    adata_target1 = require_dense(adata[is_target1].obsm["X_umap"]).mean(0)
    np.testing.assert_allclose(adata_target1, require_dense(psadata["target1"].X)[0], rtol=1e-4)

    ps = pt.tl.CentroidSpace()
    psadata = ps.compute(adata)

    adata_target1 = require_dense(adata[is_target1].obsm["X_umap"]).mean(0)
    np.testing.assert_allclose(adata_target1, require_dense(psadata["target1"].X)[0], rtol=1e-4)

    with pytest.raises(ValueError):
        ps.compute(
            adata,
            target_col="perturbation",
            embedding_key="not_found",
        )

    with pytest.raises(ValueError):
        ps.compute(
            adata,
            target_col="perturbation",
            embedding_key="not_found",
            layer_key="not_found",
        )


def test_linear_operations():
    """Tests add/subtract and other linear operations."""
    rng = np.random.default_rng()
    X = rng.random(size=(10, 5))
    obs = pd.DataFrame(
        {
            "perturbation": [
                "control",
                "target1",
                "target1",
                "target2",
                "target2",
                "target1",
                "target1",
                "target2",
                "target2",
                "target2",
            ]
        }
    )
    adata = AnnData(X, obs=obs)
    adata.obsm["X_umap"] = X

    ps = pt.tl.PseudobulkSpace()
    psadata = ps.compute(adata, mode="mean")

    psadata_umap = ps.compute(adata, mode="mean", embedding_key="X_umap")
    psadata.obsm["X_umap"] = psadata_umap.X

    ps_adata, data_compare = ps.add(psadata, perturbations=["target1", "target2"])

    test = (
        require_dense(data_compare["control"].X)
        + require_dense(data_compare["target1"].X)
        + require_dense(data_compare["target2"].X)
    )
    np.testing.assert_allclose(test, require_dense(ps_adata["target1+target2"].X), rtol=1e-4)

    test = (
        require_dense(data_compare["control"].obsm["X_umap_control_diff"])
        + require_dense(data_compare["target1"].obsm["X_umap_control_diff"])
        + require_dense(data_compare["target2"].obsm["X_umap_control_diff"])
    )
    np.testing.assert_allclose(test, require_dense(ps_adata["target1+target2"].obsm["X_umap"]), rtol=1e-4)

    ps_adata, data_compare = ps.subtract(psadata, reference_key="target1", perturbations=["target2"])

    test = require_dense(data_compare["target1"].X) - require_dense(data_compare["target2"].X)
    np.testing.assert_allclose(test, require_dense(ps_adata["target1-target2"].X), rtol=1e-4)

    # Input that has already been differenced — opt out of the auto-diff with ensure_consistency=False.
    ps_adata = ps.compute_control_diff(psadata)

    with pytest.warns(UserWarning, match="Combining perturbations without"):
        ps_adata2 = ps.add(ps_adata, perturbations=["target1", "target2"], ensure_consistency=False)

    test = (
        require_dense(ps_adata["control"].X)
        + require_dense(ps_adata["target1"].X)
        + require_dense(ps_adata["target2"].X)
    )
    np.testing.assert_allclose(test, require_dense(ps_adata2["target1+target2"].X), rtol=1e-4)

    with pytest.warns(UserWarning, match="Combining perturbations without"):
        ps_adata2 = ps.subtract(ps_adata, reference_key="target1", perturbations=["target1"], ensure_consistency=False)
    ps_vector = require_dense(ps_adata2["target1-target1"].X)
    np.testing.assert_allclose(require_dense(ps_adata2["control"].X), ps_vector, rtol=1e-4)

    ps_adata2, data_compare = ps.subtract(ps_adata, reference_key="target1", perturbations=["target1"])
    ps_inner_vector = require_dense(ps_adata2["target1-target1"].X)

    np.testing.assert_allclose(ps_inner_vector, ps_vector, rtol=1e-4)

    np.testing.assert_allclose(
        require_dense(data_compare["control"].obsm["X_umap_control_diff"]),
        require_dense(ps_adata2["target1-target1"].obsm["X_umap"]),
        rtol=1e-4,
    )

    with pytest.raises(ValueError):
        ps.add(
            ps_adata,
            perturbations=["target1", "target3"],
        )


def test_label_transfer():
    rng = np.random.default_rng()
    X = rng.standard_normal((69, 50))
    adata = AnnData(X)
    perturbations = np.array(["A", "B", "C"] * 22 + ["unknown"] * 3)
    adata.obs["perturbation"] = perturbations

    with pytest.raises(ValueError):
        ps = pt.tl.PseudobulkSpace()
        ps.label_transfer(adata)

    sc.pp.neighbors(adata, use=A.X)
    sc.tl.umap(adata)
    ps = pt.tl.PseudobulkSpace()
    ps.label_transfer(adata)
    assert "unknown" not in adata.obs["perturbation"]
    assert all(adata.obs["perturbation_transfer_uncertainty"] >= 0)
    assert not all(adata.obs["perturbation_transfer_uncertainty"] == 0)
    is_known = perturbations != "unknown"
    assert all(require_frame(adata.obs).loc[is_known, "perturbation_transfer_uncertainty"] == 0)


def _label_transfer_graph(labels: list[str], edges: list[tuple[int, int, float]]) -> AnnData:
    """Small graph with the same neighbor representation used by Scanpy."""
    adata = AnnData(
        X=np.zeros((len(labels), 2)),
        obs=pd.DataFrame({"perturbation": labels}, index=[f"cell_{i}" for i in range(len(labels))]),
    )
    weights = np.zeros((len(labels), len(labels)))
    for i, j, value in edges:
        weights[i, j] = value
        weights[j, i] = value
    adata.obsp["connectivities"] = sparse.csr_matrix(weights)
    adata.uns["neighbors"] = {"connectivities_key": "connectivities"}
    return adata


def test_label_transfer_does_not_invent_labels_without_known_neighbors() -> None:
    # cell_2 has a known A neighbor; cell_3 and cell_4 only see unknown cells.
    adata = _label_transfer_graph(
        ["A", "B", "unknown", "unknown", "unknown"],
        [(0, 2, 1.0), (3, 4, 0.6)],
    )

    pt.tl.PseudobulkSpace().label_transfer(adata)

    assert adata.obs["perturbation"].tolist() == ["A", "B", "A", "unknown", "unknown"]
    uncertainty = adata.obs["perturbation_transfer_uncertainty"]
    assert uncertainty.iloc[:3].eq(0).all()
    assert uncertainty.iloc[3:].isna().all()


def test_label_transfer_does_not_invent_label_for_isolated_cell() -> None:
    adata = _label_transfer_graph(["B", "A", "unknown"], [])

    pt.tl.PseudobulkSpace().label_transfer(adata)

    assert adata.obs["perturbation"].tolist() == ["B", "A", "unknown"]
    assert np.isnan(adata.obs["perturbation_transfer_uncertainty"].iloc[2])


def test_label_transfer_with_no_unknown_cells() -> None:
    adata = _label_transfer_graph(["A", "B", "B"], [(0, 2, 1.0)])

    pt.tl.PseudobulkSpace().label_transfer(adata)

    assert adata.obs["perturbation"].tolist() == ["A", "B", "B"]
    np.testing.assert_array_equal(adata.obs["perturbation_transfer_uncertainty"], 0)


def test_label_transfer_with_no_known_cells() -> None:
    adata = _label_transfer_graph(["unknown", "unknown"], [(0, 1, 1.0)])

    pt.tl.PseudobulkSpace().label_transfer(adata)

    assert adata.obs["perturbation"].tolist() == ["unknown", "unknown"]
    assert adata.obs["perturbation_transfer_uncertainty"].isna().all()
