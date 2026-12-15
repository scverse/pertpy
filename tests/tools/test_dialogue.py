"""Tests for DIALOGUE.

Unit tests for the internal helpers plus an end-to-end pipeline test.
The full pipeline is fit once per module so the heavy ``test_celltype_pairs`` step doesn't run repeatedly; a single dedicated test verifies dense and sparse ``adata.X`` produce identical outputs end-to-end.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import sparse
from statsmodels.regression.mixed_linear_model import MixedLM

import pertpy as pt
from pertpy._types import require_dense, require_frame, require_matrix
from pertpy.tools._dialogue import (
    Dialogue,
    _anova_filter_features,
    _center_scale_winsorize,
    _collation_key,
    _column_anova,
    _hlm_pvalue_per_row,
    _iterative_nnls,
    _partial_spearman,
    _pearson_columns,
    _pseudobulk_per_sample,
    _ranksum_greater_pvalue,
    _residualize,
    _top_correlated,
    _zscores_from_signed_pvalues,
)


@pytest.fixture
def tiny_adata_dense():
    rng = np.random.default_rng(0)
    n_obs, n_vars = 12, 4
    X = rng.normal(size=(n_obs, n_vars)).astype(np.float32)
    obs = pd.DataFrame(
        {"sample": pd.Categorical(["S1", "S1", "S1", "S2", "S2", "S2", "S3", "S3", "S3", "S4", "S4", "S4"])},
        index=[f"c{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_vars)])
    return ad.AnnData(X, obs=obs, var=var)


@pytest.fixture
def tiny_adata_sparse(tiny_adata_dense):
    adata = tiny_adata_dense.copy()
    adata.X = sparse.csr_matrix(adata.X)
    return adata


@pytest.mark.parametrize("fixture", ["tiny_adata_dense", "tiny_adata_sparse"])
def test_pseudobulk_per_sample_matches_groupby_median(request, fixture):
    adata = request.getfixturevalue(fixture)
    pb = _pseudobulk_per_sample(adata, sample_key="sample", agg="median")
    X_dense = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    expected = (
        pd.DataFrame(X_dense, columns=adata.var_names).groupby(adata.obs["sample"].to_numpy()).median().sort_index()
    )
    pd.testing.assert_frame_equal(pb.loc[expected.index].astype(float), expected.astype(float), check_dtype=False)


def test_pseudobulk_per_sample_mean_matches_groupby_mean(tiny_adata_sparse):
    pb = _pseudobulk_per_sample(tiny_adata_sparse, sample_key="sample", agg="mean")
    X = tiny_adata_sparse.X.toarray()
    expected = (
        pd.DataFrame(X, columns=tiny_adata_sparse.var_names)
        .groupby(tiny_adata_sparse.obs["sample"].to_numpy())
        .mean()
        .sort_index()
    )
    pd.testing.assert_frame_equal(pb.loc[expected.index].astype(float), expected.astype(float), check_dtype=False)


def test_column_anova_finds_signal():
    rng = np.random.default_rng(0)
    groups = np.array(["A"] * 50 + ["B"] * 50 + ["C"] * 50)
    informative = np.concatenate([rng.normal(0, 1, 50), rng.normal(3, 1, 50), rng.normal(-2, 1, 50)])[:, None]
    noise = rng.normal(0, 1, (150, 3))
    matrix = np.column_stack([informative, noise])
    p = _column_anova(matrix, groups)
    assert p[0] < 1e-10
    assert np.all(p[1:] > 0.05)


def test_column_anova_sparse_matches_dense():
    rng = np.random.default_rng(1)
    groups = np.array(["A"] * 30 + ["B"] * 30)
    matrix = rng.normal(0, 1, (60, 5))
    matrix[:30, 0] += 4
    p_dense = _column_anova(matrix, groups)
    p_sparse = _column_anova(sparse.csr_matrix(matrix), groups)
    np.testing.assert_allclose(p_dense, p_sparse, atol=1e-12)


def test_anova_filter_features_drops_uninformative():
    rng = np.random.default_rng(2)
    groups = np.array(["A"] * 25 + ["B"] * 25)
    informative = np.concatenate([rng.normal(0, 1, 25), rng.normal(5, 1, 25)])[:, None]
    noise = rng.normal(0, 1, (50, 9))
    matrix = np.column_stack([informative, noise])
    mask = _anova_filter_features(matrix, groups, alpha=0.05)
    assert mask[0]
    assert mask[1:].sum() < 3


def test_center_scale_winsorize_centered_and_capped():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, (200, 4))
    x[0, 0] = 100.0
    out = _center_scale_winsorize(x, cap=0.05)
    np.testing.assert_allclose(out.mean(0), 0.0, atol=0.2)
    assert np.abs(out[0, 0]) < 5.0
    raw_max = ((x - x.mean(0)) / x.std(0, ddof=1)).max()
    assert out.max() < raw_max


def test_center_scale_winsorize_zero_var_column_is_zero():
    x = np.ones((10, 2))
    x[:, 1] = np.arange(10)
    out = _center_scale_winsorize(x, cap=0.0)
    np.testing.assert_allclose(out[:, 0], 0.0)


def test_residualize_known_regression():
    rng = np.random.default_rng(4)
    z = rng.normal(0, 1, 100)
    epsilon = rng.normal(0, 0.1, 100)
    y = 2.0 + 3.0 * z + epsilon
    resid = _residualize(y, z)
    assert abs(resid.mean()) < 0.05
    assert np.corrcoef(resid.ravel(), z)[0, 1] < 0.1


def test_residualize_multi_target():
    rng = np.random.default_rng(5)
    z = rng.normal(0, 1, (200, 1))
    Y = np.column_stack([z[:, 0] + rng.normal(0, 0.1, 200), 2 * z[:, 0] + rng.normal(0, 0.1, 200)])
    resid = _residualize(Y, z)
    for col in range(resid.shape[1]):
        assert abs(np.corrcoef(resid[:, col], z[:, 0])[0, 1]) < 0.1


def test_partial_spearman_removes_confound():
    rng = np.random.default_rng(6)
    n = 400
    z = rng.normal(0, 1, n)
    x = z + rng.normal(0, 0.1, n)
    y = z + rng.normal(0, 0.1, n)
    raw_R = np.corrcoef(x, y)[0, 1]
    R, _ = _partial_spearman(x[:, None], y[:, None], z[:, None])
    assert raw_R > 0.95
    assert abs(R[0, 0]) < 0.2


def test_partial_spearman_keeps_unconfounded_correlation():
    rng = np.random.default_rng(7)
    n = 400
    z = rng.normal(0, 1, n)
    x = rng.normal(0, 1, n)
    y = x + rng.normal(0, 0.1, n)
    R, P = _partial_spearman(x[:, None], y[:, None], z[:, None])
    assert R[0, 0] > 0.8
    assert P[0, 0] < 1e-30


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_pearson_columns_matches_corrcoef_and_flags_constant(backend):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 4))
    X[:, 2] = 1.5
    Y = rng.normal(size=(50, 2))
    r = _pearson_columns(sparse.csr_matrix(X) if backend == "sparse" else X, Y)
    for j in (0, 1, 3):
        for k in range(2):
            assert r[j, k] == pytest.approx(np.corrcoef(X[:, j], Y[:, k])[0, 1])
    assert np.isnan(r[2]).all()


def test_top_correlated_matches_r_get_top_cor():
    """R keeps the top q per direction with |value| >= min.ci, including ties at the q-th value."""
    values = np.array([0.9, 0.5, 0.5, 0.04, -0.3, -0.02, -0.7, np.nan])
    up, down = _top_correlated(values, q=2, min_ci=0.05)
    assert up.tolist() == [True, True, True, False, False, False, False, False]
    assert down.tolist() == [False, False, False, False, True, False, True, False]
    up, down = _top_correlated(values, q=5, min_ci=0.05)
    assert up.sum() == 3
    assert down.sum() == 2


def test_collation_key_matches_r_sort():
    """Expected order from R 4.5.3 with ICU collation, which decides the sample order and with it the PMD solution."""
    names = [
        "AP10_D0",
        "AP1_D0",
        "patient_1015_ctrl",
        "patient_101_ctrl",
        "b",
        "B",
        "a",
        "N7",
        "N10",
        "CD14+ Monocytes",
        "CD4 T cells",
        "s1-a",
        "s1a",
        "S1a",
    ]
    expected = [
        "a",
        "AP1_D0",
        "AP10_D0",
        "b",
        "B",
        "CD14+ Monocytes",
        "CD4 T cells",
        "N10",
        "N7",
        "patient_101_ctrl",
        "patient_1015_ctrl",
        "s1-a",
        "s1a",
        "S1a",
    ]
    assert sorted(names, key=_collation_key) == expected


def test_ranksum_greater_pvalue_matches_r_wilcox_test():
    reference = np.array([0.1, 0.5, 0.3, 0.8, 0.95, 0.2, 0.4, 0.6, 0.7, 0.05])
    assert _ranksum_greater_pvalue(0.9, reference) == pytest.approx(0.181818181818)
    assert _ranksum_greater_pvalue(0.01, reference) == pytest.approx(1.0)
    assert _ranksum_greater_pvalue(0.5, reference) == pytest.approx(0.5)
    asymptotic = np.linspace(0.001, 0.99, 60)
    assert _ranksum_greater_pvalue(0.95, asymptotic) == pytest.approx(0.0661493309381)
    assert _ranksum_greater_pvalue(0.5, asymptotic) == pytest.approx(0.511327676909)


def test_program_celltypes_prunes_like_r_identify_cell_types():
    """A star of significant pairs around A drops the first weakly connected cell type, then stops."""
    celltypes = ["A", "B", "C", "D", "E"]
    pairs = [f"{celltypes[i]}_{celltypes[j]}" for i in range(5) for j in range(i + 1, 5)]
    emp = pd.DataFrame(1.0, index=["MCP1", "MCP2"], columns=pairs)
    emp.loc["MCP1", [p for p in pairs if p.startswith("A_")]] = 0.01
    emp.loc["MCP2", ["A_B", "C_D"]] = 0.01
    dl = Dialogue(celltype_key="ct", sample_key="s")
    out = dl._program_celltypes(emp, celltypes)
    assert out["MCP1"] == ["A", "C", "D", "E"]
    assert out["MCP2"] == ["A", "B", "C", "D"]


def test_zscores_from_signed_pvalues_sign_follows_estimate():
    estimate = np.array([1.0, -1.0, 1.0, -1.0])
    pvalue = np.array([0.001, 0.001, 0.5, 0.5])
    z = _zscores_from_signed_pvalues(estimate, pvalue)
    assert z[0] > 1.0
    assert z[1] < -1.0
    assert z[2] > 0
    assert z[3] < 0
    assert abs(z[2]) < 1.0
    assert abs(z[3]) < 1.0


def test_zscores_from_signed_pvalues_handles_zero_pvalue():
    """Zero p-values are floored to the smallest positive p / 2 (matches R's behaviour)."""
    estimate = np.array([1.0, -1.0, 1.0])
    pvalue = np.array([0.0, 0.0, 1e-50])
    z = _zscores_from_signed_pvalues(estimate, pvalue)
    assert np.isfinite(z).all()
    assert z[0] > 20
    assert z[1] < -20
    assert z[2] > 20


def test_pvals_from_zscores_inverts_signed_log10_pvalues():
    estimate = np.array([1.0, -1.0, 1.0, -1.0])
    pvalue = np.array([2e-10, 2e-10, 0.4, 0.4])
    z = _zscores_from_signed_pvalues(estimate, pvalue)
    np.testing.assert_allclose(Dialogue._pvals_from_zscores(z), [1e-10, 1 - 1e-10, 0.2, 0.8])
    np.testing.assert_allclose(Dialogue._pvals_from_zscores(-z), [1 - 1e-10, 1e-10, 0.8, 0.2])


def test_iterative_nnls_recovers_positive_weights():
    """Each rank bucket needs >= minimum_features (default 5) entries to be fit, matching R's gating."""
    rng = np.random.default_rng(8)
    n = 200
    n_high = 6
    n_low = 6
    n_feat = n_high + n_low
    X = rng.normal(0, 1, (n, n_feat))
    true_coef = np.concatenate([np.array([2.0, 1.5, 0.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0])])
    y = X @ true_coef + rng.normal(0, 0.05, n)
    rank = np.concatenate([np.full(n_high, 1.0), np.full(n_low, 0.5)])
    coef = _iterative_nnls(X, y, rank)
    assert (coef >= 0).all()
    assert coef[0] > 1.0
    assert coef[1] > 1.0
    fit = X @ coef
    assert np.corrcoef(fit, y)[0, 1] > 0.95


def test_hlm_pvalue_per_row_detects_planted_signal():
    rng = np.random.default_rng(9)
    n_samples = 6
    n_cells_per_sample = 30
    n = n_samples * n_cells_per_sample
    sample = np.repeat([f"S{i}" for i in range(n_samples)], n_cells_per_sample)
    sample_re = rng.normal(0, 1.0, n_samples).repeat(n_cells_per_sample)
    cellQ = rng.normal(0, 1, n)
    signal = rng.normal(0, 1, n)
    score = signal * 1.5 + sample_re + cellQ * 0.3 + rng.normal(0, 0.5, n)
    noise = rng.normal(0, 1, n)
    expression = np.vstack([signal, noise])
    covariates = pd.DataFrame({"cellQ": cellQ})
    res = _hlm_pvalue_per_row(expression, score, covariates, sample)
    assert res["pvalue"].iloc[0] < 1e-5
    assert res["pvalue"].iloc[1] > 0.05
    assert res["estimate"].iloc[0] > 0.5


def test_hlm_pvalue_per_row_matches_statsmodels_reml():
    rng = np.random.default_rng(1)
    sample = np.repeat([f"S{i}" for i in range(12)], [4, 9, 30, 12, 50, 20, 7, 15, 25, 3, 40, 10])
    codes = pd.factorize(sample)[0]
    cellQ = rng.normal(size=sample.size)
    expression = rng.normal(size=(3, 12))[:, codes]
    score = 0.5 * expression[0] + rng.normal(size=12)[codes] + 0.3 * cellQ + rng.normal(size=sample.size)
    res = _hlm_pvalue_per_row(expression, score, pd.DataFrame({"cellQ": cellQ}), sample)
    for i, x in enumerate(expression):
        exog = np.column_stack([np.ones(sample.size), x, cellQ])
        fit = MixedLM(score, exog, sample).fit(method="bfgs", reml=True, gtol=1e-12)
        np.testing.assert_allclose(res.iloc[i][["estimate", "std_error"]], [fit.params[1], fit.bse[1]], rtol=1e-3)


def test_hlm_pvalue_per_row_matches_lmertest():
    """Reference values from lmerTest 3.2.1 (REML, Satterthwaite) on this exact data."""
    rng = np.random.default_rng(7)
    sample = np.repeat(["S1", "S2", "S3", "S4", "S5", "S6"], [5, 8, 6, 9, 7, 5])
    codes = pd.factorize(sample)[0]
    cellQ = rng.normal(size=sample.size)
    x_sample = rng.normal(size=6)[codes]
    x_cell = rng.normal(size=sample.size)
    score = rng.normal(size=6)[codes] + 0.4 * x_sample + 0.3 * cellQ + rng.normal(size=sample.size)
    res = _hlm_pvalue_per_row(np.vstack([x_sample, x_cell]), score, pd.DataFrame({"cellQ": cellQ}), sample)
    expected = np.array(
        [
            [-0.23178258461, 0.212526472392, 4.42203911505, 0.331273991831],
            [-0.00653992517124, 0.192734565056, 36.7119800228, 0.973114968453],
        ]
    )
    np.testing.assert_allclose(res[["estimate", "std_error", "df", "pvalue"]].to_numpy(), expected, rtol=1e-5)


def test_hlm_pvalue_per_row_handles_degenerate_row():
    n = 30
    sample = np.repeat(["A", "B", "C"], n // 3)
    expression = np.full((2, n), 2.0)
    expression[1] = np.arange(n) / n
    covariates = pd.DataFrame({"cellQ": np.linspace(0, 1, n)})
    score = np.linspace(-1, 1, n)
    res = _hlm_pvalue_per_row(expression, score, covariates, sample)
    assert res.shape == (2, 4)
    assert res.loc["gene_0"].isna().all()


def _preprocess_dialogue_adata(adata: ad.AnnData) -> ad.AnnData:
    """Same preprocessing as the docstrings: PCA, drop a sparse celltype, keep samples with all remaining types."""
    sc.pp.pca(adata, n_comps=15, rng=0)
    adata = adata[require_frame(adata.obs)["cell.subtypes"] != "CD8+ IL17+"].copy()
    obs = require_frame(adata.obs)
    isecs = pd.crosstab(obs["cell.subtypes"], obs["sample"])
    keep_pts = list(isecs.loc[:, (isecs > 3).sum(axis=0) == isecs.shape[0]].columns.values)
    adata = adata[require_frame(adata.obs)["sample"].isin(keep_pts), :].copy()
    adata.obs["cell.subtypes"] = adata.obs["cell.subtypes"].astype("category").cat.remove_unused_categories()
    return adata


def _new_dialogue() -> pt.tl.Dialogue:
    """Fast-config Dialogue instance used by every end-to-end test."""
    return pt.tl.Dialogue(
        celltype_key="cell.subtypes",
        sample_key="sample",
        cell_quality_key="cellQ",
        n_programs=3,
        n_components=15,
        n_genes_per_signature=10,
        n_permutations=20,
        rng=1234,
    )


@pytest.fixture(scope="module")
def fitted_dialogue() -> ad.AnnData:
    """Run the full pipeline once on ``dialogue_example`` and share the result across every end-to-end test."""
    adata = _preprocess_dialogue_adata(pt.ds.dialogue_example())
    dl = _new_dialogue()
    dl.fit_programs(adata)
    dl.test_celltype_pairs(adata)
    dl.refine_scores(adata)
    return adata


def test_fit_programs_populates_uns(fitted_dialogue):
    state = fitted_dialogue.uns["dialogue"]
    for key in (
        "weights",
        "weights_index",
        "pseudobulk_features",
        "empirical_pvalues",
        "cca_correlations_R",
        "cca_correlations_P",
        "program_celltypes",
        "program_signatures",
        "cell_type_order",
        "shared_samples",
        "params",
    ):
        assert key in state, f"missing dialogue state key: {key}"
    assert "X_dialogue_cca" in fitted_dialogue.obsm
    assert fitted_dialogue.obsm["X_dialogue_cca"].shape[1] == 3
    assert np.isnan(fitted_dialogue.obsm["X_dialogue_cca"]).sum() == 0


def test_fit_programs_first_program_is_significant(fitted_dialogue):
    """MCP1 is the clearest cross-celltype signal in the dialogue_example dataset."""
    emp = fitted_dialogue.uns["dialogue"]["empirical_pvalues"]
    assert (emp.loc["MCP1"] < 0.1).all(), f"MCP1 empirical p > 0.1: {emp.loc['MCP1'].to_dict()}"


def test_full_pipeline_populates_obsm_and_obs(fitted_dialogue):
    state = fitted_dialogue.uns["dialogue"]
    assert "X_dialogue" in fitted_dialogue.obsm
    assert "X_dialogue_cca" in fitted_dialogue.obsm
    assert fitted_dialogue.obsm["X_dialogue"].shape[1] == 3
    assert not np.isnan(fitted_dialogue.obsm["X_dialogue"]).any()
    for i in range(3):
        col = f"mcp_{i}"
        assert col in fitted_dialogue.obs.columns
        np.testing.assert_allclose(fitted_dialogue.obs[col].to_numpy(), fitted_dialogue.obsm["X_dialogue"][:, i])
    assert set(state["gene_pvalues"].keys()) == set(state["cell_type_order"])
    assert set(state["pair_results"].keys()) >= {"CD8+ IELs_CD8+ LP", "Macrophages_TA2"}


def test_full_pipeline_refined_signatures_have_content(fitted_dialogue):
    sigs = fitted_dialogue.uns["dialogue"]["program_gene_signatures"]
    for program in ("MCP1", "MCP3"):
        for ct, info in sigs[program].items():
            assert len(info["up"]) + len(info["down"]) > 0, f"{program}/{ct} signature is empty"


def test_dense_matches_sparse_full_pipeline():
    """The whole pipeline on dense and sparse ``adata.X`` must produce identical refined scores and weights."""
    raw = _preprocess_dialogue_adata(pt.ds.dialogue_example())
    dense = raw.copy()
    sparse_ad = raw.copy()
    sparse_ad.X = sparse.csr_matrix(require_matrix(sparse_ad.X))
    for ad_input in (dense, sparse_ad):
        dl = _new_dialogue()
        dl.fit_programs(ad_input)
        dl.test_celltype_pairs(ad_input)
        dl.refine_scores(ad_input)
    np.testing.assert_allclose(
        require_dense(dense.obsm["X_dialogue"]), require_dense(sparse_ad.obsm["X_dialogue"]), atol=1e-7
    )
    np.testing.assert_allclose(
        require_dense(dense.obsm["X_dialogue_cca"]), require_dense(sparse_ad.obsm["X_dialogue_cca"]), atol=1e-7
    )
    for ct in dense.uns["dialogue"]["cell_type_order"]:
        np.testing.assert_allclose(
            dense.uns["dialogue"]["weights"][ct], sparse_ad.uns["dialogue"]["weights"][ct], atol=1e-7
        )


def test_fit_programs_raises_on_too_few_samples():
    raw = _preprocess_dialogue_adata(pt.ds.dialogue_example())
    keep = list(raw.obs["sample"].cat.categories[:2])
    a = raw[require_frame(raw.obs)["sample"].isin(keep)].copy()
    a.obs["sample"] = a.obs["sample"].astype("category").cat.remove_unused_categories()
    with pytest.raises(ValueError):
        _new_dialogue().fit_programs(a)


def test_get_program_genes(fitted_dialogue):
    dl = _new_dialogue()
    per_ct = dl.get_program_genes(fitted_dialogue, program="MCP1", celltype="CD8+ IELs")
    assert "up" in per_ct and "down" in per_ct
    intersected = dl.get_program_genes(fitted_dialogue, program="MCP1")
    assert "up" in intersected and "down" in intersected


def test_find_extreme_score_genes_returns_rank_tables(fitted_dialogue):
    res = _new_dialogue().find_extreme_score_genes(fitted_dialogue, program="MCP1", fraction=0.1)
    assert isinstance(res, dict)
    assert any(isinstance(df, pd.DataFrame) and not df.empty for df in res.values())


def test_test_phenotype_association_returns_zscore_table(fitted_dialogue):
    adata = fitted_dialogue.copy()
    z = _new_dialogue().test_phenotype_association(adata, condition_key="pathology")
    assert isinstance(z, pd.DataFrame)
    assert z.shape == (len(adata.uns["dialogue"]["cell_type_order"]) + 1, 3)
    assert z.index[-1] == "All"
    assert "phenotype_zscores" in adata.uns["dialogue"]
