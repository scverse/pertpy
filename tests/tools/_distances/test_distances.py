import numpy as np
import pytest
import scanpy as sc
from anndata import AnnData
from fast_array_utils.conv import to_dense
from pandas import DataFrame, Series
from pytest import fixture, mark

import pertpy as pt
from pertpy._types import require_frame, require_matrix
from pertpy.tools._distances._distances import Distance, Metric

actual_distances: tuple[Metric, ...] = (
    # Euclidean distances and related
    "euclidean",
    "mean_absolute_error",
    "mean_pairwise",
    "mse",
    "edistance",
    # Other
    "cosine_distance",
    "kendalltau_distance",
    "mmd",
    "pearson_distance",
    "spearman_distance",
    "t_test",
    "wasserstein",
    "mahalanobis",
)
semi_distances: tuple[Metric, ...] = ("r2_distance", "sym_kldiv", "ks_test")
non_distances: tuple[Metric, ...] = ("classifier_proba",)
onesided_only: tuple[Metric, ...] = ("classifier_cp",)
pseudo_counts_distances: tuple[Metric, ...] = ("nb_ll",)
lognorm_counts_distances: tuple[Metric, ...] = ("mean_var_distribution",)
all_distances: tuple[Metric, ...] = (
    *actual_distances,
    *semi_distances,
    *non_distances,
    *lognorm_counts_distances,
    *pseudo_counts_distances,
    # *onesided_only,
)


@fixture
def adata(distance: Metric, rng: np.random.Generator) -> AnnData:
    low_subsample_distances = {
        "sym_kldiv",
        "t_test",
        "ks_test",
        "classifier_proba",
        "classifier_cp",
        "mahalanobis",
        "mean_var_distribution",
    }
    no_subsample_distances = {"mahalanobis"}  # mahalanobis only works on the full data without subsampling

    adata = pt.ds.distance_example()
    if distance not in no_subsample_distances:
        if distance in low_subsample_distances:
            adata = sc.pp.sample(adata, 0.1, copy=True, rng=0)
        else:
            adata = sc.pp.sample(adata, 0.001, copy=True, rng=0)

    adata = adata[:, rng.choice(adata.n_vars, 100, replace=False)].copy()

    X = require_matrix(adata.X)
    adata.layers["lognorm"] = X.copy()
    adata.layers["counts"] = np.round(to_dense(X)).astype(int)
    if "X_pca" not in adata.obsm:
        sc.pp.pca(adata, n_comps=5)
    if distance in lognorm_counts_distances:
        perturbation = require_frame(adata.obs)["perturbation"]
        groups = np.unique(perturbation)
        # KDE is slow, subset to 3 groups for speed up
        adata = adata[perturbation.isin(groups[0:3])].copy()

    return adata


@fixture
def distance_obj(distance: Metric) -> pt.tl.Distance:
    if distance in lognorm_counts_distances:
        return pt.tl.Distance(distance, layer_key="lognorm")
    if distance in pseudo_counts_distances:
        return pt.tl.Distance(distance, layer_key="counts")
    return pt.tl.Distance(distance, obsm_key="X_pca")


@fixture
def pairwise_distance(adata: AnnData, distance_obj: pt.tl.Distance) -> DataFrame | tuple[DataFrame, DataFrame]:
    return distance_obj.pairwise(adata, groupby="perturbation", show_progressbar=True)


@mark.parametrize("distance", actual_distances + semi_distances)
def test_distance_axioms(pairwise_distance: DataFrame, distance: Metric) -> None:
    del distance

    # This is equivalent to testing for a semimetric, defined as fulfilling all axioms except triangle inequality.
    # (M1) Definiteness
    assert all(np.diag(pairwise_distance.values) == 0)  # distance to self is 0

    # (M2) Positivity
    assert len(pairwise_distance) == np.sum(pairwise_distance.values == 0)  # distance to other is not 0
    assert all(pairwise_distance.values.flatten() >= 0)  # distance is non-negative

    # (M3) Symmetry
    assert np.sum(pairwise_distance.values - pairwise_distance.values.T) == 0


@mark.parametrize("distance", actual_distances)
def test_triangle_inequality(pairwise_distance: DataFrame, distance: Metric, rng: np.random.Generator) -> None:
    """Test if distances are well-defined in accordance with metric axioms
    (M4) Triangle inequality (we just probe this for a few random triplets)
    """
    if distance in {"mahalanobis", "wasserstein"}:
        pytest.skip("Some tests not well defined for triangle inequality")

    for _ in range(5):
        triplet = rng.choice(pairwise_distance.index, size=3, replace=False)
        assert (
            pairwise_distance.loc[triplet[0], triplet[1]] + pairwise_distance.loc[triplet[1], triplet[2]]
            >= pairwise_distance.loc[triplet[0], triplet[2]]
        )


@mark.parametrize("distance", all_distances)
def test_distance_layers(pairwise_distance: DataFrame, distance: Metric) -> None:
    del distance

    assert isinstance(pairwise_distance, DataFrame)
    assert pairwise_distance.columns.equals(pairwise_distance.index)
    assert np.sum(pairwise_distance.values - pairwise_distance.values.T) == 0  # symmetry


@mark.parametrize("distance", actual_distances + pseudo_counts_distances)
def test_distance_counts(adata: AnnData, distance: Metric) -> None:
    if distance == "mahalanobis":
        pytest.skip("covariance matrix is a singular matrix, not invertible")
    distance_obj = pt.tl.Distance(distance, layer_key="counts")
    df = distance_obj.pairwise(adata, groupby="perturbation")
    assert isinstance(df, DataFrame)
    assert df.columns.equals(df.index)
    assert np.sum(df.values - df.values.T) == 0


@mark.parametrize("distance", all_distances)
def test_mutually_exclusive_keys(distance: Metric) -> None:
    with pytest.raises(ValueError):
        _ = pt.tl.Distance(distance, layer_key="counts", obsm_key="X_pca")


@mark.parametrize("distance", actual_distances + semi_distances + non_distances)
def test_distance_output_type(distance: Metric, rng: np.random.Generator) -> None:
    # Test if distances are outputting floats
    Distance = pt.tl.Distance(distance)
    X = rng.normal(size=(50, 10))
    Y = rng.normal(size=(50, 10))
    d = Distance(X, Y)
    assert isinstance(d, float)


@mark.parametrize("distance", all_distances + onesided_only)
def test_distance_onesided(adata: AnnData, distance_obj: Distance, distance: Metric) -> None:
    del distance
    # Test consistency of one-sided distance results
    selected_group = adata.obs["perturbation"].unique()[0]
    df = distance_obj.onesided_distances(adata, groupby="perturbation", selected_group=selected_group)
    assert isinstance(df, Series)
    assert df.loc[selected_group] == 0  # distance to self is 0


def test_bootstrap_distance_output_type(rng: np.random.Generator) -> None:
    # Test if distances are outputting floats
    Distance = pt.tl.Distance(metric="edistance")
    X = rng.normal(size=(50, 10))
    Y = rng.normal(size=(50, 10))
    d = Distance.bootstrap(X, Y, n_bootstrap=3)
    assert hasattr(d, "mean")
    assert hasattr(d, "variance")


@mark.parametrize("distance", ["edistance"])
def test_bootstrap_distance_pairwise(adata: AnnData, distance: Metric) -> None:
    # Test consistency of pairwise distance results
    Distance = pt.tl.Distance(distance, obsm_key="X_pca")
    bootstrap_output = Distance.pairwise(adata, groupby="perturbation", bootstrap=True, n_bootstrap=3)

    assert isinstance(bootstrap_output, tuple)

    mean = bootstrap_output[0]
    var = bootstrap_output[1]

    assert mean.columns.equals(mean.index)
    assert np.sum(mean.values - mean.values.T) == 0  # symmetry
    assert np.sum(var.values - var.values.T) == 0  # symmetry


@mark.parametrize("distance", ["edistance"])
def test_bootstrap_distance_onesided(adata: AnnData, distance: Metric) -> None:
    # Test consistency of one-sided distance results
    selected_group = adata.obs["perturbation"].unique()[0]
    Distance = pt.tl.Distance(distance, obsm_key="X_pca")
    bootstrap_output = Distance.onesided_distances(
        adata,
        groupby="perturbation",
        selected_group=selected_group,
        bootstrap=True,
        n_bootstrap=3,
    )

    assert isinstance(bootstrap_output, tuple)


def test_compare_distance(rng: np.random.Generator) -> None:
    X = rng.normal(size=(50, 10))
    Y = rng.normal(size=(50, 10))
    C = rng.normal(size=(50, 10))
    Distance = pt.tl.Distance()
    res_simple = Distance.compare_distance(X, Y, C, mode="simple")
    assert isinstance(res_simple, float)
    res_scaled = Distance.compare_distance(X, Y, C, mode="scaled")
    assert isinstance(res_scaled, float)
    with pytest.raises(ValueError):
        Distance.compare_distance(X, Y, C, mode="new_mode")  # ty: ignore[invalid-argument-type]


def test_ks_test_matches_scipy(rng: np.random.Generator) -> None:
    from scipy.stats import kstest

    X = rng.poisson(1.0, size=(40, 8)).astype(float)
    Y = rng.poisson(1.5, size=(70, 8)).astype(float)
    expected = np.mean([kstest(X[:, i], Y[:, i]).statistic for i in range(X.shape[1])])
    assert pt.tl.Distance("ks_test")(X, Y) == pytest.approx(expected, rel=1e-12)


def test_edistance_from_precomputed_matches_block_means(rng: np.random.Generator) -> None:
    from sklearn.metrics import pairwise_distances

    P = pairwise_distances(rng.normal(size=(60, 5)))
    idx = rng.random(60) < 0.3
    expected = 2 * P[idx][:, ~idx].mean() - P[idx][:, idx].mean() - P[~idx][:, ~idx].mean()
    edistance = pt.tl.Distance("edistance").metric_fct
    assert edistance.from_precomputed(P, idx) == pytest.approx(expected, rel=1e-12)
    assert edistance.from_precomputed(P, ~idx, total=P.sum()) == pytest.approx(expected, rel=1e-12)


@mark.parametrize("counts", [[0] * 97 + [2, 3, 3], [0, 1, 4, 9, 2, 0, 0, 15, 1, 3]])
def test_nb_ll_fits_maximum_likelihood_size(counts: list[int]) -> None:
    from scipy.optimize import minimize_scalar
    from scipy.stats import nbinom

    from pertpy.tools._distances._distances import _nb_size_mle

    x = np.array(counts)

    def neg_log_likelihood(log_size: float) -> float:
        size = np.exp(log_size)
        return -nbinom.logpmf(x, size, size / (size + x.mean())).sum()

    expected = np.exp(minimize_scalar(neg_log_likelihood, bounds=(-10, 10), options={"xatol": 1e-10}).x)
    assert _nb_size_mle(x) == pytest.approx(expected, rel=1e-6)
    assert np.isnan(_nb_size_mle(np.array([1, 2, 1, 2])))
