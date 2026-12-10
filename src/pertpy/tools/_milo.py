from __future__ import annotations

import contextlib
import io
import random
import re
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Literal, Optional, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scanpy_v1_plotting as sc_pl
import seaborn as sns
from anndata import AnnData
from anndata.acc import A
from fast_array_utils.conv import to_dense
from mudata import MuData
from scverse_misc import Deprecation, deprecated, deprecated_arg

from pertpy._compat import _int_seed, _is_legacy, _transition_to_rng
from pertpy._doc import _doc_params, doc_common_plot_args
from pertpy._logger import logger
from pertpy._types import CSBase, RNGLike, SeedLike, cast_dense, cast_frame, cast_matrix
from pertpy.tools._milo_glmm import fit_nb_glmm_nhoods, log_cpm
from pertpy.tools._mixed_models import parse_random_effects, random_effect_matrices

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap
    from matplotlib.figure import Figure
    from numpy.typing import ArrayLike

from scipy.linalg import null_space, solve
from scipy.sparse import coo_matrix, csr_matrix, issparse, spmatrix
from scipy.stats import chi2, false_discovery_control, rankdata


def _contrast_vector(columns: list[str], model_contrasts: str, reference_levels: Collection[str] = ()) -> np.ndarray:
    """Turn an R style contrast such as ``conditionB-conditionA`` into weights over formulaic design columns.

    Formulaic names a coefficient ``condition[T.B]`` where R names it ``conditionB``, so the columns are matched on their R spelling.
    A term naming a reference level in ``reference_levels`` has no coefficient under treatment coding and weighs zero.
    """
    r_names = {column.replace("[T.", "").replace("[", "").replace("]", ""): column for column in columns}
    weights = pd.Series(0.0, index=columns)
    for sign, term in re.findall(r"([+-]?)\s*([^+-]+)", model_contrasts):
        name = term.strip()
        if name in r_names:
            weights[r_names[name]] += -1.0 if sign == "-" else 1.0
        elif name not in reference_levels:
            raise ValueError(
                f"Contrast term {name!r} does not match any coefficient of the design. Available: {sorted(r_names)}."
            )
    return weights.to_numpy()


def _check_residual_df(design_matrix: ArrayLike, design: str) -> None:
    """Reject designs that leave no residual degrees of freedom.

    Dispersions are not estimable without replication, which makes the solvers either fail deep inside R or return meaningless results.
    """
    matrix = np.asarray(design_matrix, dtype=float)
    n_samples = matrix.shape[0]
    rank = int(np.linalg.matrix_rank(matrix)) if n_samples else 0
    if n_samples > rank:
        return
    raise ValueError(
        f"Design {design!r} estimates {rank} coefficients from {n_samples} samples, leaving no residual degrees of freedom "
        "to estimate the dispersion. Differential abundance testing needs replicate samples per condition -- "
        "`sample_col` must identify biological replicates rather than the conditions themselves."
    )


def _weighted_bh(pvalues: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Density-weighted Benjamini-Hochberg adjustment (Cydar/Milo style).

    NaN p-values are passed through; infinite weights are treated as zero.
    """
    pvalues = np.asarray(pvalues, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights = np.where(np.isinf(weights), 0.0, weights)
    out = np.full_like(pvalues, np.nan)
    keep = ~np.isnan(pvalues)
    if not keep.any():
        return out
    p = pvalues[keep]
    w = weights[keep]
    o = np.argsort(p)
    p_sorted = p[o]
    w_sorted = w[o]
    adj_rev = (w.sum() * p_sorted / np.cumsum(w_sorted))[::-1]
    adj = np.minimum.accumulate(adj_rev)[::-1]
    adj = np.minimum(adj, 1.0)
    final = np.empty_like(p)
    final[o] = adj
    out[keep] = final
    return out


def _tmm_factors(
    counts: np.ndarray, lib_size: np.ndarray, *, log_ratio_trim: float = 0.3, sum_trim: float = 0.05
) -> np.ndarray:
    """TMM normalisation factors of a features x samples count matrix, ported from ``calcNormFactors`` of edgeR."""
    counts = np.asarray(counts, dtype=float)
    counts = counts[(counts > 0).any(axis=1)]
    lib_size = np.asarray(lib_size, dtype=float)
    n_samples = counts.shape[1]
    if counts.shape[0] == 0 or n_samples == 1:
        return np.ones(n_samples)

    upper_quartiles = np.quantile(counts, 0.75, axis=0) / lib_size
    if np.median(upper_quartiles) < 1e-20:
        ref = int(np.argmax(np.sqrt(counts).sum(axis=0)))
    else:
        ref = int(np.argmin(np.abs(upper_quartiles - upper_quartiles.mean())))

    factors = np.ones(n_samples)
    for i in range(n_samples):
        with np.errstate(divide="ignore", invalid="ignore"):
            obs, reference = counts[:, i] / lib_size[i], counts[:, ref] / lib_size[ref]
            log_ratio = np.log2(obs / reference)
            abs_expr = (np.log2(obs) + np.log2(reference)) / 2
            variance = (lib_size[i] - counts[:, i]) / lib_size[i] / counts[:, i]
            variance += (lib_size[ref] - counts[:, ref]) / lib_size[ref] / counts[:, ref]
        finite = np.isfinite(log_ratio) & np.isfinite(abs_expr)
        log_ratio, abs_expr, variance = log_ratio[finite], abs_expr[finite], variance[finite]
        if log_ratio.size == 0 or np.max(np.abs(log_ratio)) < 1e-6:
            continue
        n = log_ratio.size
        lo_ratio, lo_expr = np.floor(n * log_ratio_trim) + 1, np.floor(n * sum_trim) + 1
        rank_ratio, rank_expr = rankdata(log_ratio), rankdata(abs_expr)
        keep = (rank_ratio >= lo_ratio) & (rank_ratio <= n + 1 - lo_ratio)
        keep &= (rank_expr >= lo_expr) & (rank_expr <= n + 1 - lo_expr)
        with np.errstate(invalid="ignore"):
            log_factor = np.sum(log_ratio[keep] / variance[keep]) / np.sum(1 / variance[keep])
        factors[i] = 2 ** np.nan_to_num(log_factor)
    return factors / np.exp(np.mean(np.log(factors)))


def _closest_to_median(X: np.ndarray, indptr: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """For every row of a CSR pattern, the column whose position in ``X`` is closest to the median position of all its columns.

    Distances are computed like ``sklearn.metrics.pairwise.euclidean_distances``, which rounds them to float32 for float32 input, so that ties resolve to the same column.
    """
    closest = np.empty(len(indptr) - 1, dtype=np.int64)
    sizes = np.diff(indptr)
    for size in np.unique(sizes):
        same_size = np.flatnonzero(sizes == size)
        for rows in np.array_split(same_size, -(-same_size.size // 1024)):
            neighbours = indices[indptr[rows, None] + np.arange(size)]
            X_nn = X[neighbours]
            median = np.median(X_nn, axis=1).astype(np.float64)
            X_nn = X_nn.astype(np.float64)
            distances = -2 * (X_nn @ median[..., None])[..., 0]
            distances += np.einsum("mkd,mkd->mk", X_nn, X_nn)
            distances += np.einsum("md,md->m", median, median)[:, None]
            distances = distances.astype(np.float32 if X.dtype == np.float32 else np.float64)
            closest[rows] = neighbours[np.arange(len(rows)), np.sqrt(np.maximum(distances, 0)).argmin(axis=1)]
    return closest


def _nb_irls(
    counts: np.ndarray,
    size_factors: np.ndarray,
    design: np.ndarray,
    dispersions: np.ndarray,
    *,
    min_mu: float = 1e-6,
    beta_tol: float = 1e-8,
    max_beta: float = 30,
    maxiter: int = 250,
) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and unthresholded means of the ``irls_solver`` fits of pydeseq2 to every row of ``counts``, iterated jointly.

    Rows on which the iterations diverge are refit by ``irls_solver`` itself, which hands them over to L-BFGS-B.
    """
    from pydeseq2.distributions import nb_nll
    from pydeseq2.glm import irls_solver

    n_rows, n_coefs = counts.shape[0], design.shape[1]
    if np.linalg.matrix_rank(design) == n_coefs:
        q, r = np.linalg.qr(design)
        beta = solve(r, q.T @ np.log(counts / size_factors + 0.1).T).T
    else:
        beta = np.zeros((n_rows, n_coefs))
        beta[:, 0] = np.log(counts / size_factors).mean(axis=1)
    mu = np.maximum(size_factors * np.exp(beta @ design.T), min_mu)
    deviance = np.full(n_rows, 1000.0)
    ridge = np.diag(np.repeat(1e-6, n_coefs))
    active = np.arange(n_rows)
    diverged = np.zeros(n_rows, dtype=bool)
    for iteration in range(1, maxiter + 1):
        if active.size == 0:
            break
        y, m, dispersion = counts[active], mu[active], dispersions[active]
        weights = m / (1.0 + m * dispersion[:, None])
        z = np.log(m / size_factors) + (y - m) / m
        hessian = (design.T * weights[:, None, :]) @ design + ridge
        beta_hat = solve(hessian, ((weights * z) @ design)[..., None], assume_a="pos")[..., 0]
        diverging = (np.abs(beta_hat) > max_beta).any(axis=1) | (iteration >= maxiter)
        diverged[active[diverging]] = True
        active, beta_hat, dispersion = active[~diverging], beta_hat[~diverging], dispersion[~diverging]
        beta[active] = beta_hat
        mu[active] = np.maximum(size_factors * np.exp(beta_hat @ design.T), min_mu)
        previous = deviance[active]
        deviance[active] = -2 * nb_nll(counts[active].T, mu[active].T, dispersion)
        active = active[np.abs(deviance[active] - previous) / (np.abs(deviance[active]) + 0.1) > beta_tol]
    mu = size_factors * np.exp(beta @ design.T)
    for row in np.flatnonzero(diverged):
        beta[row], mu[row], *_ = irls_solver(counts[row], size_factors, design, dispersions[row], min_mu=min_mu)
    return beta, mu


def _nb_lrt(
    counts: np.ndarray,
    lib_size: np.ndarray,
    design: np.ndarray,
    contrast: np.ndarray,
    dispersions: np.ndarray,
    *,
    prior_count: float = 0.125,
) -> tuple[np.ndarray, np.ndarray]:
    """Log2 fold change of ``contrast`` and its negative binomial likelihood ratio test p-value for every neighbourhood.

    Like the test of edgeR in R Milo and unlike a Wald test, a likelihood ratio test keeps its power in neighbourhoods that a group barely populates.
    The fits therefore drop the floor of 0.5 that pydeseq2 puts on fitted means, which would cap the fold change in exactly those neighbourhoods.
    As in edgeR, the fold change comes from a refit with ``prior_count`` added in proportion to the library sizes, which keeps it finite when a group has no cells.
    """
    from pydeseq2.distributions import nb_nll

    reduced = design @ null_space(contrast[None, :])
    prior = prior_count * lib_size / lib_size.mean()
    _, mu_full = _nb_irls(counts, lib_size, design, dispersions)
    _, mu_reduced = _nb_irls(counts, lib_size, reduced, dispersions)
    statistic = 2 * (nb_nll(counts.T, mu_reduced.T, dispersions) - nb_nll(counts.T, mu_full.T, dispersions))
    shrunk, _ = _nb_irls(counts + prior, lib_size + 2 * prior, design, dispersions)
    return shrunk @ contrast / np.log(2), chi2.sf(np.maximum(statistic, 0), df=1)


class Milo:
    """Python implementation of Milo."""

    def load(
        self,
        input: AnnData,
        feature_key: str = "rna",
    ) -> MuData:
        """Prepare a MuData object for subsequent processing.

        Args:
            input: AnnData
            feature_key: Key to store the cell-level AnnData object in the MuData object

        Returns:
            :class:`mudata.MuData` object with original AnnData.

        Examples:
            >>> import pertpy as pt
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)

        """
        mdata = MuData({feature_key: input, "milo": AnnData()})

        return mdata

    @_transition_to_rng("seed", 0)
    def make_nhoods(
        self,
        data: AnnData | MuData,
        *,
        neighbors_key: str | None = None,
        feature_key: str = "rna",
        prop: float = 0.1,
        rng: SeedLike | RNGLike | None = None,
        copy: bool = False,
    ):
        """Randomly sample vertices on a KNN graph to define neighbourhoods of cells.

        The set of neighborhoods get refined by computing the median profile for the neighbourhood in reduced dimensional space
        and by selecting the nearest vertex to this position.
        Thus, multiple neighbourhoods may be collapsed to prevent over-sampling the graph space.

        Args:
            data: AnnData object with KNN graph defined in `obsp` or MuData object with a modality with KNN graph defined in `obsp`
            neighbors_key: The key in `adata.obsp` or `mdata[feature_key].obsp` to use as KNN graph.
               If not specified, `make_nhoods` looks at `.obsp['connectivities']` for connectivities.
               If specified, looks at `.obsp[.uns[neighbors_key]['connectivities_key']]` for connectivities.
            feature_key: If input data is MuData, specify key to cell-level AnnData object.
            prop: Fraction of cells to sample for neighbourhood index search.
            rng: Seed or random number generator for cell sampling.
            copy: Determines whether a copy of the `adata` is returned.

        Returns:
            If `copy=True`, returns the copy of `adata` with the result in `.obs`, `.obsm`, and `.uns`.
            Otherwise:

            nhoods: :class:`scipy.sparse.csr_matrix` in `adata.obsm['nhoods']`.
            A binary matrix of cell to neighbourhood assignments, in which every index cell belongs to its own neighbourhood.
            Neighbourhoods in the columns are ordered by the order of the index cell in adata.obs_names

            nhood_ixs_refined: pandas.Series in `adata.obs['nhood_ixs_refined']`.
            A boolean indicating whether a cell is an index for a neighbourhood

            nhood_kth_distance: pandas.Series in `adata.obs['nhood_kth_distance']`.
            The distance to the kth nearest neighbour for each index cell (used for SpatialFDR correction)

            nhood_neighbors_key: `adata.uns["nhood_neighbors_key"]`
            KNN graph key, used for neighbourhood construction

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])

        """
        if isinstance(data, MuData):
            adata = data[feature_key]
        if isinstance(data, AnnData):
            adata = data
        if copy:
            adata = adata.copy()

        # Get reduced dim used for KNN graph
        if neighbors_key is None:
            try:
                use_rep = adata.uns["neighbors"]["params"]["use_rep"]
            except KeyError:
                logger.warning("Using X_pca as default embedding")
                use_rep = "X_pca"
            try:
                knn_graph = adata.obsp["connectivities"].copy()  # type: ignore[union-attr]
            except KeyError:
                logger.error('No "connectivities" slot in adata.obsp -- please run scanpy.pp.neighbors(adata) first')
                raise
        else:
            try:
                use_rep = adata.uns[neighbors_key]["params"]["use_rep"]
            except KeyError:
                logger.warning("Using X_pca as default embedding")
                use_rep = "X_pca"
            knn_graph = adata.obsp[adata.uns[neighbors_key]["connectivities_key"]].copy()  # type: ignore[union-attr]

        X_dimred = cast_dense(adata.obsm[use_rep])
        n_ixs = int(np.round(adata.n_obs * prop))
        knn_graph[knn_graph != 0] = 1
        if _is_legacy(rng):
            random_vertices = random.Random(_int_seed(rng)).sample(range(adata.n_obs), k=n_ixs)
        else:
            random_vertices = np.random.default_rng(rng).choice(adata.n_obs, size=n_ixs, replace=False).tolist()
        random_vertices.sort()
        ixs_nn = knn_graph[random_vertices, :]
        non_zero_rows, non_zero_cols = ixs_nn.nonzero()
        # nonzero() returns row indices sorted, so each vertex's neighbours are a contiguous slice
        row_bounds = np.searchsorted(non_zero_rows, np.arange(len(random_vertices) + 1))
        refined_vertices = _closest_to_median(X_dimred, row_bounds, non_zero_cols)

        refined_vertices = np.unique(refined_vertices)
        refined_vertices.sort()

        knn_graph.setdiag(1)  # type: ignore[union-attr]
        nhoods = knn_graph[:, refined_vertices]
        adata.obsm["nhoods"] = nhoods

        # Add ixs to adata
        adata.obs["nhood_ixs_random"] = adata.obs_names.isin(adata.obs_names[random_vertices])
        adata.obs["nhood_ixs_refined"] = adata.obs_names.isin(adata.obs_names[refined_vertices])
        adata.obs["nhood_ixs_refined"] = adata.obs["nhood_ixs_refined"].astype("int")  # type: ignore[assignment]
        adata.obs["nhood_ixs_random"] = adata.obs["nhood_ixs_random"].astype("int")  # type: ignore[assignment]
        adata.uns["nhood_neighbors_key"] = neighbors_key
        # Store distance to K-th nearest neighbor (used for spatial FDR correction)
        knn_dists = (
            adata.obsp["distances"] if neighbors_key is None else adata.obsp[adata.uns[neighbors_key]["distances_key"]]
        )

        nhood_ixs = adata.obs["nhood_ixs_refined"] == 1
        dist_mat = knn_dists[np.asarray(nhood_ixs), :]
        k_distances = dist_mat.max(1).toarray().ravel()  # type: ignore[arg-type, union-attr]
        adata.obs["nhood_kth_distance"] = 0
        adata.obs["nhood_kth_distance"] = adata.obs["nhood_kth_distance"].astype(float)  # type: ignore[assignment]
        adata.obs.loc[adata.obs["nhood_ixs_refined"] == 1, "nhood_kth_distance"] = k_distances  # type: ignore[union-attr]

        if copy:
            return adata

    def count_nhoods(
        self,
        data: AnnData | MuData,
        sample_col: str,
        feature_key: str = "rna",
    ):
        """Builds a sample-level AnnData object storing the matrix of cell counts per sample per neighbourhood.

        Args:
            data: AnnData object with neighbourhoods defined in `obsm['nhoods']` or MuData object with a modality with neighbourhoods defined in `obsm['nhoods']`
            sample_col: Column in adata.obs that contains sample information
            feature_key: If input data is MuData, specify key to cell-level AnnData object.

        Returns:
            MuData object storing the original (i.e. rna) AnnData in `mudata[feature_key]`
            and the compositional anndata storing the neighbourhood cell counts in `mudata['milo']`.
            Here:
            - `mudata['milo'].obs_names` are samples (defined from `adata.obs['sample_col']`)
            - `mudata['milo'].var_names` are neighbourhoods
            - `mudata['milo'].X` is the matrix counting the number of cells from each
            sample in each neighbourhood

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")

        """
        if isinstance(data, MuData):
            adata = data[feature_key]
        if isinstance(data, AnnData):
            adata = data
        if isinstance(adata, AnnData):
            try:
                nhoods = adata.obsm["nhoods"]
            except KeyError:
                logger.error('Cannot find "nhoods" slot in adata.obsm -- please run milopy.make_nhoods(adata)')
                raise
        # Make nhood abundance matrix
        sample_dummies = pd.get_dummies(adata.obs[sample_col])  # type: ignore[arg-type]
        all_samples = sample_dummies.columns
        nhood_count_mat = csr_matrix(nhoods).T.dot(csr_matrix(sample_dummies.values))  # type: ignore[arg-type]
        sample_obs = pd.DataFrame(index=all_samples)
        sample_adata = AnnData(X=nhood_count_mat.T, obs=sample_obs)
        sample_adata.uns["sample_col"] = sample_col
        # Save nhood index info
        obs = adata.obs
        sample_adata.var["index_cell"] = adata.obs_names[obs["nhood_ixs_refined"] == 1]  # type: ignore[index]
        sample_adata.var["kth_distance"] = obs.loc[obs["nhood_ixs_refined"] == 1, "nhood_kth_distance"].values  # type: ignore[index, union-attr]

        if isinstance(data, MuData):
            data.mod["milo"] = sample_adata
            return data
        else:
            milo_mdata = MuData({feature_key: adata, "milo": sample_adata})
            return milo_mdata

    @deprecated_arg(
        "subset_samples",
        Deprecation(
            "1.1.0",
            "subset_samples is buggy in edge cases and will be removed. "
            "Specify the comparison via `model_contrasts` instead, or subset cells before building the kNN graph.",
        ),
    )
    def da_nhoods(
        self,
        mdata: MuData,
        *,
        design: str,
        model_contrasts: str | None = None,
        subset_samples: list[str] | None = None,
        add_intercept: bool = True,
        feature_key: str = "rna",
        reml: bool = True,
        max_iter: int = 50,
        tol: float = 1e-5,
        solver: Literal["edger", "pydeseq2"] = "pydeseq2",
    ):
        """Performs differential abundance testing on neighbourhoods using QLF test implementation as implemented in edgeR.

        A random intercept in the design switches to a negative binomial mixed model, which accounts for repeated measurements of the same donor, batch or timepoint instead of treating every sample as independent.

        The design must leave residual degrees of freedom, so there have to be more samples than coefficients.
        Testing one sample per condition raises a `ValueError` because the dispersion is then not estimable.

        Args:
            mdata: MuData object
            design: Formula for the test, following glm syntax from R (e.g. '~ condition').
                    Terms should be columns in `milo_mdata[feature_key].obs`.
                    Random intercepts follow the `(1 | variable)` syntax of R Milo (e.g. '~ condition + (1 | donor)') and fit a mixed model.
            model_contrasts: A string vector that defines the contrasts used to perform DA testing, following glm syntax from R (e.g. "conditionDisease - conditionControl").
                             If no contrast is specified (default), then the last categorical level in condition of interest is used as the test group.
            subset_samples: subset of samples (obs in `milo_mdata['milo']`) to use for the test.
            add_intercept: whether to include an intercept in the model. If False, this is equivalent to adding + 0 in the design formula.
                When model_contrasts is specified, this is set to False by default.
            feature_key: If input data is MuData, specify key to cell-level AnnData object.
            reml: Whether a mixed model estimates its variance components by restricted maximum likelihood rather than maximum likelihood.
            max_iter: Maximum number of iterations of a mixed model fit.
            tol: Convergence tolerance of a mixed model fit.
            solver: The solver to fit the model to, ignored for a mixed model.
                The "edger" solver requires R, rpy2 and edgeR to be installed and reproduces the R implementation.
                The "pydeseq2" solver requires pydeseq2 but not R.
                It normalises like R Milo, estimates the dispersions with pydeseq2 and tests with a likelihood ratio test, which comes close to the quasi-likelihood F-test of edgeR without reproducing it exactly.

        Returns:
            None, modifies `milo_mdata['milo']` in place, adding the results of the DA test to `.var`:
            - `logFC` stores the log fold change in cell abundance (coefficient from the GLM)
            - `PValue` stores the p-value for the QLF test before multiple testing correction
            - `SpatialFDR` stores the p-value adjusted for multiple testing to limit the false discovery rate,
                calculated with weighted Benjamini-Hochberg procedure

            For a mixed model, `SE`, `tvalue`, one `<variable>_variance` per random intercept, `Dispersion`,
            `Logliklihood` and `Converged` are added as well.

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")
            >>> milo.da_nhoods(mdata, design="~label")
        """
        try:
            sample_adata = mdata["milo"]
        except KeyError:
            logger.error(
                "milo_mdata should be a MuData object with two slots:"
                " feature_key and 'milo' - please run milopy.count_nhoods() first"
            )
            raise
        adata = mdata[feature_key]

        fixed_design, random_effects = parse_random_effects(design)
        covariates = [x.strip(" ") for x in set(re.split("\\+|\\*", fixed_design.lstrip("~ ")))]
        covariates = [x for x in covariates if x not in {"", "0", "1"}] + random_effects

        # Add covariates used for testing to sample_adata.var
        sample_col = sample_adata.uns["sample_col"]
        try:
            sample_obs = adata.obs[list(dict.fromkeys([*covariates, sample_col]))].drop_duplicates()  # type: ignore[union-attr]
        except KeyError:
            missing_cov = [x for x in covariates if x not in sample_adata.obs.columns]
            logger.warning("Covariates {c} are not columns in adata.obs".format(c=" ".join(missing_cov)))
            raise
        sample_obs.index = sample_obs[sample_col].astype("str").rename(None)

        try:
            assert sample_obs.loc[sample_adata.obs_names].shape[0] == len(sample_adata.obs_names)
        except AssertionError:
            logger.warning(
                f"Values in mdata[{feature_key}].obs[{covariates}] cannot be unambiguously assigned to each sample"
                f" -- each sample value should match a single covariate value"
            )
            raise
        sample_adata.obs = sample_obs.loc[sample_adata.obs_names]

        # Get design dataframe
        try:
            design_df = sample_adata.obs[covariates]
        except KeyError:
            missing_cov = [x for x in covariates if x not in sample_adata.obs.columns]
            logger.error(
                'Covariates {c} are not columns in adata.uns["sample_adata"].obs'.format(c=" ".join(missing_cov))
            )
            raise
        # Get count matrix
        count_mat = sample_adata.X.T.toarray()  # type: ignore[union-attr]
        lib_size = count_mat.sum(0)

        # Filter out samples with zero counts
        keep_smp = lib_size > 0

        # Subset samples
        if subset_samples is not None:
            keep_smp = keep_smp & sample_adata.obs_names.isin(subset_samples)

        # Filter out nhoods with zero counts (they can appear after sample filtering)
        keep_nhoods = count_mat[:, keep_smp].sum(1) > 0

        design_df = design_df[keep_smp].copy()
        for column in design_df.columns:
            if isinstance(design_df[column].dtype, pd.CategoricalDtype):
                design_df[column] = design_df[column].cat.remove_unused_categories()

        fixed = fixed_design if add_intercept and model_contrasts is None else fixed_design + " + 0"
        reference_levels = {
            f"{column}{design_df[column].astype('category').cat.categories[0]}"
            for column in design_df.select_dtypes(exclude="number").columns
        }
        if random_effects:
            if find_spec("formulaic_contrasts") is None:
                raise ImportError(
                    "formulaic-contrasts is required for mixed models. Install with: pip install pertpy[de]"
                )
            from formulaic_contrasts import FormulaicContrasts

            design_matrix = FormulaicContrasts(design_df, fixed).design_matrix
            _check_residual_df(design_matrix, design)
            counts_filtered = count_mat[np.ix_(keep_nhoods, keep_smp)]
            lib_size_filtered = lib_size[keep_smp]

            res = fit_nb_glmm_nhoods(
                counts_filtered,
                np.asarray(design_matrix, dtype=float),
                random_effect_matrices(design_df, random_effects),
                np.log(lib_size_filtered),
                contrast=_contrast_vector(list(design_matrix.columns), model_contrasts, reference_levels)
                if model_contrasts is not None
                else None,
                reml=reml,
                max_iter=max_iter,
                tol=tol,
            )
            fitted = res["logFC"].notna()
            if separated := int((~fitted).sum()):
                logger.warning(
                    f"{separated} out of {len(res)} neighbourhoods have a group without any cells, so their fold change "
                    "is not identifiable and is reported as NaN."
                )
            if not_converged := int((~res["Converged"] & fitted).sum()):
                logger.warning(
                    f"{not_converged} out of {int(fitted.sum())} fitted neighbourhoods did not converge; "
                    "consider increasing `max_iter`."
                )
        elif solver == "edger":
            # Set up rpy2 to run edgeR
            edgeR, limma, stats, base = self._setup_rpy2()

            import rpy2.robjects as ro
            from rpy2.robjects import numpy2ri, pandas2ri
            from rpy2.robjects.conversion import localconverter
            from rpy2.robjects.vectors import FloatVector

            # Define model matrix
            design_df = design_df.astype(dict.fromkeys(design_df.select_dtypes(exclude=["number"]).columns, "category"))
            with localconverter(ro.default_converter + pandas2ri.converter):
                design_r = pandas2ri.py2rpy(design_df)
            formula_r = stats.formula(fixed)
            model = stats.model_matrix(object=formula_r, data=design_r)
            model_np = np.array(model)
            _check_residual_df(model_np, design)

            # Fit NB-GLM
            counts_filtered = count_mat[np.ix_(keep_nhoods, keep_smp)]
            lib_size_filtered = lib_size[keep_smp]
            with localconverter(ro.default_converter + numpy2ri.converter):
                count_mat_r = numpy2ri.py2rpy(counts_filtered)
            lib_size_r = FloatVector(lib_size_filtered)
            dge = edgeR.DGEList(counts=count_mat_r, lib_size=lib_size_r)
            dge = edgeR.calcNormFactors(dge, method="TMM")
            dge = edgeR.estimateDisp(dge, model)
            fit = edgeR.glmQLFit(dge, model, robust=True, legacy=True)
            # Test
            n_coef = model_np.shape[1]
            if model_contrasts is not None:
                r_str = """
                get_model_cols <- function(design_df, design){
                    m = model.matrix(object=formula(design), data=design_df)
                    return(colnames(m))
                }
                """
                from rpy2.robjects.packages import STAP

                get_model_cols = STAP(r_str, "get_model_cols")
                with localconverter(ro.default_converter + numpy2ri.converter + pandas2ri.converter):
                    model_mat_cols = get_model_cols.get_model_cols(design_df, fixed)
                with localconverter(ro.default_converter + pandas2ri.converter + numpy2ri.converter):
                    model_df = pandas2ri.rpy2py(model)
                model_df = pd.DataFrame(model_df)
                model_df.columns = model_mat_cols
                try:
                    with localconverter(ro.default_converter + pandas2ri.converter):
                        mod_contrast = limma.makeContrasts(contrasts=model_contrasts, levels=model_df)
                except ValueError as err:
                    logger.error(
                        f"Failed to build contrast {model_contrasts!r} against model columns {list(model_df.columns)}. "
                        "The reference level is dropped from the design matrix when an intercept is fit, so it cannot appear in a contrast — "
                        "either pick another level pair or pass `add_intercept=False`."
                    )
                    raise ValueError(
                        f"Failed to build contrast {model_contrasts!r} against model columns {list(model_df.columns)}."
                    ) from err
                with localconverter(ro.default_converter + pandas2ri.converter + numpy2ri.converter):
                    res = base.as_data_frame(
                        edgeR.topTags(edgeR.glmQLFTest(fit, contrast=mod_contrast), sort_by="none", n=np.inf)
                    )
            else:
                with localconverter(ro.default_converter + numpy2ri.converter + pandas2ri.converter):
                    res = base.as_data_frame(
                        edgeR.topTags(edgeR.glmQLFTest(fit, coef=n_coef), sort_by="none", n=np.inf)
                    )
            if res is None:
                raise ValueError("Unable to generate results with edgeR. Is your installation correct?")
            if not isinstance(res, pd.DataFrame):
                res = pd.DataFrame(res)
            # The columns of res looks like e.g. table.A, table.B, so remove the prefix
            res.columns = [col.replace("table.", "") for col in res.columns]
        elif solver == "pydeseq2":
            if find_spec("pydeseq2") is None:
                raise ImportError("pydeseq2 is required but not installed. Install with: pip install pydeseq2")

            from pydeseq2.dds import DeseqDataSet

            counts_filtered = count_mat[np.ix_(keep_nhoods, keep_smp)]
            lib_size_filtered = lib_size[keep_smp]
            design_df_filtered = design_df.copy()

            design_df_filtered = design_df_filtered.astype(
                dict.fromkeys(design_df_filtered.select_dtypes(exclude=["number"]).columns, "category")
            )

            dds = DeseqDataSet(
                counts=pd.DataFrame(
                    counts_filtered.T,
                    index=design_df_filtered.index,
                    columns=np.arange(counts_filtered.shape[0]).astype(str),
                ),
                metadata=design_df_filtered,
                design=fixed if fixed.startswith("~") else f"~{fixed}",
            )

            design_matrix = cast_frame(dds.obsm["design_matrix"])
            _check_residual_df(design_matrix, design)

            effective_lib_size = lib_size_filtered * _tmm_factors(counts_filtered, lib_size_filtered)
            size_factors = effective_lib_size / np.exp(np.mean(np.log(effective_lib_size)))
            normed_counts = counts_filtered.T / size_factors[:, None]
            dds.obs["size_factors"] = size_factors
            dds.layers["normed_counts"] = normed_counts
            dds.var["_normed_means"] = normed_counts.mean(axis=0)
            dds.fit_genewise_dispersions()
            dds.fit_dispersion_trend()
            dds.fit_dispersion_prior()
            dds.fit_MAP_dispersions()

            contrast = (
                _contrast_vector(list(design_matrix.columns), model_contrasts, reference_levels)
                if model_contrasts is not None
                else np.eye(design_matrix.shape[1])[-1]
            )
            logfc, pvalues = _nb_lrt(
                counts_filtered,
                effective_lib_size,
                design_matrix.to_numpy(dtype=float),
                contrast,
                cast_frame(dds.var)["dispersions"].to_numpy(),
            )
            res = pd.DataFrame(
                {
                    "logFC": logfc,
                    "logCPM": log_cpm(counts_filtered),
                    "PValue": pvalues,
                    "FDR": false_discovery_control(pvalues),
                }
            )

        res.index = sample_adata.var_names[keep_nhoods]
        written = [*res.columns, "SpatialFDR"]
        stale = [
            col
            for col in dict.fromkeys([*sample_adata.uns.get("da_nhoods_columns", []), *written])
            if col in sample_adata.var.columns
        ]
        if stale:
            sample_adata.var = sample_adata.var.drop(columns=stale)  # type: ignore[union-attr]
        sample_adata.var = pd.concat([sample_adata.var, res], axis=1)  # type: ignore[call-overload]
        sample_adata.uns["da_nhoods_columns"] = written

        self._graph_spatial_fdr(sample_adata)  # type: ignore[arg-type]

    def de_nhoods(
        self,
        mdata: MuData,
        design: str,
        *,
        column: str,
        baseline: str,
        group_to_compare: str,
        solver: Literal["pydeseq2", "statsmodels"] = "pydeseq2",
        layer: str | None = None,
        sample_col: str | None = None,
        feature_key: str = "rna",
        min_n_cells_per_sample: int = 3,
        min_count: int = 3,
        subset_nhoods: list[int] | None = None,
        fit_kwargs: dict | None = None,
    ) -> pd.DataFrame:
        """Per-neighbourhood differential expression testing (miloDE).

        For each neighbourhood, cells are pseudobulked by sample and a per-gene linear model is fit on the pseudobulk counts via the existing pertpy DE method (`PyDESeq2` or `Statsmodels`).
        P-values are corrected twice: across genes within each nhood (BH, exposed as `adj_p_value` to match pertpy DE conventions) and across nhoods per gene (density-weighted BH, the same correction `da_nhoods` uses).
        Neighbourhoods that fail validity checks (too few samples per condition, rank-deficient design) are skipped and marked `test_performed=False`.

        Args:
            mdata: MuData with `make_nhoods` and `count_nhoods` already run.
            design: Right-hand-side formula referencing columns of `mdata[feature_key].obs`, e.g. `"~condition"` or `"~replicate+condition"`.
            column: Column from the design that defines the contrast factor.
            baseline: Level of `column` used as the reference (denominator).
            group_to_compare: Level of `column` compared against `baseline` (numerator).
            solver: `"pydeseq2"` for the NB-GLM Wald test, `"statsmodels"` for OLS by default (pass `fit_kwargs={"regression_model": sm.GLM, "family": ...}` for a GLM).
            layer: Layer in `mdata[feature_key]` to use as raw counts; defaults to `.X`.
            sample_col: Column in `mdata[feature_key].obs` identifying samples; defaults to the value stored by `count_nhoods` in `mdata['milo'].uns['sample_col']`.
            feature_key: Cell-level modality key in `mdata`.
            min_n_cells_per_sample: Drop samples with fewer than this many cells in the nhood before pseudobulking.
            min_count: Drop genes whose total pseudobulk count across the surviving samples is below this threshold.
            subset_nhoods: Optional integer indices (into `mdata['milo'].var_names`) restricting which nhoods are tested.
            fit_kwargs: Extra keyword arguments forwarded to the per-nhood model's `fit`.

        Returns:
            Long-form DataFrame with one row per (nhood, gene) pair, columns `nhood`, `variable`, `log_fc`, `p_value`, `adj_p_value`, `pval_corrected_across_nhoods`, `test_performed`.
            Skipped nhoods contribute rows with NaN test statistics and `test_performed=False`.

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.kang_2018()
            >>> adata.obs["sample"] = adata.obs["replicate"].astype(str) + adata.obs["label"].astype(str)
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="sample")
            >>> de = milo.de_nhoods(
            ...     mdata,
            ...     design="~label",
            ...     column="label",
            ...     baseline="ctrl",
            ...     group_to_compare="stim",
            ...     subset_nhoods=list(range(10)),
            ... )
        """
        try:
            sample_adata = mdata["milo"]
        except KeyError:
            raise RuntimeError("mdata['milo'] is missing -- run Milo.count_nhoods() first.") from None
        adata = mdata[feature_key]

        if "nhoods" not in adata.obsm:
            raise KeyError(f"mdata[{feature_key!r}].obsm['nhoods'] is missing -- run make_nhoods() first.")

        if sample_col is None:
            sample_col = sample_adata.uns.get("sample_col")
            if sample_col is None:
                raise KeyError(
                    "sample_col not found in mdata['milo'].uns -- run count_nhoods() first or pass `sample_col`."
                )

        if parse_random_effects(design)[1]:
            raise ValueError(
                "Random effects are not supported by de_nhoods, which fits one model per gene and neighbourhood. "
                "Use da_nhoods for a mixed model of cell abundance, or drop the random effect term to test expression."
            )

        covariates = [c.strip() for c in re.split(r"\+|\*|:", design.lstrip("~ "))]
        covariates = [c for c in covariates if c and c not in {"0", "1"}]
        missing = [c for c in covariates + [sample_col] if c not in adata.obs.columns]
        if missing:
            raise KeyError(f"Columns {missing!r} not found in mdata[{feature_key!r}].obs.")
        absent = {baseline, group_to_compare} - set(adata.obs[column])
        if absent:
            raise ValueError(f"Levels {sorted(absent)!r} not found in mdata[{feature_key!r}].obs[{column!r}].")

        sample_obs_map = adata.obs[[sample_col, *covariates]].drop_duplicates().set_index(sample_col)  # type: ignore[union-attr]
        if not sample_obs_map.index.is_unique:
            raise AssertionError(
                f"Each sample must map to a single covariate value; got duplicates for samples "
                f"{sample_obs_map.index[sample_obs_map.index.duplicated()].unique().tolist()}."
            )

        nhoods = adata.obsm["nhoods"]
        if not issparse(nhoods):
            nhoods = csr_matrix(nhoods)  # type: ignore[arg-type]
        nhoods_csc = nhoods.tocsc()  # type: ignore[attr-defined]
        n_nhoods_total = nhoods.shape[1]  # type: ignore[attr-defined]

        nhood_ix = np.arange(n_nhoods_total) if subset_nhoods is None else np.asarray(subset_nhoods, dtype=int)

        nhood_names = sample_adata.var_names.to_numpy()
        var_names = adata.var_names.to_numpy()
        n_genes = adata.n_vars

        logfc = np.full((n_nhoods_total, n_genes), np.nan, dtype=np.float32)
        # p-values are stored in float64 because Wald tests on strong DE signals
        # routinely produce values < 1e-45, which would underflow to zero in float32.
        pvals = np.full((n_nhoods_total, n_genes), np.nan, dtype=np.float64)
        padj_genes = np.full((n_nhoods_total, n_genes), np.nan, dtype=np.float64)
        test_performed = np.zeros(n_nhoods_total, dtype=bool)

        # Lazy-import the DE class
        sm = None
        if solver == "pydeseq2":
            from pertpy.tools._differential_gene_expression._pydeseq2 import PyDESeq2

            model_cls: type = PyDESeq2
        elif solver == "statsmodels":
            import statsmodels.api as sm  # type: ignore[no-redef]

            from pertpy.tools._differential_gene_expression._statsmodels import Statsmodels

            model_cls = Statsmodels
        else:
            raise ValueError(f"Unknown solver {solver!r}. Use 'pydeseq2' or 'statsmodels'.")
        user_fit_kwargs = dict(fit_kwargs or {})

        # For statsmodels on raw counts the regression model should be an NB-GLM with a library-size offset.
        sm_glm_default = solver == "statsmodels" and "regression_model" not in user_fit_kwargs

        failures: dict[str, list[int]] = {}

        for j in nhood_ix:
            col = nhoods_csc.getcol(j)
            cell_idx = col.indices
            if cell_idx.size == 0:
                continue
            sub = adata[cell_idx]
            sample_counts = sub.obs[sample_col].value_counts()
            kept_samples = sample_counts[sample_counts >= min_n_cells_per_sample].index.to_list()
            cond_levels = sample_obs_map.loc[kept_samples, column].dropna().unique()
            if {baseline, group_to_compare} - set(cond_levels):
                continue
            sub = sub[sub.obs[sample_col].isin(kept_samples)].copy()

            try:
                pdata = sc.get.aggregate(sub, by=sample_col, func="sum", use=A.layers[layer])
            except Exception as e:  # noqa: BLE001
                failures.setdefault(f"pseudobulk failed ({type(e).__name__})", []).append(int(j))
                continue
            pdata.X = pdata.layers["sum"]
            pdata_X = pdata.X
            if isinstance(pdata_X, CSBase):
                pdata.X = pdata_X.toarray()

            for cov in covariates:
                pdata.obs[cov] = pdata.obs[sample_col].map(sample_obs_map[cov]).astype("category")

            gene_mask = np.asarray(pdata.X.sum(axis=0)).ravel() >= min_count  # type: ignore[union-attr]
            if gene_mask.sum() < 2:
                continue
            pdata = pdata[:, gene_mask].copy()

            try:
                # Solvers (pydeseq2 in particular) print progress per call; silenced
                # because running once per nhood would otherwise flood stdout.
                with contextlib.redirect_stdout(io.StringIO()):
                    model = model_cls(pdata, design=design)
                    this_fit_kwargs = dict(user_fit_kwargs)
                    if sm_glm_default and sm is not None:
                        lib_size = np.asarray(pdata.X.sum(axis=1)).ravel().astype(float)
                        lib_size[lib_size <= 0] = 1.0
                        this_fit_kwargs.setdefault("regression_model", sm.GLM)
                        this_fit_kwargs.setdefault("family", sm.families.NegativeBinomial())
                        this_fit_kwargs.setdefault("offset", np.log(lib_size))
                    model.fit(**this_fit_kwargs)
                    contrast_vec = model.contrast(column=column, baseline=baseline, group_to_compare=group_to_compare)
                    res = model.test_contrasts(contrast_vec)
            except Exception as e:  # noqa: BLE001
                # Keep the message stable so similar small-sample failures collapse into one bucket.
                key = str(e).split("\n", 1)[0][:120]
                failures.setdefault(key, []).append(int(j))
                continue

            gene_pos = pd.Series(np.arange(n_genes), index=var_names)
            gi = gene_pos.reindex(res["variable"]).to_numpy()
            ok = ~np.isnan(gi)
            gi = gi[ok].astype(int)
            logfc[j, gi] = res.loc[ok, "log_fc"].to_numpy(dtype=np.float32)
            pvals[j, gi] = res.loc[ok, "p_value"].to_numpy(dtype=np.float64)
            if "adj_p_value" in res.columns:
                padj_genes[j, gi] = res.loc[ok, "adj_p_value"].to_numpy(dtype=np.float64)
            test_performed[j] = True

        if failures:
            total = sum(len(v) for v in failures.values())
            logger.warning(
                f"de_nhoods: {total} of {len(nhood_ix)} nhoods skipped "
                f"(see `obs['test_performed'] == False`); commonest reason: {max(failures, key=lambda k: len(failures[k]))!r}."
            )

        # Backfill BH across genes for solvers that did not provide it
        from statsmodels.stats.multitest import multipletests

        for j in range(n_nhoods_total):
            if not test_performed[j]:
                continue
            row = pvals[j]
            valid = ~np.isnan(row)
            if not valid.any() or not np.isnan(padj_genes[j, valid]).any():
                continue
            padj_genes[j, valid] = multipletests(row[valid], method="fdr_bh")[1]

        # Density-weighted BH across nhoods per gene
        weights = 1.0 / np.asarray(sample_adata.var["kth_distance"], dtype=float)
        padj_nhoods = np.full_like(pvals, np.nan)
        for g in range(n_genes):
            padj_nhoods[:, g] = _weighted_bh(pvals[:, g], weights)

        nhood_rep = np.repeat(nhood_names, n_genes)
        gene_rep = np.tile(var_names, n_nhoods_total)
        return pd.DataFrame(
            {
                "nhood": nhood_rep,
                "variable": gene_rep,
                "log_fc": logfc.ravel(),
                "p_value": pvals.ravel(),
                "adj_p_value": padj_genes.ravel(),
                "pval_corrected_across_nhoods": padj_nhoods.ravel(),
                "test_performed": np.repeat(test_performed, n_genes),
            }
        )

    def annotate_nhoods(
        self,
        mdata: MuData,
        anno_col: str,
        feature_key: str = "rna",
    ):
        """Assigns a categorical label to neighbourhoods, based on the most frequent label among cells in each neighbourhood. This can be useful to stratify DA testing results by cell types or samples.

        Args:
            mdata: MuData object
            anno_col: Column in adata.obs containing the cell annotations to use for nhood labelling
            feature_key: If input data is MuData, specify key to cell-level AnnData object.

        Returns:
            Adds in place.
            - `milo_mdata['milo'].var["nhood_annotation"]`: assigning a label to each nhood
            - `milo_mdata['milo'].var["nhood_annotation_frac"]` stores the fraciton of cells in the neighbourhood with the assigned label
            - `milo_mdata['milo'].varm['frac_annotation']`: stores the fraction of cells from each label in each nhood
            - `milo_mdata['milo'].uns["annotation_labels"]`: stores the column names for `milo_mdata['milo'].varm['frac_annotation']`

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")
            >>> milo.annotate_nhoods(mdata, anno_col="cell_type")

        """
        try:
            sample_adata = mdata["milo"]
        except KeyError:
            logger.error(
                "milo_mdata should be a MuData object with two slots: feature_key and 'milo' - please run milopy.count_nhoods(adata) first"
            )
            raise
        adata = mdata[feature_key]

        # Check value is not numeric
        if pd.api.types.is_numeric_dtype(adata.obs[anno_col]):
            raise ValueError(
                "adata.obs[anno_col] is not of categorical type - please use milopy.utils.annotate_nhoods_continuous for continuous variables"
            )

        anno_dummies = pd.get_dummies(adata.obs[anno_col])  # type: ignore[arg-type]
        anno_count = adata.obsm["nhoods"].T.dot(csr_matrix(anno_dummies.values))  # type: ignore[call-overload, type-var, union-attr]
        anno_count_dense = anno_count.toarray()
        anno_sum = anno_count_dense.sum(1)
        anno_frac = np.divide(anno_count_dense, anno_sum[:, np.newaxis])

        anno_frac_dataframe = pd.DataFrame(anno_frac, columns=anno_dummies.columns, index=sample_adata.var_names)
        sample_adata.varm["frac_annotation"] = anno_frac_dataframe.values
        sample_adata.uns["annotation_labels"] = anno_frac_dataframe.columns.to_list()
        sample_adata.uns["annotation_obs"] = anno_col
        sample_adata.var["nhood_annotation"] = anno_frac_dataframe.idxmax(axis=1)
        sample_adata.var["nhood_annotation_frac"] = anno_frac_dataframe.max(axis=1)

    def annotate_nhoods_continuous(self, mdata: MuData, anno_col: str, feature_key: str = "rna"):
        """Assigns a continuous value to neighbourhoods, based on mean cell level covariate stored in adata.obs.

        This can be useful to correlate DA log-foldChanges with continuous covariates such as pseudotime, gene expression scores etc...

        Args:
            mdata: MuData object
            anno_col: Column in adata.obs containing the cell annotations to use for nhood labelling
            feature_key: If input data is MuData, specify key to cell-level AnnData object.

        Returns:
            Adds in place.
            - `milo_mdata['milo'].var["nhood_{anno_col}"]`: assigning a continuous value to each nhood

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")
            >>> milo.annotate_nhoods_continuous(mdata, anno_col="nUMI")
        """
        if "milo" not in mdata.mod:
            raise ValueError(
                "milo_mdata should be a MuData object with two slots: feature_key and 'milo' - please run milopy.count_nhoods(adata) first"
            )
        adata = mdata[feature_key]

        # Check value is not categorical
        if not pd.api.types.is_numeric_dtype(adata.obs[anno_col]):
            raise ValueError(
                "adata.obs[anno_col] is not of continuous type - please use milopy.utils.annotate_nhoods for categorical variables"
            )

        anno_val = adata.obsm["nhoods"].T.dot(csr_matrix(adata.obs[anno_col]).T)  # type: ignore[call-overload, type-var, union-attr]

        mean_anno_val = anno_val.toarray() / np.array(adata.obsm["nhoods"].T.sum(1))  # type: ignore[arg-type, call-arg, union-attr]

        mdata["milo"].var[f"nhood_{anno_col}"] = mean_anno_val

    def add_covariate_to_nhoods_obs(self, mdata: MuData, new_covariates: list[str], feature_key: str = "rna"):
        """Add covariate from cell-level obs to sample-level obs.

        These should be covariates for which a single value can be assigned to each sample.

        Args:
            mdata: MuData object
            new_covariates: columns in `milo_mdata[feature_key].obs` to add to `milo_mdata['milo'].obs`.
            feature_key: If input data is MuData, specify key to cell-level AnnData object.

        Returns:
            None, adds columns to `milo_mdata['milo']` in place

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")
            >>> milo.add_covariate_to_nhoods_obs(mdata, new_covariates=["label"])
        """
        try:
            sample_adata = mdata["milo"]
        except KeyError:
            logger.error(
                "milo_mdata should be a MuData object with two slots: feature_key and 'milo' - please run milopy.count_nhoods(adata) first"
            )
            raise
        adata = mdata[feature_key]

        sample_col = sample_adata.uns["sample_col"]
        covariates = list(
            set(sample_adata.obs.columns[sample_adata.obs.columns != sample_col].tolist() + new_covariates)
        )
        try:
            sample_obs = adata.obs[covariates + [sample_col]].drop_duplicates()  # type: ignore[union-attr]
        except KeyError:
            missing_cov = [covar for covar in covariates if covar not in sample_adata.obs.columns]
            logger.error("Covariates {c} are not columns in adata.obs".format(c=" ".join(missing_cov)))
            raise
        sample_obs = sample_obs[covariates + [sample_col]].copy()
        sample_obs.index = sample_obs[sample_col].astype("str").rename(None)
        # Preserve categoricals; coerce remaining object columns to category so downstream
        # plotting (e.g. plot_nhood_counts_by_cond) doesn't choke on object dtype.
        for col in covariates:
            if sample_obs[col].dtype == "object":
                sample_obs[col] = sample_obs[col].astype("category")
        try:
            assert sample_obs.loc[sample_adata.obs_names].shape[0] == len(sample_adata.obs_names)
        except ValueError:
            logger.error(
                "Covariates cannot be unambiguously assigned to each sample -- each sample value should match a single covariate value"
            )
            raise
        sample_adata.obs = sample_obs.loc[sample_adata.obs_names]

    @deprecated(
        Deprecation(
            "1.1.0", "Use `add_covariate_to_nhoods_obs` instead — the destination is `mdata['milo'].obs`, not `.var`."
        )
    )
    def add_covariate_to_nhoods_var(self, mdata: MuData, new_covariates: list[str], feature_key: str = "rna"):
        """Deprecated alias of :meth:`pertpy.tools.Milo.add_covariate_to_nhoods_obs`."""
        return self.add_covariate_to_nhoods_obs(mdata, new_covariates, feature_key=feature_key)

    def build_nhood_graph(self, mdata: MuData, basis: str = "X_umap", feature_key: str = "rna"):
        """Build graph of neighbourhoods used for visualization of DA results.

        Args:
            mdata: MuData object
            basis: Name of the obsm basis to use for layout of neighbourhoods (key in `adata.obsm`).
            feature_key: If input data is MuData, specify key to cell-level AnnData object.

        Returns:
            - `milo_mdata['milo'].varp['nhood_connectivities']`: graph of overlap between neighbourhoods (i.e. no of shared cells)
            - `milo_mdata['milo'].var["Nhood_size"]`: number of cells in neighbourhoods

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> sc.tl.umap(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")
            >>> milo.build_nhood_graph(mdata)
        """
        adata = mdata[feature_key]
        # # Add embedding positions
        mdata["milo"].varm["X_milo_graph"] = adata[adata.obs["nhood_ixs_refined"] == 1].obsm[basis]
        # Add nhood size
        mdata["milo"].var["Nhood_size"] = np.array(adata.obsm["nhoods"].sum(0)).flatten()  # type: ignore[arg-type, call-arg, union-attr]
        # Add adjacency graph
        mdata["milo"].varp["nhood_connectivities"] = adata.obsm["nhoods"].T.dot(adata.obsm["nhoods"])  # type: ignore[arg-type, type-var, union-attr]
        mdata["milo"].varp["nhood_connectivities"].setdiag(0)  # type: ignore[union-attr]
        mdata["milo"].varp["nhood_connectivities"].eliminate_zeros()  # type: ignore[union-attr]
        mdata["milo"].uns["nhood"] = {
            "connectivities_key": "nhood_connectivities",
            "distances_key": "",
        }

    def add_nhood_expression(self, mdata: MuData, layer: str | None = None, feature_key: str = "rna") -> None:
        """Calculates the mean expression in neighbourhoods of each feature.

        Args:
            mdata: MuData object
            layer: If provided, use `milo_mdata[feature_key][layer]` as expression matrix instead of `milo_mdata[feature_key].X`.
            feature_key: If input data is MuData, specify key to cell-level AnnData object.

        Returns:
            Updates adata in place to store the matrix of average expression in each neighbourhood in `milo_mdata['milo'].varm['expr']`

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")
            >>> milo.add_nhood_expression(mdata)

        """
        try:
            sample_adata = mdata["milo"]
        except KeyError:
            logger.error(
                "milo_mdata should be a MuData object with two slots:"
                " feature_key and 'milo' - please run milopy.count_nhoods(adata) first"
            )
            raise
        adata = cast("AnnData", mdata[feature_key])

        # Get gene expression matrix
        if layer is None:
            X = adata.X
            expr_id = "expr"
        else:
            X = adata.layers[layer]
            expr_id = "expr_" + layer

        # Aggregate over nhoods -- taking the mean
        nhoods_X = X.T.dot(adata.obsm["nhoods"])  # type: ignore[arg-type, type-var, union-attr]
        nhoods_X = csr_matrix(nhoods_X / np.asarray(cast_matrix(adata.obsm["nhoods"]).sum(0)).ravel())
        sample_adata.varm[expr_id] = nhoods_X.T

    def _setup_rpy2(
        self,
    ):
        """Set up rpy2 to run edgeR."""
        try:
            from rpy2.robjects import conversion, numpy2ri, pandas2ri
            from rpy2.robjects.packages import STAP, PackageNotInstalledError, importr
        except ModuleNotFoundError:
            raise ImportError("milo requires rpy2 to be installed.") from None

        try:
            importr("edgeR")
        except ImportError as e:
            raise ImportError("milo requires a valid R installation with edger installed.") from e

        from rpy2.robjects.packages import importr

        edgeR = self._try_import_bioc_library("edgeR")
        limma = self._try_import_bioc_library("limma")
        stats = importr("stats")
        base = importr("base")

        return edgeR, limma, stats, base

    def _try_import_bioc_library(
        self,
        r_package: str,
    ):
        """Import R packages.

        Args:
            r_package: R packages name
        """
        from rpy2.robjects.packages import PackageNotInstalledError, importr

        try:
            _r_lib = importr(r_package)
            return _r_lib
        except PackageNotInstalledError:
            logger.error(
                f"Install Bioconductor library `{r_package!r}` first as `BiocManager::install({r_package!r}).`"
            )
            raise

    def _graph_spatial_fdr(
        self,
        sample_adata: AnnData,
    ):
        """FDR correction weighted on inverse of connectivity of neighbourhoods.

        The distance to the k-th nearest neighbor is used as a measure of connectivity.

        Args:
            sample_adata: Sample-level AnnData.
        """
        weights = 1.0 / np.asarray(sample_adata.var["kth_distance"], dtype=float)
        adjp = _weighted_bh(cast_frame(sample_adata.var)["PValue"].to_numpy(dtype=float), weights)
        sample_adata.var["SpatialFDR"] = adjp
        # Fill missing values with 1 to avoid downstream NaN complications
        # e.g. https://github.com/scverse/pertpy/issues/912
        sample_adata.var["SpatialFDR"] = cast_frame(sample_adata.var)["SpatialFDR"].fillna(1)

    @_doc_params(common_plot_args=doc_common_plot_args)
    @deprecated_arg(
        "alpha",
        Deprecation("1.1.0", "Use `padj_threshold`."),
    )
    def plot_nhood_graph(  # pragma: no cover # noqa: D417
        self,
        mdata: MuData,
        *,
        padj_threshold: float = 0.1,
        min_logFC: float = 0,
        min_size: int = 10,
        plot_edges: bool = False,
        title: str = "DA log-Fold Change",
        color_map: Colormap | str | None = None,
        palette: str | Sequence[str] | None = None,
        ax: Axes | None = None,
        return_fig: bool = False,
        alpha: float | None = None,
        **kwargs,
    ) -> Figure | None:
        """Visualize DA results on abstracted graph (wrapper around sc.pl.embedding).

        Args:
            mdata: MuData object
            padj_threshold: Significance threshold. (default: 0.1)
            min_logFC: Minimum absolute log-Fold Change to show results. If is 0, show all significant neighbourhoods.
            min_size: Minimum size of nodes in visualization. (default: 10)
            plot_edges: If edges for neighbourhood overlaps whould be plotted.
            title: Plot title.
            alpha: Deprecated and will be removed in a future release. Use `padj_threshold`.
            {common_plot_args}
            **kwargs: Additional arguments to `scanpy.pl.embedding`.

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> sc.tl.umap(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")
            >>> milo.da_nhoods(mdata,
            >>>            design='~label',
            >>>            model_contrasts='labelwithdraw_15d_Cocaine-labelwithdraw_48h_Cocaine')
            >>> milo.build_nhood_graph(mdata)
            >>> milo.plot_nhood_graph(mdata)

        Preview:
            .. image:: /_static/docstring_previews/milo_nhood_graph.png
        """
        if alpha is not None:
            padj_threshold = alpha

        nhood_adata = mdata["milo"].T.copy()  # type: ignore[union-attr]
        return self._render_nhood_graph(
            nhood_adata,
            logfc=nhood_adata.obs["logFC"],
            spatial_fdr=nhood_adata.obs["SpatialFDR"],
            padj_threshold=padj_threshold,
            min_logFC=min_logFC,
            min_size=min_size,
            plot_edges=plot_edges,
            title=title,
            color_map=color_map,
            palette=palette,
            ax=ax,
            return_fig=return_fig,
            **kwargs,
        )

    @_doc_params(common_plot_args=doc_common_plot_args)
    def plot_de_nhood_graph(  # pragma: no cover # noqa: D417
        self,
        mdata: MuData,
        de_results: pd.DataFrame,
        gene: str,
        *,
        padj_threshold: float = 0.1,
        min_logFC: float = 0,
        min_size: int = 10,
        plot_edges: bool = False,
        title: str | None = None,
        color_map: Colormap | str | None = None,
        palette: str | Sequence[str] | None = None,
        ax: Axes | None = None,
        return_fig: bool = False,
        **kwargs,
    ) -> Figure | None:
        """Visualize per-neighbourhood DE logFC of a single gene from `de_nhoods` results.

        Pairs with `de_nhoods` the same way `plot_nhood_graph` pairs with `da_nhoods`.
        Uses the same embedding (`build_nhood_graph` must have been run) and colors nhoods by `log_fc`, masking those with `pval_corrected_across_nhoods > padj_threshold`.

        Args:
            mdata: MuData with `build_nhood_graph` already run.
            de_results: Long DataFrame returned by `de_nhoods`.
            gene: Gene to plot; must appear in `de_results["variable"]`.
            padj_threshold: Significance threshold on `pval_corrected_across_nhoods`.
            min_logFC: Minimum absolute log fold-change to color a nhood.
            min_size: Multiplier on `Nhood_size` for the node radius.
            plot_edges: Whether to draw nhood overlap edges.
            title: Plot title; defaults to `miloDE logFC for <gene>`.
            {common_plot_args}
            **kwargs: Forwarded to `scanpy.pl.embedding`.

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.kang_2018()
            >>> adata.obs["sample"] = adata.obs["replicate"].astype(str) + adata.obs["label"].astype(str)
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> sc.tl.umap(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="sample")
            >>> milo.build_nhood_graph(mdata)
            >>> de = milo.de_nhoods(
            ...     mdata,
            ...     design="~label",
            ...     column="label",
            ...     baseline="ctrl",
            ...     group_to_compare="stim",
            ...     subset_nhoods=list(range(10)),
            ... )
            >>> milo.plot_de_nhood_graph(mdata, de, gene="ISG15")

        Preview:
            .. image:: /_static/docstring_previews/milo_de_nhoods_nhood_graph.png
        """
        g = de_results.loc[de_results["variable"] == gene]
        if g.empty:
            raise KeyError(f"Gene {gene!r} not found in de_results['variable'].")
        g = g.set_index("nhood")
        nhood_adata = mdata["milo"].T.copy()  # type: ignore[union-attr]
        logfc = g["log_fc"].reindex(nhood_adata.obs_names).to_numpy(dtype=float)
        spatial_fdr = g["pval_corrected_across_nhoods"].reindex(nhood_adata.obs_names).to_numpy(dtype=float)
        return self._render_nhood_graph(
            nhood_adata,
            logfc=pd.Series(logfc, index=nhood_adata.obs_names),
            spatial_fdr=pd.Series(spatial_fdr, index=nhood_adata.obs_names),
            padj_threshold=padj_threshold,
            min_logFC=min_logFC,
            min_size=min_size,
            plot_edges=plot_edges,
            title=title if title is not None else f"miloDE logFC for {gene}",
            color_map=color_map,
            palette=palette,
            ax=ax,
            return_fig=return_fig,
            **kwargs,
        )

    def _render_nhood_graph(
        self,
        nhood_adata: AnnData,
        *,
        logfc: pd.Series,
        spatial_fdr: pd.Series,
        padj_threshold: float,
        min_logFC: float,
        min_size: int,
        plot_edges: bool,
        title: str,
        color_map,
        palette,
        ax,
        return_fig: bool,
        **kwargs,
    ) -> Figure | None:
        if "Nhood_size" not in nhood_adata.obs.columns:
            raise KeyError(
                'Cannot find "Nhood_size" column in adata.uns["nhood_adata"].obs -- '
                "please run milo.build_nhood_graph(mdata) first"
            )

        nhood_obs = cast_frame(nhood_adata.obs)
        nhood_obs["graph_color"] = logfc
        nhood_obs.loc[spatial_fdr > padj_threshold, "graph_color"] = np.nan
        nhood_obs["abs_logFC"] = logfc.abs()
        nhood_obs.loc[nhood_obs["abs_logFC"] < min_logFC, "graph_color"] = np.nan

        # Plotting order - extreme logFC on top
        nhood_obs.loc[nhood_obs["graph_color"].isna(), "abs_logFC"] = np.nan
        ordered = nhood_obs.sort_values("abs_logFC", na_position="first").index
        nhood_adata = nhood_adata[ordered]

        vmax = np.max([nhood_adata.obs["graph_color"].max(), abs(nhood_adata.obs["graph_color"].min())])
        vmin = -vmax

        fig = sc_pl.embedding(
            nhood_adata,
            "X_milo_graph",
            color="graph_color",
            cmap="RdBu_r",
            size=nhood_adata.obs["Nhood_size"] * min_size,  # type: ignore[arg-type]
            edges=plot_edges,
            neighbors_key="nhood",
            sort_order=False,
            frameon=False,
            vmax=vmax,
            vmin=vmin,
            title=title,
            color_map=color_map,
            palette=palette,
            ax=ax,
            return_fig=return_fig,
            show=False,
            **kwargs,
        )
        if return_fig:
            return fig  # type: ignore[return-value]
        plt.show()
        return None

    @_doc_params(common_plot_args=doc_common_plot_args)
    def plot_nhood_annotation(  # pragma: no cover # noqa: D417
        self,
        mdata: MuData,
        annotation_key: str = "nhood_groups",
        *,
        min_size: int = 10,
        plot_edges: bool = False,
        title: str | None = None,
        palette: str | Sequence[str] | None = None,
        ax: Axes | None = None,
        return_fig: bool = False,
        **kwargs,
    ) -> Figure | None:
        """Visualize a categorical neighbourhood annotation on the neighbourhood graph.

        Colours each neighbourhood on the :meth:`build_nhood_graph` embedding by a categorical column in ``mdata["milo"].var``, such as the groups from :meth:`group_nhoods`.
        For continuous differential-abundance logFC use :meth:`plot_nhood_graph` instead.

        Args:
            mdata: MuData with :meth:`build_nhood_graph` already run.
            annotation_key: Categorical column in ``mdata["milo"].var`` to colour by.
            min_size: Multiplier on ``Nhood_size`` for the node radius.
            plot_edges: Whether to draw neighbourhood overlap edges.
            title: Plot title; defaults to ``annotation_key``.
            palette: Colours for the annotation categories.
            {common_plot_args}
            **kwargs: Additional arguments to :func:`scanpy.pl.embedding`.

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.kang_2018()
            >>> adata.obs["sample"] = adata.obs["replicate"].astype(str) + adata.obs["label"].astype(str)
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> sc.tl.umap(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="sample")
            >>> milo.da_nhoods(mdata, design="~label")
            >>> milo.build_nhood_graph(mdata)
            >>> milo.group_nhoods(mdata)
            >>> milo.plot_nhood_annotation(mdata, annotation_key="nhood_groups")
        """
        nhood_adata = mdata["milo"].T.copy()  # type: ignore[union-attr]
        if "Nhood_size" not in nhood_adata.obs.columns:
            raise KeyError('Cannot find "Nhood_size"; please run milo.build_nhood_graph(mdata) first.')
        if annotation_key not in nhood_adata.obs.columns:
            raise KeyError(f"Cannot find {annotation_key!r} in mdata['milo'].var.")

        nhood_adata.obs["graph_color"] = nhood_adata.obs[annotation_key].astype("category")
        fig = sc_pl.embedding(
            nhood_adata,
            "X_milo_graph",
            color="graph_color",
            size=nhood_adata.obs["Nhood_size"] * min_size,
            edges=plot_edges,
            neighbors_key="nhood",
            sort_order=False,
            frameon=False,
            title=title if title is not None else annotation_key,
            palette=palette,
            ax=ax,
            return_fig=return_fig,
            show=False,
            **kwargs,
        )
        if return_fig:
            return fig  # type: ignore[return-value]
        plt.show()
        return None

    @_doc_params(common_plot_args=doc_common_plot_args)
    def plot_nhood(  # pragma: no cover # noqa: D417
        self,
        mdata: MuData,
        ix: int,
        *,
        feature_key: str = "rna",
        basis: str = "X_umap",
        color_map: Colormap | str | None = None,
        palette: str | Sequence[str] | None = None,
        ax: Axes | None = None,
        return_fig: bool = False,
        **kwargs,
    ) -> Figure | None:
        """Visualize cells in a neighbourhood.

        Args:
            mdata: MuData object with feature_key slot, storing neighbourhood assignments in `mdata[feature_key].obsm['nhoods']`
            ix: index of neighbourhood to visualize
            feature_key: Key in mdata to the cell-level AnnData object.
            basis: Embedding to use for visualization.
            color_map: Colormap to use for coloring.
            palette: Color palette to use for coloring.
            ax: Axes to plot on.
            {common_plot_args}
            **kwargs: Additional arguments to `scanpy.pl.embedding`.

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> sc.tl.umap(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> milo.plot_nhood(mdata, ix=0)

        Preview:
            .. image:: /_static/docstring_previews/milo_nhood.png
        """
        mdata[feature_key].obs["Nhood"] = mdata[feature_key].obsm["nhoods"][:, ix].toarray().ravel()  # type: ignore[union-attr]
        fig = sc_pl.embedding(
            mdata[feature_key],  # type: ignore[arg-type]
            basis,
            color="Nhood",
            size=30,
            title="Nhood" + str(ix),
            color_map=color_map,
            palette=palette,
            return_fig=return_fig,
            ax=ax,
            show=False,
            **kwargs,
        )

        if return_fig:
            return fig  # type: ignore[return-value]
        plt.show()
        return None

    @_doc_params(common_plot_args=doc_common_plot_args)
    @deprecated_arg(
        "alpha",
        Deprecation("1.1.0", "Use `padj_threshold`."),
    )
    def plot_da_beeswarm(  # pragma: no cover # noqa: D417
        self,
        mdata: MuData,
        *,
        feature_key: str = "rna",
        anno_col: str = "nhood_annotation",
        padj_threshold: float = 0.1,
        subset_nhoods: list[str] | None = None,
        palette: str | Sequence[str] | dict[str, str] | None = None,
        return_fig: bool = False,
        alpha: float | None = None,
    ) -> Figure | None:
        """Plot beeswarm plot of logFC against nhood labels.

        Args:
            mdata: MuData object
            feature_key: Key in mdata to the cell-level AnnData object.
            anno_col: Column in adata.uns['nhood_adata'].obs to use as annotation. (default: 'nhood_annotation'.)
            padj_threshold: Significance threshold. (default: 0.1)
            subset_nhoods: List of nhoods to plot. If None, plot all nhoods.
            palette: Name of Seaborn color palette for violinplots.
                     Defaults to pre-defined category colors for violinplots.
            alpha: Deprecated and will be removed in a future release. Use `padj_threshold`.
            {common_plot_args}

        Returns:
            If `return_fig` is `True`, returns the figure, otherwise `None`.

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")
            >>> milo.da_nhoods(mdata, design="~label")
            >>> milo.annotate_nhoods(mdata, anno_col="cell_type")
            >>> milo.plot_da_beeswarm(mdata)

        Preview:
            .. image:: /_static/docstring_previews/milo_da_beeswarm.png
        """
        if alpha is not None:
            padj_threshold = alpha

        try:
            nhood_adata = mdata["milo"].T.copy()  # type: ignore[union-attr]
        except KeyError:
            raise RuntimeError(
                "mdata should be a MuData object with two slots: feature_key and 'milo'. Run 'milopy.count_nhoods(adata)' first."
            ) from None

        try:
            nhood_adata.obs[anno_col]
        except KeyError:
            raise RuntimeError(
                f"Unable to find {anno_col} in mdata['milo'].var. Run 'milopy.utils.annotate_nhoods(adata, anno_col)' first"
            ) from None

        if subset_nhoods is not None:
            nhood_adata = nhood_adata[nhood_adata.obs[anno_col].isin(subset_nhoods)]

        try:
            nhood_adata.obs["logFC"]
        except KeyError:
            raise RuntimeError(
                "Unable to find 'logFC' in mdata.uns['nhood_adata'].obs. Run 'core.da_nhoods(adata)' first."
            ) from None

        anno_df = nhood_adata.obs[[anno_col, "logFC", "SpatialFDR"]].copy()
        anno_df["is_signif"] = anno_df["SpatialFDR"] < padj_threshold
        anno_df = anno_df[anno_df[anno_col] != "nan"]

        sorted_annos = (
            anno_df[[anno_col, "logFC"]]
            .groupby(anno_col, observed=True)
            .median()
            .sort_values("logFC", ascending=True)
            .index
        )

        try:
            obs_col = nhood_adata.uns["annotation_obs"]
            if palette is None:
                palette = dict(
                    zip(
                        mdata[feature_key].obs[obs_col].cat.categories,
                        mdata[feature_key].uns[f"{obs_col}_colors"],
                        strict=False,
                    )
                )
            sns.violinplot(
                data=anno_df,
                y=anno_col,
                x="logFC",
                order=sorted_annos,
                inner=None,
                orient="h",
                palette=palette,
                linewidth=0,
                density_norm="width",
            )
        except BaseException:  # noqa: BLE001
            sns.violinplot(
                data=anno_df,
                y=anno_col,
                x="logFC",
                order=sorted_annos,
                inner=None,
                orient="h",
                linewidth=0,
                density_norm="width",
            )
        sns.stripplot(
            data=anno_df,
            y=anno_col,
            x="logFC",
            order=sorted_annos,
            size=2,
            hue="is_signif",
            palette=["grey", "black"],
            orient="h",
            alpha=0.5,
        )
        plt.legend(
            loc="upper left", title=f"< {int(padj_threshold * 100)}% SpatialFDR", bbox_to_anchor=(1, 1), frameon=False
        )
        plt.axvline(x=0, ymin=0, ymax=1, color="black", linestyle="--")

        if return_fig:
            return plt.gcf()
        plt.show()
        return None

    @_doc_params(common_plot_args=doc_common_plot_args)
    def plot_nhood_counts_by_cond(  # pragma: no cover # noqa: D417
        self,
        mdata: MuData,
        test_var: str,
        *,
        subset_nhoods: list[str] | None = None,
        log_counts: bool = False,
        return_fig: bool = False,
        ax=None,
        show: bool = True,
    ) -> Figure | None:
        """Plot boxplot of cell numbers vs condition of interest.

        Args:
            mdata: MuData object storing cell level and nhood level information
            test_var: Name of column in adata.obs storing condition of interest (y-axis for boxplot)
            subset_nhoods: List of obs_names for neighbourhoods to include in plot. If None, plot all nhoods.
            log_counts: Whether to plot log1p of cell counts.
            {common_plot_args}

        Returns:
            If `return_fig` is `True`, returns the figure, otherwise `None`.
        """
        try:
            nhood_adata = mdata["milo"].T.copy()  # type: ignore[union-attr]
        except KeyError:
            raise RuntimeError(
                "mdata should be a MuData object with two slots: feature_key and 'milo'. Run milopy.count_nhoods(mdata) first"
            ) from None

        if test_var not in nhood_adata.var.columns:
            raise KeyError(
                f"{test_var!r} not found in mdata['milo'].obs. "
                "Run `milo.add_covariate_to_nhoods_obs(mdata, new_covariates=[<test_var>])` first."
            )

        if subset_nhoods is None:
            subset_nhoods = nhood_adata.obs_names

        pl_df = pd.DataFrame(nhood_adata[subset_nhoods].X.toarray(), columns=nhood_adata.var_names).melt(
            var_name=nhood_adata.uns["sample_col"], value_name="n_cells"
        )
        pl_df = pd.merge(pl_df, nhood_adata.var)
        # Seaborn handles categoricals cleanly; object dtype columns can produce odd ordering.
        if pl_df[test_var].dtype == "object":
            pl_df[test_var] = pl_df[test_var].astype("category")
        pl_df["log_n_cells"] = np.log1p(pl_df["n_cells"])
        if not log_counts:
            sns.boxplot(data=pl_df, x=test_var, y="n_cells", color="lightblue", ax=ax)
            sns.stripplot(data=pl_df, x=test_var, y="n_cells", color="black", s=3, ax=ax)
            if ax:
                ax.set_ylabel("# cells")
            else:
                plt.ylabel("# cells")
        else:
            sns.boxplot(data=pl_df, x=test_var, y="log_n_cells", color="lightblue", ax=ax)
            sns.stripplot(data=pl_df, x=test_var, y="log_n_cells", color="black", s=3, ax=ax)
            if ax:
                ax.set_ylabel("log(# cells + 1)")
            else:
                plt.ylabel("log(# cells + 1)")

        if ax:
            ax.tick_params(axis="x", rotation=90)
            ax.set_xlabel(test_var)
        else:
            plt.xticks(rotation=90)
            plt.xlabel(test_var)

        if return_fig:
            return plt.gcf()

        if ax is None:
            plt.show()

        if return_fig:
            return plt.gcf()
        if show:
            plt.show()

        return None

    def _nhood_subset_mask(
        self,
        names: np.ndarray,
        subset: pd.Series | np.ndarray | Sequence[int] | Sequence[str],
    ) -> np.ndarray:
        """Resolve ``subset_nhoods`` (boolean mask, integer indices, or neighbourhood names) to a boolean mask over ``names``."""
        if isinstance(subset, pd.Series | np.ndarray) and np.asarray(subset).dtype == bool:
            mask = np.asarray(subset, dtype=bool)
            if mask.shape[0] != len(names):
                raise ValueError("Boolean `subset_nhoods` must match the number of neighbourhoods.")
            return mask
        arr = np.asarray(list(subset))
        if np.issubdtype(arr.dtype, np.integer):
            mask = np.zeros(len(names), dtype=bool)
            mask[arr.astype(int)] = True
            return mask
        return np.isin(names.astype(str), arr.astype(str))

    def _group_nhoods_from_adjacency(
        self,
        adjacency: np.ndarray | CSBase,
        da_res: pd.DataFrame,
        is_da: np.ndarray,
        *,
        merge_discord: bool = False,
        overlap: int = 1,
        max_lfc_delta: float | None = None,
    ) -> np.ndarray:
        """Filter the neighbourhood adjacency graph and cluster it with Louvain.

        Edges are dropped between differentially abundant neighbourhoods with opposing logFC signs (unless ``merge_discord``), below ``overlap`` shared cells, or with an absolute logFC difference above ``max_lfc_delta``.

        Returns:
            Array of string group labels, one per row of ``da_res``.
        """
        if find_spec("igraph") is None:
            raise ImportError(
                "`group_nhoods` requires the optional GPL-licensed package 'igraph'. Install it with: pip install igraph"
            )

        connectivities = adjacency.tocsr() if isinstance(adjacency, CSBase) else csr_matrix(adjacency)
        edges = connectivities.tocoo()
        rows, cols, data = edges.row, edges.col, edges.data

        logfc = da_res["logFC"].to_numpy()
        keep = np.ones(data.shape[0], dtype=bool)
        if not merge_discord:
            signs = np.sign(logfc)
            keep &= ~(is_da[rows] & is_da[cols] & (signs[rows] * signs[cols] < 0))
        if overlap > 1:
            keep &= data >= overlap
        if max_lfc_delta is not None:
            keep &= np.abs(logfc[rows] - logfc[cols]) <= max_lfc_delta

        n = connectivities.shape[0]
        pruned = coo_matrix((data[keep], (rows[keep], cols[keep])), shape=(n, n))
        graph = sc._utils.get_igraph_from_adjacency((pruned > 0).astype(int).tocsr(), directed=False)
        return np.array(graph.community_multilevel(weights=None).membership, dtype=str)

    def group_nhoods(
        self,
        data: AnnData | MuData,
        *,
        feature_key: str = "milo",
        da_fdr: float = 0.1,
        overlap: int = 1,
        max_lfc_delta: float | None = None,
        merge_discord: bool = False,
        subset_nhoods: pd.Series | np.ndarray | Sequence[int] | Sequence[str] | None = None,
        key_added: str = "nhood_groups",
    ) -> None:
        """Group differentially abundant neighbourhoods into clusters with Louvain community detection.

        This is a Python re-implementation of miloR's ``groupNhoods``.
        All neighbourhoods are clustered on the neighbourhood graph in ``.varp["nhood_connectivities"]`` (built by :meth:`build_nhood_graph`) with Louvain community detection.
        Beforehand, edges between differentially abundant neighbourhoods (``SpatialFDR < da_fdr``) with discordant logFC signs are removed, and edges are optionally filtered by shared-cell overlap and logFC difference.
        Group labels are written to ``.var[key_added]``, with missing labels only for neighbourhoods excluded by ``subset_nhoods``.

        Requires the optional GPL-licensed ``igraph`` package.

        Args:
            data: AnnData with Milo results, or the MuData holding modality ``feature_key``.
            feature_key: Modality to use when ``data`` is a MuData.
            da_fdr: SpatialFDR threshold below which neighbourhoods are considered differentially abundant.
            overlap: Minimum number of shared cells for an edge between two neighbourhoods to be kept.
            max_lfc_delta: If given, drop edges between neighbourhoods whose logFC differs by more than this.
            merge_discord: If False, drop edges between differentially abundant neighbourhoods with opposite logFC signs.
            subset_nhoods: Restrict clustering to these neighbourhoods (boolean mask, integer indices, or names).
            key_added: Column in ``.var`` to store the group labels.

        Returns:
            Nothing, writes ``.var[key_added]`` in place.

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.kang_2018()
            >>> adata.obs["sample"] = adata.obs["replicate"].astype(str) + adata.obs["label"].astype(str)
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> sc.tl.umap(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="sample")
            >>> milo.da_nhoods(mdata, design="~label")
            >>> milo.build_nhood_graph(mdata)
            >>> milo.group_nhoods(mdata)
        """
        adata = data[feature_key] if isinstance(data, MuData) else data
        for col in ("SpatialFDR", "logFC"):
            if col not in adata.var:
                raise KeyError(f"`adata.var` must contain '{col}'; run `da_nhoods` first.")
        if "nhood_connectivities" not in adata.varp:
            raise KeyError("`adata.varp['nhood_connectivities']` is missing; run `build_nhood_graph` first.")

        fdr = adata.var["SpatialFDR"].to_numpy()
        if np.all(np.isnan(fdr)):
            raise ValueError("All `SpatialFDR` values are NaN; run `da_nhoods` before grouping.")
        is_da = fdr < da_fdr
        if not is_da.any():
            raise ValueError(f"No differentially abundant neighbourhoods at SpatialFDR < {da_fdr}.")

        names = adata.var_names.to_numpy()
        mask = (
            self._nhood_subset_mask(names, subset_nhoods)
            if subset_nhoods is not None
            else np.ones(len(names), dtype=bool)
        )

        labels = self._group_nhoods_from_adjacency(
            cast_matrix(adata.varp["nhood_connectivities"])[mask, :][:, mask],
            cast_frame(adata.var).loc[mask],
            is_da[mask],
            merge_discord=merge_discord,
            overlap=overlap,
            max_lfc_delta=max_lfc_delta,
        )

        groups = pd.Series(pd.NA, index=adata.var_names, dtype="object")
        groups[names[mask]] = labels
        adata.var[key_added] = pd.Categorical(groups)

    def annotate_cells_from_nhoods(
        self,
        data: MuData,
        *,
        feature_key: str = "rna",
        nhood_group_key: str = "nhood_groups",
        min_nhoods: int = 1,
        key_added: str = "nhood_groups",
    ) -> None:
        """Propagate neighbourhood group labels to individual cells.

        Each cell is assigned the neighbourhood group it belongs to most often across the neighbourhoods it is part of.
        Cells in fewer than ``min_nhoods`` labelled neighbourhoods receive a missing label.

        Args:
            data: MuData with the cell modality ``feature_key`` and Milo results in ``data["milo"]``.
            feature_key: Cell-level modality to annotate.
            nhood_group_key: Column in ``data["milo"].var`` with neighbourhood group labels, as written by :meth:`group_nhoods`.
            min_nhoods: Minimum number of labelled neighbourhoods a cell must belong to, to receive a label.
            key_added: Column in ``data[feature_key].obs`` to store the per-cell labels.

        Returns:
            Nothing, writes ``data[feature_key].obs[key_added]`` in place.
        """
        adata = data[feature_key]
        nhood_labels = data["milo"].var
        if nhood_group_key not in nhood_labels:
            raise KeyError(f"`data['milo'].var['{nhood_group_key}']` is missing; run `group_nhoods` first.")

        labels = nhood_labels[nhood_group_key].to_numpy()
        categories = pd.unique(pd.Series(labels).dropna())
        if len(categories) == 0:
            raise ValueError(f"'{nhood_group_key}' has no non-missing neighbourhood group labels.")

        nhoods = adata.obsm["nhoods"]
        nhoods = nhoods.tocsr() if isinstance(nhoods, CSBase) else csr_matrix(nhoods)  # type: ignore[arg-type]

        counts = np.column_stack([np.asarray(nhoods[:, labels == group].sum(axis=1)).ravel() for group in categories])
        total = counts.sum(axis=1)
        assigned = np.asarray(categories, dtype=object)[counts.argmax(axis=1)]
        assigned[total < max(min_nhoods, 1)] = pd.NA
        adata.obs[key_added] = pd.Categorical(assigned)

    def find_nhood_group_markers(
        self,
        data: AnnData | MuData,
        *,
        group_to_compare: str | None = None,
        baseline: str | None = None,
        nhood_group_key: str = "nhood_groups",
        sample_col: str = "sample",
        covariates: Collection[str] | None = None,
        feature_key: str = "rna",
        layer: str | None = None,
        n_top_genes: int | None = None,
        var_names: Collection[str] | None = None,
        solver: Literal["pydeseq2", "edger"] = "pydeseq2",
    ) -> pd.DataFrame:
        """Find marker genes of neighbourhood groups with pseudobulk differential expression.

        Cells are aggregated into pseudobulk samples per (``sample_col``, ``nhood_group_key``) combination and tested for differential expression between groups, reusing pertpy's :class:`~pertpy.tools.PyDESeq2` and :class:`~pertpy.tools.EdgeR` methods.
        With both ``group_to_compare`` and ``baseline`` a single two-group contrast is run, otherwise each group is tested against all others.
        Neighbourhood group labels are expected at the cell level, as written by :meth:`annotate_cells_from_nhoods`.

        Args:
            data: AnnData, or the MuData holding the cell modality ``feature_key``.
            group_to_compare: Group to test in a two-group contrast; must be a level of ``nhood_group_key``.
            baseline: Reference group in a two-group contrast; must be a level of ``nhood_group_key``.
            nhood_group_key: Column in ``.obs`` with per-cell neighbourhood group labels; cells with missing labels are dropped.
            sample_col: Column in ``.obs`` identifying the samples to pseudobulk over.
            covariates: Additional ``.obs`` columns to include in the design formula.
            feature_key: Modality to use when ``data`` is a MuData.
            layer: Layer with raw counts to aggregate; ``X`` is used if None.
            n_top_genes: If given, restrict testing to this many highly variable genes.
            var_names: If given, restrict testing to these genes; overrides ``n_top_genes``.
            solver: Differential expression backend, ``"pydeseq2"`` or ``"edger"``.

        Returns:
            A :class:`~pandas.DataFrame` with one row per gene and columns ``variable``, ``log_fc``, ``p_value`` and ``adj_p_value``, plus a ``group`` column when testing one-vs-rest.

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.kang_2018()
            >>> adata.obs["sample"] = adata.obs["replicate"].astype(str) + adata.obs["label"].astype(str)
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> sc.tl.umap(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="sample")
            >>> milo.da_nhoods(mdata, design="~label")
            >>> milo.build_nhood_graph(mdata)
            >>> milo.group_nhoods(mdata)
            >>> milo.annotate_cells_from_nhoods(mdata)
            >>> markers = milo.find_nhood_group_markers(mdata, sample_col="sample")
        """
        adata = data[feature_key] if isinstance(data, MuData) else data
        covariates = list(covariates) if covariates is not None else []

        for col in (nhood_group_key, sample_col, *covariates):
            if col not in adata.obs:
                raise KeyError(f"'{col}' not found in `adata.obs`.")
        if var_names is not None:
            missing = set(var_names) - set(adata.var_names)
            if missing:
                raise KeyError(f"`var_names` not in `adata.var_names`: {sorted(missing)}.")

        two_group = group_to_compare is not None or baseline is not None
        if two_group and (group_to_compare is None or baseline is None):
            raise ValueError("Provide both `group_to_compare` and `baseline`, or neither for one-vs-rest testing.")

        groups = adata.obs[nhood_group_key].astype("category")
        adata = adata[groups.notna()]
        if two_group:
            levels = groups.cat.categories
            for name, value in (("group_to_compare", group_to_compare), ("baseline", baseline)):
                if value not in levels:
                    raise ValueError(f"`{name}` '{value}' is not a level of '{nhood_group_key}' ({list(levels)}).")
            if group_to_compare == baseline:
                raise ValueError("`group_to_compare` and `baseline` must differ.")

        by = list(dict.fromkeys([sample_col, nhood_group_key, *covariates]))
        pdata = sc.get.aggregate(adata, by=by, func="sum", use=A.layers[layer])  # type: ignore[arg-type]
        pdata.X = to_dense(pdata.layers["sum"])
        if pdata.obs[nhood_group_key].nunique() < 2:
            raise ValueError(f"Fewer than two groups in '{nhood_group_key}' after aggregation.")

        if var_names is not None:
            pdata = pdata[:, list(var_names)].copy()
        elif n_top_genes:
            norm = pdata.copy()
            sc.pp.normalize_total(norm)
            sc.pp.log1p(norm)
            sc.pp.highly_variable_genes(norm, n_top_genes=min(n_top_genes, norm.n_vars))
            pdata = pdata[:, norm.var["highly_variable"].to_numpy()].copy()

        if solver == "pydeseq2":
            if find_spec("pydeseq2") is None:
                raise ImportError("The 'pydeseq2' solver requires pydeseq2. Install it with: pip install pydeseq2")
            from pertpy.tools._differential_gene_expression._pydeseq2 import PyDESeq2

            model_cls: type = PyDESeq2
        elif solver == "edger":
            from pertpy.tools._differential_gene_expression._edger import EdgeR

            model_cls = EdgeR
        else:
            raise ValueError(f"Unknown solver {solver!r}; use 'pydeseq2' or 'edger'.")

        def _contrast(pbulk: AnnData, column: str, ref: str, alt: str) -> pd.DataFrame:
            design = "~" + " + ".join([*covariates, column])
            with contextlib.redirect_stdout(io.StringIO()):
                model = model_cls(pbulk, design=design)
                model.fit()
                res = model.test_contrasts(model.contrast(column=column, baseline=ref, group_to_compare=alt))
            return res[["variable", "log_fc", "p_value", "adj_p_value"]].reset_index(drop=True)

        if baseline is not None and group_to_compare is not None:
            return _contrast(pdata, nhood_group_key, baseline, group_to_compare)

        results = []
        for group in pdata.obs[nhood_group_key].cat.categories:
            recoded = pdata.copy()
            recoded.obs["nhood_group_ovr"] = pd.Categorical(
                np.where(recoded.obs[nhood_group_key] == group, str(group), "rest"),
                categories=["rest", str(group)],
            )
            res = _contrast(recoded, "nhood_group_ovr", "rest", str(group))
            res["group"] = group
            results.append(res)
        return pd.concat(results, ignore_index=True)
