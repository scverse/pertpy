from importlib.util import find_spec
from typing import Literal
from urllib.error import URLError

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

PYDESEQ2_AVAILABLE = find_spec("pydeseq2") is not None


def _load_example_data(modality: Literal["raw_counts", "metadata"]) -> pd.DataFrame:
    if not PYDESEQ2_AVAILABLE:
        pytest.skip("pydeseq2 not available")

    from pydeseq2.datasets import load_example_data

    try:
        return load_example_data(modality=modality, dataset="synthetic", debug=False)
    except URLError as e:
        pytest.skip(f"pydeseq2 example data unavailable: {e}")


@pytest.fixture
def test_counts():
    return _load_example_data("raw_counts")


@pytest.fixture
def test_metadata():
    return _load_example_data("metadata")


@pytest.fixture
def test_adata(test_counts, test_metadata):
    return ad.AnnData(X=test_counts, obs=test_metadata)


@pytest.fixture(params=[np.array, sp.csr_matrix, sp.csc_matrix])
def test_adata_minimal(request):
    matrix_format = request.param
    n_obs = 80
    n_donors = n_obs // 4
    rng = np.random.default_rng(9)  # make tests deterministic
    obs = pd.DataFrame(
        {
            "condition": ["A", "B"] * (n_obs // 2),
            "donor": sum(([f"D{i}"] * n_donors for i in range(n_obs // n_donors)), []),
            "other": (["X"] * (n_obs // 4)) + (["Y"] * ((3 * n_obs) // 4)),
            "pairing": sum(([str(i), str(i)] for i in range(n_obs // 2)), []),
            "continuous": [rng.uniform(0, 1) * 4000 for _ in range(n_obs)],
        },
    )
    var = pd.DataFrame(index=[f"gene{i}" for i in range(1, 11)])
    group1 = rng.negative_binomial(20, 0.1, n_obs // 2)  # large mean
    group2 = rng.negative_binomial(5, 0.5, n_obs // 2)  # small mean

    condition_data = np.empty((n_obs,), dtype=group1.dtype)
    condition_data[0::2] = group1
    condition_data[1::2] = group2

    donor_data = np.empty((n_obs,), dtype=group1.dtype)
    donor_data[0:n_donors] = group2[:n_donors]
    donor_data[n_donors : (2 * n_donors)] = group1[n_donors:]

    donor_data[(2 * n_donors) : (3 * n_donors)] = group2[:n_donors]
    donor_data[(3 * n_donors) :] = group1[n_donors:]

    null_genes = rng.negative_binomial(5, rng.uniform(0.05, 0.5, 8), size=(n_obs, 8))

    X = matrix_format(np.column_stack([condition_data, donor_data, null_genes]))

    return ad.AnnData(X=X, obs=obs, var=var)
