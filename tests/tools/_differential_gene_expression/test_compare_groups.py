from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

if find_spec("formulaic_contrasts") is None or find_spec("formulaic") is None:
    pytestmark = pytest.mark.skip(reason="formulaic_contrasts and formulaic not available")

from pertpy.tools._differential_gene_expression import AVAILABLE_METHODS


@pytest.mark.parametrize("method", AVAILABLE_METHODS)
@pytest.mark.parametrize("paired_by", ["pairing", None])
def test_unified_api_single_group(test_adata_minimal, method, paired_by):
    """
    Test that all methods implement the unified API.

    Here, we don't check the correctness of the results
    (we have the method-specific tests for that), but rather that the interface works
    as expected and the format of the resulting data frame is what we expect.
    """
    res_df = method.compare_groups(
        adata=test_adata_minimal, column="condition", baseline="A", groups_to_compare="B", paired_by=paired_by
    )
    assert res_df.shape[0] == test_adata_minimal.shape[1], "The result dataframe must contain a value for each var name"
    assert {"variable", "p_value", "log_fc", "adj_p_value"} - set(res_df.columns) == set(), (
        "Mandated column names not in result df"
    )
    assert np.all((res_df["p_value"] >= 0) & (res_df["p_value"] <= 1))
    assert np.all((res_df["adj_p_value"] >= 0) & (res_df["adj_p_value"] <= 1))
    assert np.all(res_df["adj_p_value"] >= res_df["p_value"])


@pytest.mark.parametrize("method", AVAILABLE_METHODS)
def test_unified_api_multiple_groups(test_adata_minimal, method):
    """
    Test that all methods implement the unified API.

    Here, we don't check the correctness of the results
    (we have the method-specific tests for that), but rather that the interface works
    as expected and the format of the resulting data frame is what we expect.
    """
    res_df = method.compare_groups(
        adata=test_adata_minimal,
        column="donor",
        baseline="D0",
        groups_to_compare=["D1", "D2", "D3"],
        paired_by=None,  # No pairing possible here.
    )
    assert res_df.shape[0] == 3 * test_adata_minimal.shape[1], (
        "The result dataframe must contain a value for each var name"
    )
    assert {"variable", "p_value", "log_fc", "adj_p_value"} - set(res_df.columns) == set(), (
        "Mandated column names not in result df"
    )
    assert np.all((res_df["p_value"] >= 0) & (res_df["p_value"] <= 1))
    assert np.all((res_df["adj_p_value"] >= 0) & (res_df["adj_p_value"] <= 1))
    assert np.all(res_df["adj_p_value"] >= res_df["p_value"])


@pytest.mark.parametrize("method", AVAILABLE_METHODS)
def test_unified_api_layer(test_adata_minimal, method):
    """Test that `layer` is tested instead of `.X`."""
    adata = test_adata_minimal.copy()
    adata.layers["counts"] = adata.X.copy()
    adata.X = adata.X[np.random.default_rng(0).permutation(adata.n_obs)]

    kwargs = {"column": "condition", "baseline": "A", "groups_to_compare": "B"}
    pd.testing.assert_frame_equal(
        method.compare_groups(adata=adata, layer="counts", **kwargs),
        method.compare_groups(adata=test_adata_minimal, **kwargs),
    )


@pytest.mark.parametrize("method", AVAILABLE_METHODS)
def test_unified_api_mask(test_adata, method):
    """Test that `mask` restricts the tests to the variables selected in `.var`."""
    test_adata.var["selected"] = np.arange(test_adata.n_vars) % 2 == 0

    kwargs = {"column": "condition", "baseline": "A", "groups_to_compare": "B"}
    res_df = method.compare_groups(adata=test_adata, mask="selected", **kwargs)
    pd.testing.assert_frame_equal(
        res_df, method.compare_groups(adata=test_adata[:, test_adata.var["selected"]].copy(), **kwargs)
    )
    assert set(res_df["variable"]) == set(test_adata.var_names[test_adata.var["selected"]])
    assert res_df["p_value"].notna().all()
