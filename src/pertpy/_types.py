from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

CSBase = sparse.csr_matrix | sparse.csc_matrix | sparse.csr_array | sparse.csc_array
CSRBase = sparse.csr_matrix
CSCBase = sparse.csc_matrix
SpBase = sparse.spmatrix

SeedLike = int | np.integer | Sequence[int] | np.random.SeedSequence
RNGLike = np.random.Generator | np.random.BitGenerator


RankGenesMethod = Literal["logreg", "t-test", "wilcoxon", "t-test_overestim_var"]


def require_frame(df: object) -> pd.DataFrame:
    """Return an annotation frame such as :attr:`~anndata.AnnData.obs` if it is a :class:`~pandas.DataFrame`.

    Lazily read `AnnData` objects hold a `Dataset2D` instead, which pertpy does not support.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame, found {type(df).__name__}. "
            "Load lazily read AnnData objects into memory with `to_memory()` first."
        )
    return df


def require_matrix(X: object) -> np.ndarray | CSBase:
    """Return a matrix such as :attr:`~anndata.AnnData.X` if it is a NumPy array or a CSR or CSC matrix.

    `AnnData` also holds backed, Dask and other containers, which pertpy does not support.
    """
    if not isinstance(X, np.ndarray | CSBase):
        raise TypeError(f"Expected a NumPy array or a CSR or CSC matrix, found {type(X).__name__}.")
    return X


def require_dense(X: object) -> np.ndarray:
    """Return a matrix if it is a NumPy array, for code that does not support sparse matrices.

    Unlike :func:`fast_array_utils.conv.to_dense`, this does not densify anything.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError(f"Expected a NumPy array, found {type(X).__name__}.")
    return X


def require_anndata(data: object) -> AnnData:
    """Return a modality such as `mdata["rna"]` if it is an :class:`~anndata.AnnData`.

    `MuData` objects can be nested, which pertpy does not support.
    """
    if not isinstance(data, AnnData):
        raise TypeError(f"Expected an AnnData object, found {type(data).__name__}.")
    return data
