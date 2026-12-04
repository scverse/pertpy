from collections.abc import Callable, Sequence
from functools import wraps
from typing import Literal, cast

import numpy as np
import pandas as pd
from scipy import sparse

CSBase = sparse.csr_matrix | sparse.csc_matrix | sparse.csr_array | sparse.csc_array
CSRBase = sparse.csr_matrix
CSCBase = sparse.csc_matrix
SpBase = sparse.spmatrix

SeedLike = int | np.integer | Sequence[int] | np.random.SeedSequence
RNGLike = np.random.Generator | np.random.BitGenerator


def _int_seed(rng: SeedLike | RNGLike | None) -> int:
    """An integer seed for libraries that take no :class:`~numpy.random.Generator`, such as scikit-learn and JAX.

    Integers pass through, so they keep the random streams they had.
    Anything else seeds :func:`numpy.random.default_rng` to draw one, so `None` gives fresh entropy instead of NumPy's global random state.
    """
    if isinstance(rng, int | np.integer):
        return int(rng)
    return int(np.random.default_rng(rng).integers(np.iinfo(np.int32).max))


def _transition_to_rng[**P, R](old_name: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Accept `old_name`, the former name of the `rng` argument, as a keyword alias of `rng` (SPEC 7)."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            if old_name in kwargs:
                if "rng" in kwargs:
                    raise TypeError(f"{func.__name__}() got both `rng` and its former name `{old_name}`.")
                kwargs["rng"] = kwargs.pop(old_name)
            return func(*args, **kwargs)

        return wrapper

    return decorator


RankGenesMethod = Literal["logreg", "t-test", "wilcoxon", "t-test_overestim_var"]


def cast_matrix(X: object) -> np.ndarray | CSBase:
    """Cast a matrix such as :attr:`~anndata.AnnData.X` to the types pertpy operates on.

    `AnnData` types its matrices as a union that also includes backed, dask and cupy containers,
    none of which the functions using this cast accept.
    Like every `cast`, this only informs the type checker and does not convert anything at runtime.
    """
    return cast("np.ndarray | CSBase", X)


def cast_dense(X: object) -> np.ndarray:
    """Cast a matrix that the surrounding code only supports as a dense array.

    Unlike :func:`fast_array_utils.conv.to_dense`, this does not densify anything, see :func:`cast_matrix`.
    """
    return cast("np.ndarray", X)


def cast_frame(df: object) -> pd.DataFrame:
    """Cast an annotation frame such as :attr:`~anndata.AnnData.obs` to a :class:`~pandas.DataFrame`.

    `AnnData` also types them as the `Dataset2D` of a lazily read object, which the functions using this cast
    do not accept, see :func:`cast_matrix`.
    """
    return cast("pd.DataFrame", df)
