import inspect
from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from scipy import sparse

CSBase = sparse.csr_matrix | sparse.csc_matrix | sparse.csr_array | sparse.csc_array
CSRBase = sparse.csr_matrix
CSCBase = sparse.csc_matrix
SpBase = sparse.spmatrix

SeedLike = int | np.integer | Sequence[int] | np.random.SeedSequence
RNGLike = np.random.Generator | np.random.BitGenerator


class _LegacySeed:
    """A seed that keeps the meaning it had before SPEC 7: an omitted `rng` or one passed by its former name or position."""

    __slots__ = ("value",)
    value: Any

    def __init__(self, value: Any) -> None:
        self.value = value


_REQUIRED = object()


def _is_legacy(rng: object) -> bool:
    """Whether `rng` keeps the meaning it had before SPEC 7, see :func:`_transition_to_rng`."""
    return isinstance(rng, _LegacySeed)


def _as_legacy(value: object) -> SeedLike:
    """Wrap `value` as a :class:`_LegacySeed` that a decorated function passes on unchanged."""
    return cast("SeedLike", _LegacySeed(value))


def _unwrap(rng: SeedLike | RNGLike | _LegacySeed | None) -> SeedLike | RNGLike | None:
    """The legacy seed itself, or `rng` unchanged, for consumers that take both, such as :func:`numpy.random.default_rng` and :func:`scanpy.pp.sample`."""
    return rng.value if isinstance(rng, _LegacySeed) else rng


def _int_seed(rng: SeedLike | RNGLike | _LegacySeed | None) -> int:
    """An integer seed for libraries that take no :class:`~numpy.random.Generator`, such as scikit-learn and JAX.

    A legacy integer seed passes through so it keeps its random stream; anything else draws one from :func:`numpy.random.default_rng`.
    """
    rng = _unwrap(rng)
    if isinstance(rng, int | np.integer):
        return int(rng)
    return int(np.random.default_rng(rng).integers(np.iinfo(np.int32).max))


def _sklearn_random_state(rng: SeedLike | RNGLike | _LegacySeed | None) -> int | np.random.RandomState | None:
    """A `random_state` for scikit-learn or pynndescent: a legacy seed as it was given, anything else as an integer drawn from it."""
    if isinstance(rng, _LegacySeed) and not isinstance(rng.value, np.random.Generator):
        return rng.value
    return _int_seed(rng)


def _transition_to_rng[**P, R](
    old_name: str, legacy_default: object = _REQUIRED
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Move an argument from `old_name` to `rng` following SPEC 7.

    `rng` passed by keyword is normalized with :func:`numpy.random.default_rng`.
    An omitted `rng`, the former keyword `old_name` and a positional value keep their former meaning as a :class:`_LegacySeed`, with `legacy_default` as the former default.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        params = list(inspect.signature(func).parameters.values())
        position = next(
            (i for i, p in enumerate(params) if p.name == "rng" and p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD),
            None,
        )

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            if old_name in kwargs:
                if "rng" in kwargs:
                    raise TypeError(f"{func.__name__}() got both `rng` and its former name `{old_name}`.")
                kwargs["rng"] = _LegacySeed(kwargs.pop(old_name))
            elif "rng" in kwargs:
                if not isinstance(kwargs["rng"], _LegacySeed):
                    kwargs["rng"] = np.random.default_rng(cast("SeedLike | RNGLike | None", kwargs["rng"]))
            elif position is not None and len(args) > position:
                if not isinstance(args[position], _LegacySeed):
                    args = (*args[:position], _LegacySeed(args[position]), *args[position + 1 :])  # type: ignore[assignment]
            elif legacy_default is not _REQUIRED:
                kwargs["rng"] = _LegacySeed(legacy_default)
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
