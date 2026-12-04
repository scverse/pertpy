import inspect
from collections.abc import Callable
from functools import wraps
from typing import Any, cast

import numpy as np

from pertpy._types import RNGLike, SeedLike


class _LegacySeed:
    """An `rng` that keeps its pre-SPEC 7 meaning."""

    __slots__ = ("value",)
    value: Any

    def __init__(self, value: Any) -> None:
        self.value = value


_REQUIRED = object()


def _is_legacy(rng: object) -> bool:
    """Whether `rng` is a legacy seed."""
    return isinstance(rng, _LegacySeed)


def _as_legacy(value: object) -> SeedLike:
    """Wrap `value` as a legacy seed."""
    return cast("SeedLike", _LegacySeed(value))


def _unwrap(rng: SeedLike | RNGLike | _LegacySeed | None) -> SeedLike | RNGLike | None:
    """The value of a legacy seed, or `rng` unchanged."""
    return rng.value if isinstance(rng, _LegacySeed) else rng


def _int_seed(rng: SeedLike | RNGLike | _LegacySeed | None) -> int:
    """An integer seed for libraries that take no :class:`~numpy.random.Generator`."""
    rng = _unwrap(rng)
    if isinstance(rng, int | np.integer):
        return int(rng)
    return int(np.random.default_rng(rng).integers(np.iinfo(np.int32).max))


def _sklearn_random_state(rng: SeedLike | RNGLike | _LegacySeed | None) -> int | np.random.RandomState | None:
    """A `random_state` for scikit-learn or pynndescent."""
    if isinstance(rng, _LegacySeed) and not isinstance(rng.value, np.random.Generator):
        return rng.value
    return _int_seed(rng)


def _transition_to_rng[**P, R](
    old_name: str, legacy_default: object = _REQUIRED
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Rename `old_name` to `rng` following SPEC 7's transition rules."""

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
