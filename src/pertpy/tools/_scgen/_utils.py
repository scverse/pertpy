from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def extractor(
    data,
    cell_type,
    *,
    condition_key,
    cell_type_key,
    ctrl_key,
    stim_key,
):
    """Returns a list of `data` files while filtering for a specific `cell_type`.

    Args:
        data: `~anndata.AnnData` Annotated data matrix
        cell_type: Specific cell type to be extracted from `data`.
        condition_key: Key for `.obs` of `data` where conditions can be found.
        cell_type_key: Key for `.obs` of `data` where cell types can be found.
        ctrl_key: Key for `control` part of the `data` found in `condition_key`.
        stim_key: Key for `stimulated` part of the `data` found in `condition_key`.

    Returns:
        List of `data` files while filtering for a specific `cell_type`.

    Example:
        .. code-block:: python

            import Scgen
            import anndata

            train_data = anndata.read("./data/train.h5ad")
            test_data = anndata.read("./data/test.h5ad")
            train_data_extracted_list = extractor(
                train_data,
                "CD4T",
                condition_key="conditions",
                cell_type_key="cell_type",
                ctrl_key="control",
                stim_key="stimulated",
            )
    """
    cell_with_both_condition = data[data.obs[cell_type_key] == cell_type]
    condition_1 = data[(data.obs[cell_type_key] == cell_type) & (data.obs[condition_key] == ctrl_key)]
    condition_2 = data[(data.obs[cell_type_key] == cell_type) & (data.obs[condition_key] == stim_key)]
    training = data[~((data.obs[cell_type_key] == cell_type) & (data.obs[condition_key] == stim_key))]

    return [training, condition_1, condition_2, cell_with_both_condition]


def balancer(labels: pd.Series, rng: np.random.Generator) -> np.ndarray:
    """Upsamples every cell type to the size of the largest one.

    Args:
        labels: Cell type of every cell.
        rng: Random number generator for the upsampling.

    Returns:
        Positional indices into ``labels`` with equally many cells per cell type.
    """
    labels_arr = np.asarray(labels)
    class_names, class_pop = np.unique(labels_arr, return_counts=True)
    max_number = class_pop.max()
    index_all = []
    for cls in class_names:
        index_cls = np.flatnonzero(labels_arr == cls)
        index_all.append(index_cls[rng.choice(len(index_cls), max_number)])

    return np.concatenate(index_all)
