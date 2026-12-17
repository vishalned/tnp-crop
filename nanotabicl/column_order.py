"""Column groups of CY-Bench's tabular features, and a group-wise column reordering.

A column is `<variable>_<stat>_<block>` or a static feature (`nanotabicl/cybench_features.py`).
Its group is its variable (`prec` holds `prec_sum` and `prec_max`; `cum_*` and `gdd` are their own
variables) or ``static``: 15 dynamic groups plus ``static``. Used by the grouped permutation importance
(`analysis/feature_importance/groups.py`) and by the modality-order test (exp_16), which shuffles the
order of the groups but keeps the columns of each group, and so the time blocks, in their order.
"""

import numpy as np

from nanotabicl.cybench_features import SOURCES, STATIC_FEATURES, variable_of

_STAT_TO_VARIABLE = {f"{var}_{stat}": var for _, _, stats in SOURCES.values() for var, ss in stats.items() for stat in ss}


def column_group(name: str) -> str:
    """Group of a column name: its dynamic variable, or ``static``."""
    if name in STATIC_FEATURES:
        return "static"
    key = variable_of(name)
    if key not in _STAT_TO_VARIABLE:
        raise KeyError(f"Column {name!r} belongs to no group.")
    return _STAT_TO_VARIABLE[key]


def group_order(names) -> list:
    """The groups in the order they first appear among the column names."""
    return list(dict.fromkeys(column_group(n) for n in names))


def group_permutation(names, seed: int) -> np.ndarray:
    """Column indices that put the groups in a random order (drawn with `seed`), keeping the order inside each group.

    >>> names = ["tmax_max_0", "tmax_max_1", "prec_sum_0", "prec_max_0", "awc"]
    >>> perm = group_permutation(names, 0)
    >>> sorted(perm.tolist()) == list(range(5))
    True
    >>> [names[j] for j in group_permutation(names, 0) if names[j].startswith("tmax")]
    ['tmax_max_0', 'tmax_max_1']
    """
    names = list(names)
    groups = group_order(names)
    shuffled = [groups[i] for i in np.random.default_rng(seed).permutation(len(groups))]
    members = {g: [j for j, n in enumerate(names) if column_group(n) == g] for g in groups}
    return np.array([j for g in shuffled for j in members[g]], dtype=int)
