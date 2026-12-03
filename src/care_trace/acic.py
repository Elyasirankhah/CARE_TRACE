"""ACIC 2016 column guard.

``input_2016`` names its columns ``x_1`` through ``x_58``. The package
manual lists Collaborative Perinatal Project variables and does not state
that this list is the column order. Arm B is not built from that list.
"""

from __future__ import annotations


def deidentified_names(n_columns: int = 58) -> list[str]:
    return [f"x_{index}" for index in range(1, n_columns + 1)]


def arm_b_is_defined(column_names: list[str]) -> bool:
    """Return whether the file itself names demographic and clinical columns."""
    return list(column_names) != deidentified_names(len(column_names))
