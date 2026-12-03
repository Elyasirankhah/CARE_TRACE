"""Treatment indicators defined from time since the index event.

T = 1 means the exposure occurred inside the prespecified window.
The indicator is never flipped to match a prevalence target.
"""

from __future__ import annotations

import numpy as np


def early_treatment_indicator(
    days_from_index: np.ndarray,
    window: tuple[int, int] = (0, 3),
) -> np.ndarray:
    """Return 1 when days_from_index falls inside ``window``, inclusive.

    Non-finite values (missing procedure dates) are coded 0: no observed
    exposure inside the window. Callers that need a different missingness
    rule must apply it before calling this function.
    """
    if window[0] > window[1]:
        raise ValueError(f"window start {window[0]} is after end {window[1]}")

    days = np.asarray(days_from_index, dtype=float)
    indicator = np.zeros(days.shape, dtype=np.int8)
    finite = np.isfinite(days)
    inside = (days >= window[0]) & (days <= window[1])
    indicator[finite & inside] = 1
    return indicator
