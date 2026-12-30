"""Chronological Triple Barrier Labeling returning (label, touch_idx)."""
from __future__ import annotations

import numpy as np


def label_triple_barrier(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    barrier_pct: float = 0.03,
    horizon: int = 5,
    both_hit_label: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, touch_indices) where labels are {0: LOSS, 1: NEUTRAL, 2: PROFIT}.

    Tail rows lacking full `horizon` bars get label = -1 and touch_idx = -1.
    Checks exact [t+1 .. t+horizon] chronologically day-by-day.
    """
    n = len(close)
    labels = np.full(n, -1, dtype=np.int64)
    touch_idx = np.full(n, -1, dtype=np.int64)

    for t in range(n - horizon):
        entry = float(close[t])
        if entry <= 0.0 or not np.isfinite(entry):
            continue
        upper = entry * (1.0 + barrier_pct)
        lower = entry * (1.0 - barrier_pct)
        chosen = 1
        chosen_idx = t + horizon
        for j in range(t + 1, t + horizon + 1):
            hit_up = high[j] >= upper
            hit_dn = low[j] <= lower
            if hit_up and hit_dn:
                chosen = both_hit_label
                chosen_idx = j
                break
            if hit_up:
                chosen = 2
                chosen_idx = j
                break
            if hit_dn:
                chosen = 0
                chosen_idx = j
                break
        labels[t] = chosen
        touch_idx[t] = chosen_idx
    return labels, touch_idx
