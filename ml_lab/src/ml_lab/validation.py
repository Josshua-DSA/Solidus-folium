"""Purged chronological multi-ticker walk-forward cross-validation."""
from __future__ import annotations

import math
from typing import Iterator

import numpy as np


class PurgedWalkForwardCV:
    """Splits strictly on sorted unique dates with label-overlap purge and embargo."""

    def __init__(
        self,
        *,
        n_splits: int = 4,
        horizon_bars: int = 5,
        min_train_frac: float = 0.4,
    ) -> None:
        self.n_splits = n_splits
        self.horizon_bars = horizon_bars
        self.min_train_frac = min_train_frac

    def split(
        self,
        entry_dates: np.ndarray,
        label_end_dates: np.ndarray,
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        unique_dates = np.sort(np.unique(entry_dates))
        n_dates = len(unique_dates)
        embargo_bars = max(self.horizon_bars, math.ceil(0.01 * n_dates))
        min_train = max(30, int(n_dates * self.min_train_frac))
        remaining = n_dates - min_train
        if remaining < self.n_splits:
            raise ValueError(f"Not enough unique dates ({n_dates}) for {self.n_splits} folds")
        test_len = max(10, remaining // self.n_splits)

        for fold_id in range(self.n_splits):
            test_start_pos = min_train + fold_id * test_len
            test_end_pos = (
                n_dates - 1
                if fold_id == self.n_splits - 1
                else min(n_dates - 1, test_start_pos + test_len - 1)
            )
            if test_start_pos > test_end_pos:
                break
            test_start = unique_dates[test_start_pos]
            test_end = unique_dates[test_end_pos]

            test_mask = (entry_dates >= test_start) & (entry_dates <= test_end)
            embargo_end_pos = min(n_dates - 1, test_end_pos + embargo_bars)
            embargo_end = unique_dates[embargo_end_pos]

            train_before = (entry_dates < test_start) & (label_end_dates < test_start)
            train_after = entry_dates > embargo_end
            train_mask = train_before | train_after

            train_idx = np.flatnonzero(train_mask)
            test_idx = np.flatnonzero(test_mask)
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            yield fold_id, train_idx, test_idx
