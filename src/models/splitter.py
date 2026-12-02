"""Purged & Embargoed Expanding Walk-Forward Splitter for financial time series."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    """Single expanding walk-forward fold defined strictly by trading dates."""

    fold_id: int
    train_dates: np.ndarray
    val_dates: np.ndarray
    test_dates: np.ndarray

    @property
    def summary(self) -> str:
        return (
            f"Fold {self.fold_id}: "
            f"Train[{pd.Timestamp(self.train_dates[0]).date()}..{pd.Timestamp(self.train_dates[-1]).date()}] ({len(self.train_dates)}d) | "
            f"Val[{pd.Timestamp(self.val_dates[0]).date()}..{pd.Timestamp(self.val_dates[-1]).date()}] ({len(self.val_dates)}d) | "
            f"Test[{pd.Timestamp(self.test_dates[0]).date()}..{pd.Timestamp(self.test_dates[-1]).date()}] ({len(self.test_dates)}d)"
        )


def generate_walk_forward_folds(
    dates: pd.Series | np.ndarray,
    min_train_days: int = 750,
    val_days: int = 125,
    test_days: int = 125,
    purge_days: int = 5,
    step_days: int = 125,
) -> List[WalkForwardFold]:
    """Generate expanding walk-forward folds with purge gaps equal to label horizon.

    Timeline of each fold:
        [0 .. train_end) -> purge_days -> [val_start .. val_end) -> purge_days -> [test_start .. test_end)
    """
    unique_dates = np.sort(pd.to_datetime(pd.Series(dates)).dt.normalize().unique())
    n = len(unique_dates)

    min_required = min_train_days + purge_days + val_days + purge_days + 20
    if n < min_required:
        raise ValueError(
            f"Insufficient trading dates ({n}) for walk-forward split "
            f"(need at least {min_required} dates)."
        )

    folds: List[WalkForwardFold] = []
    train_end = min_train_days
    fold_id = 1

    while True:
        val_start = train_end + purge_days
        val_end = val_start + val_days
        test_start = val_end + purge_days
        test_end = min(test_start + test_days, n)

        if test_start >= n or (test_end - test_start) < 20:
            break

        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_dates=unique_dates[:train_end],
                val_dates=unique_dates[val_start:val_end],
                test_dates=unique_dates[test_start:test_end],
            )
        )
        fold_id += 1
        train_end += step_days
        if test_end >= n:
            break

    return folds


def get_final_train_val_dates(
    dates: pd.Series | np.ndarray,
    val_days: int = 125,
    purge_days: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split all available labeled dates into final (train_dates, val_dates) for production model."""
    unique_dates = np.sort(pd.to_datetime(pd.Series(dates)).dt.normalize().unique())
    n = len(unique_dates)
    if n <= val_days + purge_days + 50:
        raise ValueError(f"Not enough labeled dates ({n}) for final train/val split.")

    val_start = n - val_days
    train_end = val_start - purge_days
    return unique_dates[:train_end], unique_dates[val_start:]
