"""Vietnam trading calendar utilities (including VN30F1M expiry dates)."""

from __future__ import annotations

import calendar
from datetime import date

import numpy as np
import pandas as pd


def get_third_thursday(year: int, month: int) -> pd.Timestamp:
    """Return the 3rd Thursday of the given month (VN30F1M futures expiry date)."""
    cal = calendar.monthcalendar(year, month)
    thursdays = [week[calendar.THURSDAY] for week in cal if week[calendar.THURSDAY] != 0]
    day = thursdays[2]
    return pd.Timestamp(date(year, month, day))


def add_vn_calendar_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add calendar and VN30 derivatives expiry features using only trading dates.

    Features added:
      - day_of_week: 0 (Mon) .. 4 (Fri)
      - month_sin, month_cos: cyclical month encoding
      - days_to_vn30_expiry: calendar days to nearest upcoming VN30F1M expiry (clipped 0..31)
      - is_near_vn30_expiry: 1 if within 2 calendar days before/on expiry, else 0
    """
    out = df.copy()
    dates = pd.to_datetime(out[date_col])

    out["day_of_week"] = dates.dt.dayofweek.astype(np.float32)
    month = dates.dt.month.astype(np.float32)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    # Precompute all 3rd Thursdays across the date span (+1 month buffer)
    min_year = int(dates.dt.year.min())
    max_year = int(dates.dt.year.max()) + 1
    expiries = np.array(
        [
            get_third_thursday(y, m).to_datetime64()
            for y in range(min_year, max_year + 1)
            for m in range(1, 13)
        ],
        dtype="datetime64[D]",
    )

    date_arr = dates.values.astype("datetime64[D]")
    idx = np.searchsorted(expiries, date_arr, side="left")
    idx = np.clip(idx, 0, len(expiries) - 1)
    nearest_expiry = expiries[idx]
    days_to_expiry = (nearest_expiry - date_arr).astype(np.int32)

    out["days_to_vn30_expiry"] = np.clip(days_to_expiry, 0, 31).astype(np.float32)
    out["is_near_vn30_expiry"] = ((days_to_expiry >= 0) & (days_to_expiry <= 2)).astype(np.float32)
    return out
