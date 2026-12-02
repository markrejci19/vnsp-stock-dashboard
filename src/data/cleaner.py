"""Data cleaning, HOSE ceiling/floor flags, and liquidity filtering for VN100."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def clean_indices_data(indices_df: pd.DataFrame) -> pd.DataFrame:
    """Clean VNINDEX / VN30 / VN100 OHLCV DataFrame."""
    df = indices_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str).str.upper()

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove clearly corrupt rows
    valid_mask = (
        df["close"].notna()
        & (df["close"] > 0)
        & (df["open"] > 0)
        & (df["high"] >= df["low"])
        & (df["volume"].fillna(0) >= 0)
    )
    df = df.loc[valid_mask].drop_duplicates(subset=["symbol", "date"], keep="last")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    df["prev_close"] = df.groupby("symbol")["close"].shift(1)
    df["daily_return"] = df["close"] / df["prev_close"] - 1.0
    return df


def clean_stock_panel(
    stocks_df: pd.DataFrame,
    vnindex_df: Optional[pd.DataFrame] = None,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Clean VN100 stock panel and add HOSE trading constraints & liquidity flags.

    Added columns:
      - prev_close, daily_return, turnover_vnd, avg_turnover_20d
      - is_ceiling, is_floor (HOSE ±7% limit hits)
      - is_locked_ceiling_open (cannot buy at open if locked ceiling)
      - is_locked_floor_day (cannot sell if locked floor all day)
      - history_days, is_liquid
    """
    data_cfg = (config or {}).get("data", {})
    limit_thresh = float(data_cfg.get("limit_detect_threshold", 0.067))
    min_history = int(data_cfg.get("min_history_days", 60))
    min_turnover = float(data_cfg.get("min_avg_turnover_vnd", 10_000_000_000))

    df = stocks_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str).str.upper()
    if "sector" not in df.columns:
        df["sector"] = "Unknown"

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Align to official VNINDEX trading dates when provided
    if vnindex_df is not None and not vnindex_df.empty:
        vni_dates = pd.to_datetime(vnindex_df["date"]).dt.normalize().unique()
        df = df[df["date"].isin(vni_dates)]

    # Remove corrupt OHLCV records
    valid_mask = (
        df["close"].notna()
        & (df["close"] > 0)
        & (df["open"] > 0)
        & (df["high"] >= df["low"])
        & (df["volume"].fillna(0) >= 0)
    )
    dropped = int((~valid_mask).sum())
    if dropped > 0:
        logger.info("Dropped %d invalid OHLCV rows from VN100 panel.", dropped)

    df = df.loc[valid_mask].drop_duplicates(subset=["symbol", "date"], keep="last")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    grp = df.groupby("symbol", sort=False)
    df["prev_close"] = grp["close"].shift(1)
    df["daily_return"] = (df["close"] / df["prev_close"] - 1.0).replace([np.inf, -np.inf], np.nan)

    # Guard against extreme unadjusted split artifacts (> ±35% in a single HOSE session)
    df.loc[df["daily_return"].abs() > 0.35, "daily_return"] = np.nan

    # Turnover in VND
    df["turnover_vnd"] = df["close"] * df["volume"]
    df["avg_turnover_20d"] = grp["turnover_vnd"].transform(lambda s: s.rolling(20, min_periods=5).mean())

    # HOSE ±7% ceiling / floor indicators
    df["is_ceiling"] = (
        (df["daily_return"] >= limit_thresh) & (df["close"] >= df["high"] * 0.999)
    ).astype(np.int8)
    df["is_floor"] = (
        (df["daily_return"] <= -limit_thresh) & (df["close"] <= df["low"] * 1.001)
    ).astype(np.int8)

    # Execution realism flags for backtesting:
    # Cannot buy at Open if stock opens & stays locked at ceiling (low >= prev_close * (1 + limit_thresh))
    open_ret = df["open"] / df["prev_close"] - 1.0
    high_ret = df["high"] / df["prev_close"] - 1.0
    low_ret = df["low"] / df["prev_close"] - 1.0
    df["is_locked_ceiling_open"] = ((open_ret >= limit_thresh) & (low_ret >= limit_thresh)).astype(np.int8)
    df["is_locked_floor_day"] = (high_ret <= -limit_thresh).astype(np.int8)

    # History count & liquidity filter
    df["history_days"] = grp.cumcount() + 1
    df["is_active"] = (df["volume"] > 0).astype(np.int8)
    df["is_liquid"] = (
        (df["history_days"] >= min_history)
        & (df["avg_turnover_20d"] >= min_turnover)
        & (df["volume"] > 0)
    ).astype(np.int8)

    return df.reset_index(drop=True)
