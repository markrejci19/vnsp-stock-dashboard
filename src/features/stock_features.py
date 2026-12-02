"""Stock Panel feature engineering for VN100 (Technical, Risk, Relative Strength, Cross-Sectional Rank)."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from src.features.technical import (
    compute_atr_pct,
    compute_cci,
    compute_downside_vol,
    compute_macd,
    compute_mfi,
    compute_rolling_max_drawdown,
    compute_rsi,
    compute_stoch_k,
)

STOCK_META_COLS = {
    "date",
    "symbol",
    "sector",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "prev_close",
    "daily_return",
    "turnover_vnd",
    "avg_turnover_20d",
    "is_ceiling",
    "is_floor",
    "is_locked_ceiling_open",
    "is_locked_floor_day",
    "history_days",
    "is_active",
    "is_liquid",
    "fwd_ret_5d",
    "fwd_ret_5d_open",
    "fwd_excess_ret_5d",
    "target_abs_up",
    "target_rel_outperform",
    "target_rank_grade",
    "target_stock",
}


def _compute_single_stock_features(sub: pd.DataFrame, vni_ret_map: pd.Series) -> pd.DataFrame:
    """Compute point-in-time time-series features for a single stock."""
    df = sub.sort_values("date").copy()
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"].replace(0, np.nan)
    ret = df["daily_return"]

    # 1. Momentum & Trend
    for w in (1, 3, 5, 10, 20, 60):
        df[f"ret_{w}d"] = close.pct_change(w)

    ma10 = close.rolling(10, min_periods=7).mean()
    ma20 = close.rolling(20, min_periods=14).mean()
    ma50 = close.rolling(50, min_periods=35).mean()
    ma200 = close.rolling(200, min_periods=120).mean()

    df["dist_ma10"] = close / ma10 - 1.0
    df["dist_ma20"] = close / ma20 - 1.0
    df["dist_ma50"] = close / ma50 - 1.0
    df["dist_ma200"] = close / ma200 - 1.0
    df["ma10_vs_ma50"] = ma10 / ma50 - 1.0

    df["rsi_14"] = compute_rsi(close, 14)
    df["macd_norm"], df["macd_hist_norm"] = compute_macd(close)
    df["stoch_k_14"] = compute_stoch_k(high, low, close, 14)
    df["cci_20"] = compute_cci(high, low, close, 20)
    df["mfi_14"] = compute_mfi(high, low, close, df["volume"], 14)

    # Range & Candle structure
    low20 = low.rolling(20, min_periods=12).min()
    high20 = high.rolling(20, min_periods=12).max()
    low60 = low.rolling(60, min_periods=30).min()
    high60 = high.rolling(60, min_periods=30).max()
    df["pos_in_20d_range"] = (close - low20) / (high20 - low20).replace(0.0, np.nan)
    df["pos_in_60d_range"] = (close - low60) / (high60 - low60).replace(0.0, np.nan)
    df["candle_body"] = (close - open_) / open_.replace(0.0, np.nan)
    df["open_gap"] = open_ / df["prev_close"].replace(0.0, np.nan) - 1.0
    hl_range = (high - low).replace(0.0, np.nan)
    df["upper_shadow"] = (high - np.maximum(open_, close)) / hl_range
    df["lower_shadow"] = (np.minimum(open_, close) - low) / hl_range

    # 2. Volume & Liquidity
    vol_ma5 = vol.rolling(5, min_periods=3).mean()
    vol_ma20 = vol.rolling(20, min_periods=10).mean()
    vol_std20 = vol.rolling(20, min_periods=10).std()
    df["vol_ratio_5d"] = vol / vol_ma5.replace(0.0, np.nan)
    df["vol_ratio_20d"] = vol / vol_ma20.replace(0.0, np.nan)
    df["vol_zscore_20d"] = (vol - vol_ma20) / vol_std20.replace(0.0, np.nan)
    df["log_turnover_20d"] = np.log1p(df["avg_turnover_20d"].clip(lower=0.0))

    # Amihud illiquidity (scaled by 1e9 VND)
    daily_illiq = ret.abs() / (df["turnover_vnd"] / 1e9).replace(0.0, np.nan)
    df["amihud_illiq_20d"] = daily_illiq.rolling(20, min_periods=10).mean().clip(upper=10.0)
    df["pv_corr_10d"] = ret.rolling(10, min_periods=6).corr(vol.pct_change(fill_method=None))

    # 3. Volatility & Tail Risk (also reused by Ranking Engine)
    df["vol_10d"] = ret.rolling(10, min_periods=7).std() * np.sqrt(252.0)
    df["vol_20d"] = ret.rolling(20, min_periods=12).std() * np.sqrt(252.0)
    df["vol_60d"] = ret.rolling(60, min_periods=35).std() * np.sqrt(252.0)
    df["vol_ratio_10_60"] = df["vol_10d"] / df["vol_60d"].replace(0.0, np.nan)
    df["downside_vol_20d"] = compute_downside_vol(ret, window=20, annualize=True)
    df["atr_14_pct"] = compute_atr_pct(high, low, close, 14)
    df["mdd_20d"] = compute_rolling_max_drawdown(close, 20)
    df["mdd_60d"] = compute_rolling_max_drawdown(close, 60)
    df["ret_skew_20d"] = ret.rolling(20, min_periods=12).skew()
    df["floor_count_20d"] = df["is_floor"].rolling(20, min_periods=5).sum()
    df["ceiling_count_20d"] = df["is_ceiling"].rolling(20, min_periods=5).sum()
    df["floor_count_60d"] = df["is_floor"].rolling(60, min_periods=10).sum()

    # 4. Relative Strength & Beta vs VN-Index
    vni_r = df["date"].map(vni_ret_map).astype(float)
    cov60 = ret.rolling(60, min_periods=30).cov(vni_r)
    var60 = vni_r.rolling(60, min_periods=30).var().replace(0.0, np.nan)
    df["beta_60d"] = (cov60 / var60).clip(-1.0, 3.5)

    vni_5d = (1.0 + vni_r).rolling(5, min_periods=3).apply(np.prod, raw=True) - 1.0
    vni_20d = (1.0 + vni_r).rolling(20, min_periods=10).apply(np.prod, raw=True) - 1.0
    df["rs_vni_5d"] = df["ret_5d"] - vni_5d
    df["rs_vni_20d"] = df["ret_20d"] - vni_20d
    df["alpha_20d"] = df["ret_20d"] - df["beta_60d"] * vni_20d

    return df


def build_stock_features(
    stocks_df: pd.DataFrame,
    indices_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build complete point-in-time panel features + cross-sectional ranks for VN100."""
    vni = indices_df[indices_df["symbol"] == "VNINDEX"].sort_values("date")
    if vni.empty:
        raise ValueError("VNINDEX not found in indices_df.")
    vni_ret_map = pd.Series(vni["daily_return"].values, index=vni["date"].values)

    frames = [
        _compute_single_stock_features(sub, vni_ret_map)
        for _, sub in stocks_df.groupby("symbol", sort=False)
    ]
    panel = pd.concat(frames, ignore_index=True)

    # Sector relative strength (computed strictly within each date & sector)
    sec_ret_5d = panel.groupby(["date", "sector"])["ret_5d"].transform("mean")
    sec_ret_20d = panel.groupby(["date", "sector"])["ret_20d"].transform("mean")
    panel["rs_sector_5d"] = panel["ret_5d"] - sec_ret_5d
    panel["rs_sector_20d"] = panel["ret_20d"] - sec_ret_20d

    # Cross-sectional percentile ranks within VN100 at each trading date t
    cs_cols = [
        "ret_5d",
        "ret_20d",
        "rsi_14",
        "vol_20d",
        "downside_vol_20d",
        "vol_ratio_20d",
        "log_turnover_20d",
        "rs_vni_20d",
        "alpha_20d",
    ]
    date_grp = panel.groupby("date", sort=False)
    for col in cs_cols:
        panel[f"cs_rank_{col}"] = date_grp[col].rank(pct=True)

    panel = panel.replace([np.inf, -np.inf], np.nan)
    return panel.sort_values(["date", "symbol"]).reset_index(drop=True)


def attach_market_regime_features(
    stock_df: pd.DataFrame,
    market_oof_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach strictly Out-of-Fold Market Model probabilities onto Stock Panel."""
    cols = ["date", "mkt_prob_bear", "mkt_prob_sideways", "mkt_prob_bull", "mkt_score"]
    available = [c for c in cols if c in market_oof_df.columns]
    if len(available) <= 1:
        return stock_df.copy()

    # Drop existing copies before merging to stay idempotent
    drop_cols = [c for c in available if c != "date" and c in stock_df.columns]
    base = stock_df.drop(columns=drop_cols)
    mkt_sub = market_oof_df[available].drop_duplicates("date", keep="last").copy()
    mkt_sub["date"] = pd.to_datetime(mkt_sub["date"]).dt.normalize()
    return base.merge(mkt_sub, on="date", how="left")


def get_stock_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return ordered list of numeric model feature columns for Stock Prediction."""
    return [
        c
        for c in df.columns
        if c not in STOCK_META_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
