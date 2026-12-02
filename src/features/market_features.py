"""Market Prediction feature engineering (VN-Index + VN100 Breadth + Global Macro)."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from src.features.technical import (
    compute_adx,
    compute_atr_pct,
    compute_bollinger,
    compute_downside_vol,
    compute_macd,
    compute_rolling_max_drawdown,
    compute_rsi,
)
from src.utils.calendar_vn import add_vn_calendar_features

MARKET_META_COLS = {
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "prev_close",
    "daily_return",
    "fwd_ret_5d",
    "fwd_ret_5d_open",
    "regime_threshold",
    "target_market",
    "target_market_name",
}


def compute_vn100_breadth(stocks_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily Market Breadth indicators strictly from VN100 stocks at date t."""
    df = stocks_df[["date", "symbol", "close", "daily_return", "is_ceiling", "is_floor"]].copy()
    df = df.sort_values(["symbol", "date"])

    grp = df.groupby("symbol", sort=False)
    df["ma20"] = grp["close"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    df["ma50"] = grp["close"].transform(lambda s: s.rolling(50, min_periods=35).mean())
    df["ma200"] = grp["close"].transform(lambda s: s.rolling(200, min_periods=120).mean())
    df["high20"] = grp["close"].transform(lambda s: s.rolling(20, min_periods=15).max())
    df["low20"] = grp["close"].transform(lambda s: s.rolling(20, min_periods=15).min())

    df["above_ma20"] = (df["close"] > df["ma20"]).astype(float)
    df["above_ma50"] = (df["close"] > df["ma50"]).astype(float)
    df["above_ma200"] = (df["close"] > df["ma200"]).astype(float)
    df["is_adv"] = (df["daily_return"] > 0).astype(float)
    df["is_dec"] = (df["daily_return"] < 0).astype(float)
    df["is_new_high_20"] = (df["close"] >= df["high20"] * 0.999).astype(float)
    df["is_new_low_20"] = (df["close"] <= df["low20"] * 1.001).astype(float)

    agg = (
        df.groupby("date", as_index=False)
        .agg(
            breadth_pct_above_ma20=("above_ma20", "mean"),
            breadth_pct_above_ma50=("above_ma50", "mean"),
            breadth_pct_above_ma200=("above_ma200", "mean"),
            breadth_adv_count=("is_adv", "sum"),
            breadth_dec_count=("is_dec", "sum"),
            breadth_pct_new_high_20=("is_new_high_20", "mean"),
            breadth_pct_new_low_20=("is_new_low_20", "mean"),
            breadth_ceil_count=("is_ceiling", "sum"),
            breadth_floor_count=("is_floor", "sum"),
            breadth_return_dispersion=("daily_return", "std"),
            breadth_mean_ret=("daily_return", "mean"),
            breadth_n_stocks=("symbol", "count"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    total = agg["breadth_n_stocks"].replace(0, np.nan)
    agg["breadth_adv_dec_ratio"] = (agg["breadth_adv_count"] - agg["breadth_dec_count"]) / total
    agg["breadth_adv_dec_ma5"] = agg["breadth_adv_dec_ratio"].rolling(5, min_periods=1).mean()
    agg["breadth_net_new_high_20d"] = agg["breadth_pct_new_high_20"] - agg["breadth_pct_new_low_20"]
    agg["breadth_ceil_minus_floor"] = (agg["breadth_ceil_count"] - agg["breadth_floor_count"]) / total
    agg["breadth_pct_above_ma20_chg5"] = agg["breadth_pct_above_ma20"].diff(5)

    keep_cols = [
        "date",
        "breadth_pct_above_ma20",
        "breadth_pct_above_ma50",
        "breadth_pct_above_ma200",
        "breadth_pct_above_ma20_chg5",
        "breadth_adv_dec_ratio",
        "breadth_adv_dec_ma5",
        "breadth_net_new_high_20d",
        "breadth_ceil_minus_floor",
        "breadth_return_dispersion",
    ]
    return agg[keep_cols]


def _build_macro_features(macro_df: pd.DataFrame, vni_dates: pd.Series) -> pd.DataFrame:
    """Build strictly lagged (t-1 US close -> t VN session) macro features."""
    if macro_df is None or macro_df.empty or len(macro_df.columns) <= 1:
        return pd.DataFrame({"date": pd.to_datetime(vni_dates).dt.normalize()})

    m = macro_df.copy()
    m["date"] = pd.to_datetime(m["date"]).dt.normalize()
    m = m.sort_values("date").drop_duplicates("date", keep="last").set_index("date")

    # Compute returns/changes on native global calendar FIRST, then lag by 1 day
    # to guarantee US market close of day t never leaks into Vietnam close of day t.
    feat = pd.DataFrame(index=m.index)
    if "macro_sp500" in m.columns:
        s = m["macro_sp500"].ffill()
        feat["macro_sp500_ret_1d"] = s.pct_change(1, fill_method=None).shift(1)
        feat["macro_sp500_ret_5d"] = s.pct_change(5, fill_method=None).shift(1)
    if "macro_dxy" in m.columns:
        feat["macro_dxy_ret_5d"] = m["macro_dxy"].ffill().pct_change(5, fill_method=None).shift(1)
    if "macro_usdvnd" in m.columns:
        feat["macro_usdvnd_ret_5d"] = m["macro_usdvnd"].ffill().pct_change(5, fill_method=None).shift(1)
    if "macro_us10y" in m.columns:
        feat["macro_us10y_diff_5d"] = m["macro_us10y"].ffill().diff(5).shift(1)
    if "macro_wti" in m.columns:
        feat["macro_wti_ret_5d"] = m["macro_wti"].ffill().pct_change(5, fill_method=None).shift(1)

    # Align onto VN trading dates using forward-fill ONLY (strictly past values)
    target_idx = pd.DatetimeIndex(pd.to_datetime(vni_dates).dt.normalize().sort_values().unique())
    aligned = feat.reindex(feat.index.union(target_idx)).ffill().reindex(target_idx)
    aligned = aligned.reset_index().rename(columns={"index": "date"})
    return aligned


def build_market_features(
    indices_df: pd.DataFrame,
    stocks_df: pd.DataFrame,
    macro_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build complete point-in-time feature table for VN-Index Market Prediction."""
    vni = indices_df[indices_df["symbol"] == "VNINDEX"].copy()
    if vni.empty:
        raise ValueError("VNINDEX not found in indices_df.")

    vni = vni.sort_values("date").reset_index(drop=True)
    close = vni["close"]
    high = vni["high"]
    low = vni["low"]
    vol = vni["volume"].replace(0, np.nan)
    ret = close.pct_change()

    # 1. Momentum & Trend
    for w in (1, 3, 5, 10, 20, 60):
        vni[f"vni_ret_{w}d"] = close.pct_change(w)

    ema10 = close.ewm(span=10, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ma50 = close.rolling(50, min_periods=35).mean()
    ma200 = close.rolling(200, min_periods=120).mean()

    vni["vni_dist_ema10"] = close / ema10 - 1.0
    vni["vni_dist_ema20"] = close / ema20 - 1.0
    vni["vni_dist_ma50"] = close / ma50 - 1.0
    vni["vni_dist_ma200"] = close / ma200 - 1.0
    vni["vni_ema10_vs_ma50"] = ema10 / ma50 - 1.0

    vni["vni_rsi_14"] = compute_rsi(close, 14)
    vni["vni_macd_norm"], vni["vni_macd_hist_norm"] = compute_macd(close)
    vni["vni_adx_14"] = compute_adx(high, low, close, 14)
    vni["vni_dd_20d"] = compute_rolling_max_drawdown(close, 20)
    vni["vni_dd_60d"] = compute_rolling_max_drawdown(close, 60)

    # 2. Volatility & Volume
    vni["vni_vol_10d"] = ret.rolling(10, min_periods=7).std() * np.sqrt(252.0)
    vni["vni_vol_20d"] = ret.rolling(20, min_periods=12).std() * np.sqrt(252.0)
    vni["vni_vol_60d"] = ret.rolling(60, min_periods=35).std() * np.sqrt(252.0)
    vni["vni_vol_ratio_10_60"] = vni["vni_vol_10d"] / vni["vni_vol_60d"].replace(0.0, np.nan)
    vni["vni_downside_vol_20d"] = compute_downside_vol(ret, window=20, annualize=True)
    vni["vni_atr_14_pct"] = compute_atr_pct(high, low, close, 14)
    vni["vni_bb_width_20d"], vni["vni_bb_pctb_20d"] = compute_bollinger(close, 20)

    vol_ma20 = vol.rolling(20, min_periods=10).mean()
    vni["vni_vol_ratio_20d"] = vol / vol_ma20.replace(0.0, np.nan)
    obv = (np.sign(ret.fillna(0.0)) * vol.fillna(0.0)).cumsum()
    vni["vni_obv_slope_10d"] = (obv - obv.shift(10)) / (vol_ma20 * 10.0).replace(0.0, np.nan)

    # 3. Relative strength VN30 vs VN100 (Large-cap leadership vs Midcap)
    vn30 = indices_df[indices_df["symbol"] == "VN30"][["date", "close"]].rename(columns={"close": "vn30_close"})
    vn100 = indices_df[indices_df["symbol"] == "VN100"][["date", "close"]].rename(columns={"close": "vn100_close"})
    if not vn30.empty and not vn100.empty:
        rel = vn30.merge(vn100, on="date", how="inner").sort_values("date")
        rel["vni_vn30_vs_vn100_5d"] = rel["vn30_close"].pct_change(5) - rel["vn100_close"].pct_change(5)
        rel["vni_vn30_vs_vn100_20d"] = rel["vn30_close"].pct_change(20) - rel["vn100_close"].pct_change(20)
        vni = vni.merge(rel[["date", "vni_vn30_vs_vn100_5d", "vni_vn30_vs_vn100_20d"]], on="date", how="left")

    # 4. Market Breadth from VN100 stocks
    breadth = compute_vn100_breadth(stocks_df)
    vni = vni.merge(breadth, on="date", how="left")

    # 5. Global Macro (strictly lagged)
    if macro_df is not None and not macro_df.empty:
        macro_feats = _build_macro_features(macro_df, vni["date"])
        vni = vni.merge(macro_feats, on="date", how="left")

    # 6. VN Calendar & VN30F1M expiry
    vni = add_vn_calendar_features(vni, date_col="date")

    return vni.sort_values("date").reset_index(drop=True)


def get_market_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return ordered list of numeric model feature columns for Market Prediction."""
    return [
        c
        for c in df.columns
        if c not in MARKET_META_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
