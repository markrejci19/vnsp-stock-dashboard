"""Leakage-free 5-session forward target construction for Market and Stock models."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

MARKET_REGIME_MAP: Dict[int, str] = {
    0: "Bearish",
    1: "Sideways",
    2: "Bullish",
}


def build_market_targets(
    market_df: pd.DataFrame,
    config: Dict[str, Any],
) -> pd.DataFrame:
    """Create 5-session VN-Index 3-class regime target (0=Bearish, 1=Sideways, 2=Bullish)."""
    lbl_cfg = config.get("labeling", {})
    mkt_cfg = lbl_cfg.get("market", {})
    horizon = int(lbl_cfg.get("horizon_days", 5))
    entry_mode = str(lbl_cfg.get("entry_price", "close_t"))

    mode = str(mkt_cfg.get("mode", "volatility_adjusted"))
    fixed_thr = float(mkt_cfg.get("fixed_threshold", 0.015))
    vol_k = float(mkt_cfg.get("vol_k", 0.50))
    vol_min = float(mkt_cfg.get("vol_min_threshold", 0.010))
    vol_max = float(mkt_cfg.get("vol_max_threshold", 0.030))

    df = market_df.sort_values("date").copy()
    future_close = df["close"].shift(-horizon)
    next_open = df["open"].shift(-1)

    df["fwd_ret_5d"] = future_close / df["close"] - 1.0
    df["fwd_ret_5d_open"] = future_close / next_open - 1.0

    ref_ret = df["fwd_ret_5d_open"] if entry_mode == "open_t1" else df["fwd_ret_5d"]

    if mode == "volatility_adjusted":
        # Uses ONLY trailing 20d volatility up to time t -> zero look-ahead
        daily_sigma = df["close"].pct_change().rolling(20, min_periods=12).std()
        thr = (vol_k * daily_sigma * np.sqrt(horizon)).clip(lower=vol_min, upper=vol_max)
        thr = thr.fillna(fixed_thr)
    else:
        thr = pd.Series(fixed_thr, index=df.index)

    df["regime_threshold"] = thr

    target = np.full(len(df), np.nan, dtype=float)
    valid = ref_ret.notna() & thr.notna()
    target[valid & (ref_ret < -thr)] = 0.0
    target[valid & (ref_ret >= -thr) & (ref_ret <= thr)] = 1.0
    target[valid & (ref_ret > thr)] = 2.0

    df["target_market"] = target
    df["target_market_name"] = pd.Series(target, index=df.index).map(MARKET_REGIME_MAP)
    return df


def build_stock_targets(
    stock_df: pd.DataFrame,
    indices_df: pd.DataFrame,
    config: Dict[str, Any],
) -> pd.DataFrame:
    """Create 5-session forward return and classification/ranking targets for VN100 stocks."""
    lbl_cfg = config.get("labeling", {})
    stk_cfg = lbl_cfg.get("stock", {})
    horizon = int(lbl_cfg.get("horizon_days", 5))
    entry_mode = str(lbl_cfg.get("entry_price", "close_t"))

    primary_target = str(stk_cfg.get("primary_target", "abs_up"))
    abs_thr = float(stk_cfg.get("abs_up_threshold", 0.008))
    rel_thr = float(stk_cfg.get("rel_threshold", 0.0))

    df = stock_df.sort_values(["symbol", "date"]).copy()
    grp = df.groupby("symbol", sort=False)
    future_close = grp["close"].shift(-horizon)
    next_open = grp["open"].shift(-1)

    df["fwd_ret_5d"] = future_close / df["close"] - 1.0
    df["fwd_ret_5d_open"] = future_close / next_open - 1.0

    # Clip extreme corrupt forward returns (e.g. unadjusted corporate actions)
    df.loc[df["fwd_ret_5d"].abs() > 0.60, ["fwd_ret_5d", "fwd_ret_5d_open"]] = np.nan

    # Align VN-Index 5d forward return for excess return / alpha target
    vni = indices_df[indices_df["symbol"] == "VNINDEX"].sort_values("date").copy()
    vni["vni_fwd_ret_5d"] = vni["close"].shift(-horizon) / vni["close"] - 1.0
    vni_map = pd.Series(vni["vni_fwd_ret_5d"].values, index=vni["date"].values)

    ref_ret = df["fwd_ret_5d_open"] if entry_mode == "open_t1" else df["fwd_ret_5d"]
    df["fwd_excess_ret_5d"] = ref_ret - df["date"].map(vni_map)

    # Binary target A: Absolute Up > transaction cost buffer
    df["target_abs_up"] = np.where(ref_ret.notna(), (ref_ret > abs_thr).astype(float), np.nan)

    # Binary target B: Relative Outperformance vs VN-Index
    df["target_rel_outperform"] = np.where(
        df["fwd_excess_ret_5d"].notna(),
        (df["fwd_excess_ret_5d"] > rel_thr).astype(float),
        np.nan,
    )

    # Learning-to-Rank relevance label (0..4 quintile of risk-adjusted forward return per date)
    vol_denom = df["vol_20d"].clip(lower=0.10) if "vol_20d" in df.columns else 1.0
    risk_adj_fwd = ref_ret / vol_denom
    df["_tmp_ra_fwd"] = risk_adj_fwd
    df["target_rank_grade"] = (
        df.groupby("date")["_tmp_ra_fwd"]
        .transform(
            lambda s: np.floor(s.rank(pct=True) * 4.999) if s.notna().sum() >= 5 else np.nan
        )
    )
    df = df.drop(columns=["_tmp_ra_fwd"])

    # Primary training label selected by config
    if primary_target == "rel_outperform":
        df["target_stock"] = df["target_rel_outperform"]
    else:
        df["target_stock"] = df["target_abs_up"]

    return df.sort_values(["date", "symbol"]).reset_index(drop=True)
