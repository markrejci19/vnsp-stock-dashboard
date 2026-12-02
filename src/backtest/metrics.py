"""Portfolio performance, Decile spread, and Rolling Rank IC metrics."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_portfolio_metrics(
    equity_curve: pd.DataFrame,
    risk_free_rate_annual: float = 0.04,
) -> Dict[str, float]:
    """Compute standard portfolio KPIs from a daily equity curve DataFrame."""
    df = equity_curve.sort_values("date").copy()
    if len(df) < 2:
        return {}

    nav = df["nav"].values.astype(float)
    rets = pd.Series(nav).pct_change().dropna().values
    n_days = len(rets)
    years = max(n_days / 252.0, 1e-6)

    total_ret = float(nav[-1] / nav[0] - 1.0)
    cagr = float((nav[-1] / nav[0]) ** (1.0 / years) - 1.0) if nav[-1] > 0 else -1.0
    ann_vol = float(np.std(rets, ddof=1) * np.sqrt(252.0)) if n_days > 1 else np.nan

    rf_daily = (1.0 + risk_free_rate_annual) ** (1.0 / 252.0) - 1.0
    excess = rets - rf_daily
    sharpe = (
        float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(252.0))
        if (n_days > 1 and np.std(excess, ddof=1) > 0)
        else np.nan
    )

    downside = np.minimum(excess, 0.0)
    downside_std = float(np.sqrt(np.mean(downside**2)) * np.sqrt(252.0))
    sortino = float((cagr - risk_free_rate_annual) / downside_std) if downside_std > 0 else np.nan

    running_max = np.maximum.accumulate(nav)
    drawdowns = nav / running_max - 1.0
    max_dd = float(np.min(drawdowns))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else np.nan

    # Weekly (5-session) win rate
    weekly_nav = nav[::5]
    weekly_rets = np.diff(weekly_nav) / weekly_nav[:-1] if len(weekly_nav) > 1 else np.array([])
    weekly_win_rate = float((weekly_rets > 0).mean()) if len(weekly_rets) > 0 else np.nan

    avg_exposure = float(df["exposure"].mean()) if "exposure" in df.columns else 1.0
    avg_turnover = (
        float(df.loc[df["turnover"] > 0, "turnover"].mean())
        if ("turnover" in df.columns and (df["turnover"] > 0).any())
        else 0.0
    )

    return {
        "total_return": total_ret,
        "cagr": cagr,
        "annual_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "weekly_win_rate": weekly_win_rate,
        "avg_exposure": avg_exposure,
        "avg_rebalance_turnover": avg_turnover,
    }


def compute_decile_analysis(
    ranked_df: pd.DataFrame,
    score_col: str = "composite_score",
    fwd_ret_col: str = "fwd_ret_5d",
    n_bins: int = 5,
) -> pd.DataFrame:
    """Group VN100 predictions into quantile buckets (e.g., Quintiles Q1..Q5) per date."""
    df = ranked_df.dropna(subset=[score_col, fwd_ret_col]).copy()
    if df.empty:
        return pd.DataFrame()

    def _assign_bin(s: pd.Series) -> pd.Series:
        if len(s) < n_bins:
            return pd.Series(np.nan, index=s.index)
        pct = s.rank(pct=True)
        return np.ceil(pct * n_bins).clip(1, n_bins)

    df["bucket"] = df.groupby("date", sort=False)[score_col].transform(_assign_bin)
    df = df.dropna(subset=["bucket"])
    df["bucket"] = df["bucket"].astype(int)

    summary = (
        df.groupby("bucket", as_index=False)
        .agg(
            n_obs=(fwd_ret_col, "count"),
            mean_fwd_ret_5d=(fwd_ret_col, "mean"),
            median_fwd_ret_5d=(fwd_ret_col, "median"),
            hit_rate_pos=(fwd_ret_col, lambda s: float((s > 0).mean())),
            mean_prob_up=("prob_up", "mean") if "prob_up" in df.columns else (score_col, "mean"),
            mean_risk_penalty=("risk_penalty", "mean") if "risk_penalty" in df.columns else (score_col, "mean"),
        )
        .sort_values("bucket")
        .reset_index(drop=True)
    )
    summary["label"] = [f"Q{b} ({'Bottom' if b == 1 else ('Top' if b == n_bins else 'Mid')})" for b in summary["bucket"]]
    return summary


def compute_rolling_ic(
    ranked_df: pd.DataFrame,
    score_col: str = "composite_score",
    fwd_ret_col: str = "fwd_ret_5d",
    rolling_window: int = 20,
) -> pd.DataFrame:
    """Compute daily Spearman Rank IC and trailing rolling mean IC."""
    df = ranked_df.dropna(subset=[score_col, fwd_ret_col]).copy()
    rows = []
    for dt, grp in df.groupby("date", sort=True):
        if len(grp) < 15:
            continue
        ic, _ = spearmanr(grp[score_col].values, grp[fwd_ret_col].values)
        if np.isfinite(ic):
            rows.append({"date": dt, "rank_ic": float(ic)})

    ic_df = pd.DataFrame(rows)
    if ic_df.empty:
        return pd.DataFrame(columns=["date", "rank_ic", "rolling_ic"])
    ic_df = ic_df.sort_values("date").reset_index(drop=True)
    ic_df["rolling_ic"] = ic_df["rank_ic"].rolling(rolling_window, min_periods=5).mean()
    return ic_df
