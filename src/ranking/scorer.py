"""Regime-aware composite stock ranking and portfolio weight construction (VNSP v2)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Set

import numpy as np
import pandas as pd

from src.ranking.risk_metrics import compute_cross_sectional_risk

DEFAULT_REGIME_PROFILES: Dict[str, Dict[str, Any]] = {
    "Bullish": {
        "prob_weight": 0.75,
        "risk_weight": 0.25,
        "target_exposure": 0.95,
        "min_prob_pct_rank": 0.55,
        "max_beta": None,
    },
    "Sideways": {
        "prob_weight": 0.55,
        "risk_weight": 0.45,
        "target_exposure": 0.50,
        "min_prob_pct_rank": 0.60,
        "max_beta": 1.25,
    },
    "Bearish": {
        "prob_weight": 0.30,
        "risk_weight": 0.70,
        "target_exposure": 0.15,
        "min_prob_pct_rank": 0.75,
        "max_beta": 0.95,
    },
}


def rank_stocks_panel(
    stock_preds_df: pd.DataFrame,
    market_preds_df: Optional[pd.DataFrame],
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Rank VN100 stocks per trading date with Confidence Gate, Hard Risk Filters & Causal Smoothing."""
    rk_cfg = (config or {}).get("ranking", {})
    profiles = rk_cfg.get("regime_profiles", DEFAULT_REGIME_PROFILES)
    min_conf = float(rk_cfg.get("min_regime_confidence", 0.08))
    ema_span = int(rk_cfg.get("score_ema_span", 3))
    hard_cfg = rk_cfg.get("hard_risk_filters", {})
    min_mdd_60d = float(hard_cfg.get("min_mdd_60d", -0.35))
    max_vol_20d = float(hard_cfg.get("max_vol_20d", 0.60))
    max_floor_20d = int(hard_cfg.get("max_floor_count_20d", 1))

    df = compute_cross_sectional_risk(stock_preds_df, config=config)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    # Merge Market Prediction regime & confidence onto stock panel
    if market_preds_df is not None and not market_preds_df.empty:
        mkt_cols = [
            c
            for c in [
                "date",
                "mkt_pred_regime",
                "mkt_confidence",
                "mkt_prob_bull",
                "mkt_prob_sideways",
                "mkt_prob_bear",
                "mkt_score",
            ]
            if c in market_preds_df.columns
        ]
        mkt = market_preds_df[mkt_cols].drop_duplicates("date", keep="last").copy()
        mkt["date"] = pd.to_datetime(mkt["date"]).dt.normalize()
        drop_existing = [c for c in mkt_cols if c != "date" and c in df.columns]
        df = df.drop(columns=drop_existing).merge(mkt, on="date", how="left")

    if "mkt_pred_regime" not in df.columns:
        df["mkt_pred_regime"] = "Sideways"
    df["mkt_pred_regime"] = df["mkt_pred_regime"].fillna("Sideways")

    # Confidence Gate: low-confidence Bullish/Bearish signals default to cautious Sideways
    if "mkt_confidence" in df.columns:
        low_conf_mask = df["mkt_confidence"].fillna(0.0) < min_conf
        df["effective_regime"] = np.where(low_conf_mask, "Sideways", df["mkt_pred_regime"])
    else:
        df["effective_regime"] = df["mkt_pred_regime"]

    # Sort once cleanly BEFORE computing derived Series so all Series share identical index
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Cross-sectional percentile rank of predicted Up probability
    df["prob_pct_rank"] = df.groupby("date", sort=False)["prob_up"].rank(pct=True)

    # Regime-specific prob/risk weights using effective_regime
    w_p = df["effective_regime"].map(
        lambda r: float(profiles.get(r, DEFAULT_REGIME_PROFILES["Sideways"])["prob_weight"])
    )
    w_r = df["effective_regime"].map(
        lambda r: float(profiles.get(r, DEFAULT_REGIME_PROFILES["Sideways"])["risk_weight"])
    )
    target_exp = df["effective_regime"].map(
        lambda r: float(profiles.get(r, DEFAULT_REGIME_PROFILES["Sideways"])["target_exposure"])
    )
    min_prob_rank = df["effective_regime"].map(
        lambda r: float(profiles.get(r, DEFAULT_REGIME_PROFILES["Sideways"]).get("min_prob_pct_rank", 0.55))
    )
    max_beta = df["effective_regime"].map(
        lambda r: profiles.get(r, DEFAULT_REGIME_PROFILES["Sideways"]).get("max_beta", None)
    )

    df["raw_composite_score"] = w_p * df["prob_pct_rank"] - w_r * df["risk_penalty"]

    # Causal EMA smoothing of score per stock to suppress single-day whipsaw turnover
    if ema_span > 1 and df["date"].nunique() > 1:
        df["composite_score"] = df.groupby("symbol", sort=False)["raw_composite_score"].transform(
            lambda s: s.ewm(span=ema_span, min_periods=1, adjust=False).mean()
        )
    else:
        df["composite_score"] = df["raw_composite_score"]

    df["target_market_exposure"] = target_exp

    # Hard Risk Guardrails (exclude falling-knife & extreme-speculation stocks)
    mdd_ok = df["mdd_60d"].fillna(0.0) >= min_mdd_60d if "mdd_60d" in df.columns else np.ones(len(df), dtype=bool)
    vol_ok = df["vol_20d"].fillna(0.3) <= max_vol_20d if "vol_20d" in df.columns else np.ones(len(df), dtype=bool)
    if "floor_count_20d" in df.columns:
        floor_ok = df["floor_count_20d"].fillna(0.0) <= max_floor_20d
    else:
        floor_ok = np.ones(len(df), dtype=bool)
    df["passes_hard_risk"] = (mdd_ok & vol_ok & floor_ok).astype(np.int8)

    # Beta cap & relative probability eligibility
    beta_ok = np.ones(len(df), dtype=bool)
    if "beta_60d" in df.columns:
        has_cap = max_beta.notna()
        beta_cap_vals = pd.to_numeric(max_beta, errors="coerce")
        beta_ok = (~has_cap) | (df["beta_60d"].fillna(1.0) <= beta_cap_vals)

    df["is_eligible"] = (
        (df["passes_hard_risk"] == 1)
        & (df["prob_pct_rank"] >= min_prob_rank)
        & beta_ok
    ).astype(np.int8)

    # Penalize stocks failing hard risk filters so they never appear in Top ranks
    df["_sort_score"] = np.where(df["passes_hard_risk"] == 1, df["composite_score"], df["composite_score"] - 2.0)

    df["rank"] = (
        df.groupby("date", sort=False)["_sort_score"]
        .rank(ascending=False, method="first")
        .astype(int)
    )
    df = df.drop(columns=["_sort_score"])

    n_per_day = df.groupby("date", sort=False)["symbol"].transform("count")
    conditions = [
        (df["rank"] <= 10) & (df["passes_hard_risk"] == 1),
        (df["rank"] <= 25) & (df["passes_hard_risk"] == 1),
        (df["rank"] > (n_per_day - 20)) | (df["passes_hard_risk"] == 0),
    ]
    choices = ["Tier A (Top 10)", "Tier B (Top 11-25)", "Avoid (High Risk / Bottom)"]
    df["tier"] = np.select(conditions, choices, default="Neutral")

    return df.sort_values(["date", "rank"]).reset_index(drop=True)


def select_target_weights(
    day_ranked_df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    regime_aware: bool = True,
    current_holdings: Optional[Iterable[str]] = None,
) -> Dict[str, float]:
    """Select Top-K stocks with Hysteresis Hold-Rank Buffer, sector caps & inverse-vol sizing.

    Hysteresis rule:
      - Existing holdings that still pass hard risk filters and remain within
        `rank <= hold_rank_buffer` are retained first to drastically reduce fee drag.
      - Remaining slots up to `top_k` are filled by top-ranked eligible candidates.
    """
    if day_ranked_df.empty:
        return {}

    rk_cfg = (config or {}).get("ranking", {})
    bt_cfg = (config or {}).get("backtest", {})
    top_k = int(bt_cfg.get("top_k", rk_cfg.get("top_k", 10)))
    hold_buffer = int(rk_cfg.get("hold_rank_buffer", 25))
    max_sector_weight = float(rk_cfg.get("max_sector_weight", 0.30))
    scheme = str(bt_cfg.get("weighting_scheme", "inverse_vol"))

    if regime_aware:
        target_exposure = float(day_ranked_df["target_market_exposure"].iloc[0])
    else:
        target_exposure = 1.0

    if target_exposure <= 0.0:
        return {}

    held_set: Set[str] = {str(s).upper() for s in (current_holdings or [])}
    max_per_sector = max(1, int(np.floor(max_sector_weight * top_k + 1e-9)))

    selected_rows = []
    selected_syms: Set[str] = set()
    sector_counts: Dict[str, int] = {}

    ordered = day_ranked_df.sort_values("rank")

    # Step 1: Retain existing holdings still within Hysteresis Hold-Rank Buffer & passing hard risk
    if held_set:
        keep_mask = (
            ordered["symbol"].isin(held_set)
            & (ordered["rank"] <= hold_buffer)
            & (ordered.get("passes_hard_risk", 1) == 1)
        )
        for _, row in ordered[keep_mask].iterrows():
            sec = str(row.get("sector", "Unknown"))
            if sec != "Unknown" and sector_counts.get(sec, 0) >= max_per_sector:
                continue
            selected_rows.append(row)
            selected_syms.add(str(row["symbol"]))
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
            if len(selected_rows) >= top_k:
                break

    # Step 2: Fill remaining slots from highest-ranked eligible candidates
    if len(selected_rows) < top_k:
        if regime_aware:
            candidates = ordered[ordered["is_eligible"] == 1]
        else:
            candidates = ordered[ordered.get("passes_hard_risk", 1) == 1]

        for _, row in candidates.iterrows():
            sym = str(row["symbol"])
            if sym in selected_syms:
                continue
            sec = str(row.get("sector", "Unknown"))
            if sec != "Unknown" and sector_counts.get(sec, 0) >= max_per_sector:
                continue
            selected_rows.append(row)
            selected_syms.add(sym)
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
            if len(selected_rows) >= top_k:
                break

    if not selected_rows:
        return {}

    sel_df = pd.DataFrame(selected_rows)
    if scheme == "inverse_vol" and "vol_20d" in sel_df.columns:
        inv_vol = 1.0 / sel_df["vol_20d"].clip(lower=0.10).fillna(0.30).values
        raw_w = inv_vol / inv_vol.sum()
    else:
        raw_w = np.full(len(sel_df), 1.0 / len(sel_df), dtype=float)

    raw_w = np.minimum(raw_w, 0.25 / max(target_exposure, 0.25))
    raw_w = raw_w / raw_w.sum()

    scaled_w = raw_w * target_exposure
    return dict(zip(sel_df["symbol"].astype(str).tolist(), scaled_w.astype(float).tolist()))
