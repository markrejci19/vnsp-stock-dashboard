"""Cross-sectional risk metrics and composite Risk Penalty for VN100 stocks."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def compute_cross_sectional_risk(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Compute per-date percentile risk penalty (0 = lowest risk, 1 = highest risk).

    Uses strictly point-in-time trailing indicators:
      - vol_20d
      - downside_vol_20d
      - abs(mdd_60d)
      - floor_count_60d (HOSE limit-down risk)
    """
    rk_cfg = (config or {}).get("ranking", {})
    w_cfg = rk_cfg.get(
        "risk_weights",
        {
            "vol_20d": 0.35,
            "downside_vol_20d": 0.35,
            "mdd_60d": 0.20,
            "limit_down_risk": 0.10,
        },
    )

    out = df.copy()
    if "mdd_60d" in out.columns:
        out["abs_mdd_60d"] = out["mdd_60d"].abs()
    else:
        out["abs_mdd_60d"] = 0.0

    if "floor_count_60d" not in out.columns:
        out["floor_count_60d"] = 0.0

    if "avg_turnover_20d" in out.columns:
        out["turnover_20d_bn"] = out["avg_turnover_20d"] / 1e9
    else:
        out["turnover_20d_bn"] = np.nan

    grp = out.groupby("date", sort=False)

    r_vol = grp["vol_20d"].rank(pct=True).fillna(0.5) if "vol_20d" in out.columns else 0.5
    r_dvol = (
        grp["downside_vol_20d"].rank(pct=True).fillna(0.5)
        if "downside_vol_20d" in out.columns
        else 0.5
    )
    r_mdd = grp["abs_mdd_60d"].rank(pct=True).fillna(0.5)
    r_floor = grp["floor_count_60d"].rank(pct=True).fillna(0.0)

    w_vol = float(w_cfg.get("vol_20d", 0.35))
    w_dvol = float(w_cfg.get("downside_vol_20d", 0.35))
    w_mdd = float(w_cfg.get("mdd_60d", 0.20))
    w_fl = float(w_cfg.get("limit_down_risk", 0.10))
    w_sum = max(w_vol + w_dvol + w_mdd + w_fl, 1e-9)

    out["risk_penalty"] = (
        w_vol * r_vol + w_dvol * r_dvol + w_mdd * r_mdd + w_fl * r_floor
    ) / w_sum

    out["risk_tier"] = pd.cut(
        out["risk_penalty"],
        bins=[-0.01, 0.33, 0.67, 1.01],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    return out
