"""Automated daily VNSP inference & web dashboard updater (Cloud / Local).

Runs the full Vietnam Stock Prediction (VNSP) daily pipeline:
1. Incrementally fetches latest VN100 OHLCV, VN-Index/VN30/VN100, and global macro data.
2. Cleans data & computes point-in-time market and stock technical/risk features.
3. Runs Market Ensemble (5-day regime) and Stock Ensemble (VN100 risk-adjusted ranking).
4. Exports `data/latest.json` and atomically injects fresh data into `index.html`.

Usage:
    python scripts/update_daily_web.py                    # Live incremental update
    python scripts/update_daily_web.py --lookback-days 420 # Fast cold-start for CI
    python scripts/update_daily_web.py --no-live          # Rebuild from cached parquets
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import DataPipelineLoader, clean_indices_data, clean_stock_panel
from src.features import (
    attach_market_regime_features,
    build_market_features,
    build_stock_features,
)
from src.models import MarketEnsembleModel, StockEnsembleModel
from src.ranking import rank_stocks_panel, select_target_weights
from src.reporting import export_daily_report
from src.utils.io import get_storage_paths, load_config, load_parquet, save_parquet

ICT_TZ = timezone(timedelta(hours=7))
EMBED_PATTERN = re.compile(
    r'(<script\s+id="vnsp-embedded-data"\s+type="application/json">)(.*?)(</script>)',
    re.DOTALL,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("vnsp.daily_web")


def _rnum(v: Any, nd: int = 4) -> Optional[float]:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(fv) or math.isinf(fv):
        return None
    return round(fv, nd)


def _resolve_model_path(primary: Path, fallback: Path) -> Path:
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Model not found at {primary} or {fallback}")


def build_web_payload(
    as_of_date: pd.Timestamp,
    mkt_sig: Dict[str, Any],
    ranked_today: pd.DataFrame,
    rec_weights: Dict[str, float],
    stock_features_df: pd.DataFrame,
    indices_clean: pd.DataFrame,
    stock_hist_bars: int = 60,
    vni_hist_bars: int = 90,
) -> Dict[str, Any]:
    """Assemble compact JSON payload consumed by `index.html`."""
    sf = stock_features_df.copy()
    sf["date"] = pd.to_datetime(sf["date"]).dt.normalize()
    as_of_norm = pd.to_datetime(as_of_date).normalize()

    sf_latest = sf[sf["date"] == as_of_norm].copy()
    ranked = ranked_today.sort_values("rank").copy()
    ranked["suggested_weight_pct"] = ranked["symbol"].map(
        lambda s: round(rec_weights.get(s, 0.0) * 100.0, 2)
    )

    merged = ranked.merge(sf_latest, on="symbol", how="left", suffixes=("", "_sf"))

    # Build 60-session OHLCV histories for ranked symbols
    symbols = list(ranked["symbol"].unique())
    sf_sub = sf[sf["symbol"].isin(symbols)].sort_values(["symbol", "date"])
    hist_map: Dict[str, Dict[str, List[Any]]] = {}
    for sym, grp in sf_sub.groupby("symbol", sort=False):
        tail = grp.tail(stock_hist_bars)
        hist_map[str(sym)] = {
            "d": [d.strftime("%y-%m-%d") for d in tail["date"]],
            "o": [round(float(x), 0) for x in tail["open"]],
            "h": [round(float(x), 0) for x in tail["high"]],
            "l": [round(float(x), 0) for x in tail["low"]],
            "c": [round(float(x), 0) for x in tail["close"]],
            "v": [int(round(float(x))) if pd.notna(x) else 0 for x in tail["volume"]],
        }

    stocks: List[Dict[str, Any]] = []
    for _, row in merged.iterrows():
        sym = str(row["symbol"])
        stocks.append(
            {
                "rank": int(row["rank"]),
                "symbol": sym,
                "sector": str(row["sector"]),
                "close": _rnum(row["close"], 0),
                "prob_up": _rnum(row["prob_up"], 4),
                "composite_score": _rnum(row["composite_score"], 4),
                "tier": str(row["tier"]),
                "risk_tier": str(row["risk_tier"]),
                "risk_penalty": _rnum(row["risk_penalty"], 4),
                "suggested_weight_pct": _rnum(row["suggested_weight_pct"], 2),
                "turnover_20d_bn": _rnum(row["turnover_20d_bn"], 2),
                "vol_20d": _rnum(row["vol_20d"], 4),
                "vol_60d": _rnum(row.get("vol_60d"), 4),
                "downside_vol_20d": _rnum(row["downside_vol_20d"], 4),
                "mdd_20d": _rnum(row.get("mdd_20d"), 4),
                "mdd_60d": _rnum(row["mdd_60d"], 4),
                "beta_60d": _rnum(row["beta_60d"], 3),
                "ret_1d": _rnum(row.get("ret_1d"), 4),
                "ret_5d": _rnum(row.get("ret_5d"), 4),
                "ret_20d": _rnum(row.get("ret_20d"), 4),
                "ret_60d": _rnum(row.get("ret_60d"), 4),
                "dist_ma10": _rnum(row.get("dist_ma10"), 4),
                "dist_ma20": _rnum(row.get("dist_ma20"), 4),
                "dist_ma50": _rnum(row.get("dist_ma50"), 4),
                "dist_ma200": _rnum(row.get("dist_ma200"), 4),
                "rsi_14": _rnum(row.get("rsi_14"), 2),
                "macd_norm": _rnum(row.get("macd_norm"), 5),
                "macd_hist_norm": _rnum(row.get("macd_hist_norm"), 5),
                "stoch_k_14": _rnum(row.get("stoch_k_14"), 2),
                "cci_20": _rnum(row.get("cci_20"), 2),
                "mfi_14": _rnum(row.get("mfi_14"), 2),
                "atr_14_pct": _rnum(row.get("atr_14_pct"), 4),
                "pos_in_20d_range": _rnum(row.get("pos_in_20d_range"), 3),
                "pos_in_60d_range": _rnum(row.get("pos_in_60d_range"), 3),
                "vol_ratio_5d": _rnum(row.get("vol_ratio_5d"), 2),
                "vol_ratio_20d": _rnum(row.get("vol_ratio_20d"), 2),
                "vol_zscore_20d": _rnum(row.get("vol_zscore_20d"), 2),
                "amihud_illiq_20d": _rnum(row.get("amihud_illiq_20d"), 4),
                "pv_corr_10d": _rnum(row.get("pv_corr_10d"), 3),
                "rs_vni_5d": _rnum(row.get("rs_vni_5d"), 4),
                "rs_vni_20d": _rnum(row.get("rs_vni_20d"), 4),
                "alpha_20d": _rnum(row.get("alpha_20d"), 4),
                "rs_sector_20d": _rnum(row.get("rs_sector_20d"), 4),
                "ret_skew_20d": _rnum(row.get("ret_skew_20d"), 3),
                "floor_count_20d": int(row["floor_count_20d"]) if pd.notna(row.get("floor_count_20d")) else 0,
                "ceiling_count_20d": int(row["ceiling_count_20d"]) if pd.notna(row.get("ceiling_count_20d")) else 0,
                "history": hist_map.get(sym, {"d": [], "o": [], "h": [], "l": [], "c": [], "v": []}),
            }
        )

    idx = indices_clean.copy()
    idx["date"] = pd.to_datetime(idx["date"]).dt.normalize()
    vni = idx[idx["symbol"] == "VNINDEX"].sort_values("date").tail(vni_hist_bars)
    vni_data = {
        "d": [d.strftime("%y-%m-%d") for d in vni["date"]],
        "o": [round(float(x), 2) for x in vni["open"]],
        "h": [round(float(x), 2) for x in vni["high"]],
        "l": [round(float(x), 2) for x in vni["low"]],
        "c": [round(float(x), 2) for x in vni["close"]],
        "v": [int(round(float(x))) if pd.notna(x) else 0 for x in vni["volume"]],
        "ret_1d": _rnum(vni["close"].pct_change(1).iloc[-1], 4) if len(vni) > 1 else 0.0,
        "ret_5d": _rnum(vni["close"].pct_change(5).iloc[-1], 4) if len(vni) > 5 else 0.0,
        "ret_20d": _rnum(vni["close"].pct_change(20).iloc[-1], 4) if len(vni) > 20 else 0.0,
    }

    applied_regime = (
        str(ranked["effective_regime"].iloc[0])
        if "effective_regime" in ranked.columns and not ranked.empty
        else str(mkt_sig.get("mkt_pred_regime", "Sideways"))
    )
    suggested_eq = round(sum(rec_weights.values()) * 100.0, 1)
    suggested_cash = round(max(0.0, 100.0 - suggested_eq), 1)
    now_ict = datetime.now(ICT_TZ).strftime("%Y-%m-%d %H:%M ICT")

    return {
        "as_of": as_of_norm.strftime("%Y-%m-%d"),
        "updated_at_ict": now_ict,
        "market": {
            "raw_regime": str(mkt_sig.get("mkt_pred_regime", "Sideways")),
            "applied_regime": applied_regime,
            "p_bullish": _rnum(mkt_sig.get("mkt_prob_bull", 0.333), 4),
            "p_sideways": _rnum(mkt_sig.get("mkt_prob_sideways", 0.333), 4),
            "p_bearish": _rnum(mkt_sig.get("mkt_prob_bear", 0.333), 4),
            "confidence": _rnum(mkt_sig.get("mkt_confidence", 0.0), 4),
            "suggested_equity_pct": suggested_eq,
            "suggested_cash_pct": suggested_cash,
            "vni": vni_data,
        },
        "stocks": stocks,
    }


def inject_payload_into_html(html_path: Path, payload: Dict[str, Any]) -> None:
    """Replace embedded JSON inside `index.html` while preserving all UI code."""
    if not html_path.exists():
        raise FileNotFoundError(f"HTML template not found: {html_path}")
    html_text = html_path.read_text(encoding="utf-8")
    if not EMBED_PATTERN.search(html_text):
        raise ValueError(f"Embedded data script tag not found in {html_path}")

    compact_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    updated_html = EMBED_PATTERN.sub(lambda m: f"{m.group(1)}{compact_json}{m.group(3)}", html_text, count=1)
    html_path.write_text(updated_html, encoding="utf-8")


def run_daily_update(
    config_path: Path,
    live: bool = True,
    lookback_days: Optional[int] = None,
    output_html: Path = PROJECT_ROOT / "index.html",
    output_json: Path = PROJECT_ROOT / "data" / "latest.json",
) -> Dict[str, Any]:
    config = load_config(config_path)

    if lookback_days and lookback_days > 0:
        start_override = (date.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        config.setdefault("data", {})["start_date"] = start_override
        logger.info("Using lookback window start_date=%s (%d days)", start_override, lookback_days)

    paths = get_storage_paths(config, auto_mount=False)
    loader = DataPipelineLoader(config=config, paths=paths)

    if live:
        logger.info("Fetching live incremental market & VN100 data...")
        indices_raw = loader.update_indices(incremental=True)
        try:
            macro_raw = loader.update_macro(incremental=True)
        except Exception as exc:
            logger.warning("Macro update failed (%s); falling back to cached macro.", exc)
            macro_raw = load_parquet(paths.macro_path) if paths.macro_path.exists() else None
        loader.update_stocks(incremental=True, show_progress=False)
    else:
        logger.info("Running in --no-live mode using cached Parquet datasets.")
        indices_raw = load_parquet(paths.indices_path)
        macro_raw = load_parquet(paths.macro_path) if paths.macro_path.exists() else None

    indices_clean = clean_indices_data(indices_raw)
    vni_clean = indices_clean[indices_clean["symbol"] == "VNINDEX"]
    stocks_clean = clean_stock_panel(loader.load_all_raw_stocks(), vnindex_df=vni_clean, config=config)

    save_parquet(indices_clean, paths.clean_indices_path)
    save_parquet(stocks_clean, paths.clean_stocks_path)

    logger.info("Computing market & stock features...")
    market_df = build_market_features(indices_clean, stocks_clean, macro_df=macro_raw)
    stock_df = build_stock_features(stocks_clean, indices_clean)

    mkt_model_path = _resolve_model_path(
        paths.models_market / "market_ensemble.joblib",
        PROJECT_ROOT / "models" / "market_ensemble.joblib",
    )
    stk_model_path = _resolve_model_path(
        paths.models_stock / "stock_ensemble.joblib",
        PROJECT_ROOT / "models" / "stock_ensemble.joblib",
    )
    market_model = MarketEnsembleModel.load(mkt_model_path)
    stock_model = StockEnsembleModel.load(stk_model_path)

    as_of_date = pd.to_datetime(market_df["date"].max())
    latest_market_row = market_df[market_df["date"] == as_of_date].copy()
    market_pred_today = market_model.predict_frame(latest_market_row)
    mkt_sig = market_pred_today.iloc[0].to_dict()

    today_stocks = stock_df[(stock_df["date"] == as_of_date) & (stock_df["is_liquid"] == 1)].copy()
    if today_stocks.empty:
        # Fallback to latest available stock date if index updated ahead of stocks
        as_of_date = pd.to_datetime(stock_df["date"].max())
        latest_market_row = market_df[market_df["date"] == as_of_date].copy()
        if not latest_market_row.empty:
            market_pred_today = market_model.predict_frame(latest_market_row)
            mkt_sig = market_pred_today.iloc[0].to_dict()
        today_stocks = stock_df[(stock_df["date"] == as_of_date) & (stock_df["is_liquid"] == 1)].copy()

    today_stocks = attach_market_regime_features(today_stocks, market_pred_today)
    today_stocks["prob_up"] = stock_model.predict_proba(today_stocks)

    ranked_today = rank_stocks_panel(today_stocks, market_pred_today, config=config)
    rec_weights = select_target_weights(ranked_today, config=config, regime_aware=True)

    # Also export standard daily CSV + summary HTML report
    export_daily_report(
        as_of_date=as_of_date,
        market_signal=mkt_sig,
        ranked_today_df=ranked_today,
        recommended_weights=rec_weights,
        output_dir=paths.reports_daily,
    )

    payload = build_web_payload(
        as_of_date=as_of_date,
        mkt_sig=mkt_sig,
        ranked_today=ranked_today,
        rec_weights=rec_weights,
        stock_features_df=stock_df,
        indices_clean=indices_clean,
    )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    inject_payload_into_html(output_html, payload)

    logger.info(
        "Updated web dashboard! as_of=%s | stocks=%d | regime=%s | JSON=%s (%d bytes) | HTML=%s (%d bytes)",
        payload["as_of"],
        len(payload["stocks"]),
        payload["market"]["applied_regime"],
        output_json,
        output_json.stat().st_size,
        output_html,
        output_html.stat().st_size,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VNSP daily inference and update web dashboard.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "config.yaml")
    parser.add_argument("--no-live", action="store_true", help="Skip network downloads and use cached Parquet files.")
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="Override start_date to today - N days (recommended ~420 for fast GitHub Actions cold starts).",
    )
    parser.add_argument("--output-html", type=Path, default=PROJECT_ROOT / "index.html")
    parser.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "data" / "latest.json")
    args = parser.parse_args()

    run_daily_update(
        config_path=args.config,
        live=not args.no_live,
        lookback_days=args.lookback_days,
        output_html=args.output_html,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
