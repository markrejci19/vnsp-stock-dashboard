"""Vietnam-realistic Walk-Forward Backtest Engine (T+2.5, Open[t+1], HOSE ±7%, VN Fees & Tax)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.backtest.metrics import compute_portfolio_metrics
from src.ranking.scorer import select_target_weights


@dataclass
class BacktestResult:
    """Structured backtest output for one strategy."""

    name: str
    equity_curve: pd.DataFrame
    trade_log: pd.DataFrame
    metrics: Dict[str, float]


def run_vn_backtest(
    ranked_df: pd.DataFrame,
    clean_stocks_df: pd.DataFrame,
    config: Dict[str, Any],
    regime_aware: bool = True,
    strategy_name: Optional[str] = None,
) -> BacktestResult:
    """Simulate a Vietnam HOSE weekly-rebalanced VN100 portfolio on OOS predictions.

    Execution realism:
      - Signals generated after Close[t] -> Executed at Open[t+1].
      - Rebalance every `rebalance_every_days` sessions (default 5 -> T+2.5 compliant).
      - Buy cost = buy_fee + slippage; Sell cost = sell_fee + sell_tax + slippage.
      - HOSE ±7% limits: cannot buy if locked ceiling at open; cannot sell if locked floor all day.
    """
    bt_cfg = config.get("backtest", {})
    initial_capital = float(bt_cfg.get("initial_capital_vnd", 1_000_000_000))
    rebalance_freq = int(bt_cfg.get("rebalance_every_days", 10))
    min_w_diff = float(bt_cfg.get("min_weight_change_to_trade", 0.03))
    buy_cost = float(bt_cfg.get("buy_fee", 0.0015)) + float(bt_cfg.get("slippage", 0.0010))
    sell_cost = (
        float(bt_cfg.get("sell_fee", 0.0015))
        + float(bt_cfg.get("sell_tax", 0.0010))
        + float(bt_cfg.get("slippage", 0.0010))
    )
    rf_rate = float(bt_cfg.get("risk_free_rate_annual", 0.04))
    enforce_limits = bool(bt_cfg.get("enforce_price_limits", True))

    name = strategy_name or ("VNSP Regime-Aware" if regime_aware else "VNSP Pure Top-K")

    # Determine OOS trading dates from ranked_df
    sig_dates = sorted(pd.to_datetime(ranked_df["date"]).dt.normalize().unique())
    if len(sig_dates) < 3:
        raise ValueError("Not enough OOS dates in ranked_df to run backtest.")

    # Slice full price panel covering OOS dates (including any non-rebalance days in between)
    px = clean_stocks_df.copy()
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px = px[(px["date"] >= sig_dates[0]) & (px["date"] <= sig_dates[-1])].copy()
    all_dates = sorted(px["date"].unique())

    # Fast lookup dicts indexed by (date, symbol)
    px_by_date: Dict[pd.Timestamp, pd.DataFrame] = {
        dt: grp.set_index("symbol") for dt, grp in px.groupby("date", sort=True)
    }
    ranked_by_date: Dict[pd.Timestamp, pd.DataFrame] = {
        dt: grp for dt, grp in ranked_df.groupby(pd.to_datetime(ranked_df["date"]).dt.normalize(), sort=True)
    }

    cash = initial_capital
    holdings: Dict[str, float] = {}          # symbol -> shares
    last_known_price: Dict[str, float] = {}  # fallback valuation if a stock halts briefly
    pending_target_weights: Optional[Dict[str, float]] = None
    pending_forced_sells: set[str] = set()

    equity_records: List[Dict[str, Any]] = []
    trade_records: List[Dict[str, Any]] = []

    for i, dt in enumerate(all_dates):
        day_px = px_by_date.get(dt)
        turnover_today = 0.0

        # 1. Execute pending rebalance / forced sells at Open[dt]
        if day_px is not None and (pending_target_weights is not None or pending_forced_sells):
            # Mark-to-market portfolio at Open[dt] before trading
            open_equity = cash
            for sym, sh in holdings.items():
                if sym in day_px.index:
                    p_open = float(day_px.loc[sym, "open"])
                    last_known_price[sym] = p_open
                else:
                    p_open = last_known_price.get(sym, 0.0)
                open_equity += sh * p_open

            target_w = pending_target_weights if pending_target_weights is not None else {}
            target_syms = set(target_w.keys())

            # Step 1a: Sell positions no longer in target or overweight (plus retry previously floor-locked sells)
            symbols_to_review = set(holdings.keys()) | pending_forced_sells
            traded_notional = 0.0

            for sym in sorted(symbols_to_review):
                sh_held = holdings.get(sym, 0.0)
                if sh_held <= 0:
                    pending_forced_sells.discard(sym)
                    continue
                if sym not in day_px.index:
                    continue

                row_px = day_px.loc[sym]
                p_open = float(row_px["open"])
                locked_floor = int(row_px.get("is_locked_floor_day", 0)) == 1

                desired_val = open_equity * target_w.get(sym, 0.0) if pending_target_weights is not None else 0.0
                if pending_target_weights is None and sym not in pending_forced_sells:
                    continue

                curr_val = sh_held * p_open
                sell_val = curr_val - desired_val
                is_full_exit = desired_val <= 1.0
                weight_diff = sell_val / max(open_equity, 1.0)
                if sell_val > 1.0 and (is_full_exit or weight_diff >= min_w_diff):
                    if enforce_limits and locked_floor:
                        # Cannot sell on a floor-locked HOSE session -> carry forward
                        pending_forced_sells.add(sym)
                        continue
                    sell_shares = min(sh_held, sell_val / p_open)
                    proceeds = sell_shares * p_open * (1.0 - sell_cost)
                    cash += proceeds
                    holdings[sym] = sh_held - sell_shares
                    if holdings[sym] <= 1e-6:
                        holdings.pop(sym, None)
                    pending_forced_sells.discard(sym)
                    traded_notional += sell_shares * p_open
                    trade_records.append(
                        {
                            "date": dt,
                            "symbol": sym,
                            "side": "SELL",
                            "price": p_open,
                            "shares": sell_shares,
                            "notional_vnd": sell_shares * p_open,
                            "cost_vnd": sell_shares * p_open * sell_cost,
                        }
                    )

            # Step 1b: Buy new / underweight target positions at Open[dt]
            if pending_target_weights is not None:
                for sym in sorted(target_syms):
                    if sym not in day_px.index:
                        continue
                    row_px = day_px.loc[sym]
                    p_open = float(row_px["open"])
                    locked_ceil = int(row_px.get("is_locked_ceiling_open", 0)) == 1
                    if enforce_limits and locked_ceil:
                        continue

                    desired_val = open_equity * target_w[sym]
                    curr_val = holdings.get(sym, 0.0) * p_open
                    buy_val = desired_val - curr_val
                    is_new_entry = curr_val <= 1.0
                    weight_diff = buy_val / max(open_equity, 1.0)
                    if buy_val > 1.0 and cash > 1.0 and (is_new_entry or weight_diff >= min_w_diff):
                        max_affordable_val = cash / (1.0 + buy_cost)
                        actual_buy_val = min(buy_val, max_affordable_val)
                        if actual_buy_val > 1.0:
                            buy_shares = actual_buy_val / p_open
                            cash -= actual_buy_val * (1.0 + buy_cost)
                            holdings[sym] = holdings.get(sym, 0.0) + buy_shares
                            traded_notional += actual_buy_val
                            trade_records.append(
                                {
                                    "date": dt,
                                    "symbol": sym,
                                    "side": "BUY",
                                    "price": p_open,
                                    "shares": buy_shares,
                                    "notional_vnd": actual_buy_val,
                                    "cost_vnd": actual_buy_val * buy_cost,
                                }
                            )

            turnover_today = traded_notional / max(open_equity, 1.0)
            pending_target_weights = None

        # 2. Mark-to-market at Close[dt]
        invested_val = 0.0
        for sym, sh in holdings.items():
            if day_px is not None and sym in day_px.index:
                p_close = float(day_px.loc[sym, "close"])
                last_known_price[sym] = p_close
            else:
                p_close = last_known_price.get(sym, 0.0)
            invested_val += sh * p_close

        nav = cash + invested_val
        exposure = invested_val / max(nav, 1.0)
        regime_col = (
            "effective_regime"
            if (dt in ranked_by_date and "effective_regime" in ranked_by_date[dt].columns)
            else "mkt_pred_regime"
        )
        regime = (
            str(ranked_by_date[dt][regime_col].iloc[0])
            if (dt in ranked_by_date and regime_col in ranked_by_date[dt].columns)
            else "Unknown"
        )

        equity_records.append(
            {
                "date": dt,
                "nav": nav,
                "cash": cash,
                "invested": invested_val,
                "exposure": exposure,
                "n_holdings": len(holdings),
                "turnover": turnover_today,
                "regime": regime,
            }
        )

        # 3. After Close[dt], decide next-open rebalance schedule (with Hysteresis buffer)
        if (i % rebalance_freq == 0) and (dt in ranked_by_date):
            pending_target_weights = select_target_weights(
                day_ranked_df=ranked_by_date[dt],
                config=config,
                regime_aware=regime_aware,
                current_holdings=holdings.keys(),
            )

    eq_df = pd.DataFrame(equity_records)
    eq_df["cum_return"] = eq_df["nav"] / initial_capital - 1.0
    eq_df["drawdown"] = eq_df["nav"] / eq_df["nav"].cummax() - 1.0

    trades_df = pd.DataFrame(trade_records)
    metrics = compute_portfolio_metrics(eq_df, risk_free_rate_annual=rf_rate)

    return BacktestResult(
        name=name,
        equity_curve=eq_df,
        trade_log=trades_df,
        metrics=metrics,
    )


def _build_benchmark_curve(
    dates: pd.Series,
    daily_returns: pd.Series,
    initial_capital: float,
    name: str,
    rf_rate: float,
) -> BacktestResult:
    """Construct a buy-and-hold or equal-weight benchmark BacktestResult."""
    df = pd.DataFrame({"date": pd.to_datetime(dates), "ret": daily_returns.fillna(0.0).values})
    df = df.sort_values("date").reset_index(drop=True)
    df.loc[0, "ret"] = 0.0
    df["nav"] = initial_capital * (1.0 + df["ret"]).cumprod()
    df["cum_return"] = df["nav"] / initial_capital - 1.0
    df["drawdown"] = df["nav"] / df["nav"].cummax() - 1.0
    df["exposure"] = 1.0
    df["turnover"] = 0.0
    metrics = compute_portfolio_metrics(df, risk_free_rate_annual=rf_rate)
    return BacktestResult(name=name, equity_curve=df, trade_log=pd.DataFrame(), metrics=metrics)


def run_strategy_suite(
    ranked_df: pd.DataFrame,
    clean_stocks_df: pd.DataFrame,
    indices_df: pd.DataFrame,
    config: Dict[str, Any],
) -> Dict[str, BacktestResult]:
    """Run VNSP Regime-Aware, VNSP Pure Top-K, VN-Index Buy&Hold, and VN100 Equal-Weight."""
    bt_cfg = config.get("backtest", {})
    initial_capital = float(bt_cfg.get("initial_capital_vnd", 1_000_000_000))
    rf_rate = float(bt_cfg.get("risk_free_rate_annual", 0.04))

    res_regime = run_vn_backtest(
        ranked_df=ranked_df,
        clean_stocks_df=clean_stocks_df,
        config=config,
        regime_aware=True,
        strategy_name="VNSP Regime-Aware",
    )
    res_pure = run_vn_backtest(
        ranked_df=ranked_df,
        clean_stocks_df=clean_stocks_df,
        config=config,
        regime_aware=False,
        strategy_name="VNSP Pure Top-K",
    )

    oos_dates = pd.to_datetime(res_regime.equity_curve["date"]).dt.normalize()

    # Benchmark 1: VN-Index Buy & Hold
    vni = indices_df[indices_df["symbol"] == "VNINDEX"].copy()
    vni["date"] = pd.to_datetime(vni["date"]).dt.normalize()
    vni = vni[vni["date"].isin(oos_dates)].sort_values("date")
    res_vni = _build_benchmark_curve(
        dates=vni["date"],
        daily_returns=vni["close"].pct_change(),
        initial_capital=initial_capital,
        name="VN-Index Buy & Hold",
        rf_rate=rf_rate,
    )

    # Benchmark 2: VN100 Equal-Weight
    ew = (
        clean_stocks_df[clean_stocks_df["date"].isin(oos_dates)]
        .groupby("date", as_index=False)["daily_return"]
        .mean()
        .sort_values("date")
    )
    res_ew = _build_benchmark_curve(
        dates=ew["date"],
        daily_returns=ew["daily_return"],
        initial_capital=initial_capital,
        name="VN100 Equal-Weight",
        rf_rate=rf_rate,
    )

    return {
        "VNSP Regime-Aware": res_regime,
        "VNSP Pure Top-K": res_pure,
        "VN-Index Buy & Hold": res_vni,
        "VN100 Equal-Weight": res_ew,
    }
