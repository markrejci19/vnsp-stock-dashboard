"""Plotly visualizations & Daily Google Drive report exports for VNSP."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.backtest.engine import BacktestResult


def build_comparison_table(results: Dict[str, BacktestResult]) -> pd.DataFrame:
    """Assemble clean comparison table across strategies & benchmarks."""
    rows = []
    for name, res in results.items():
        m = res.metrics
        rows.append(
            {
                "Strategy": name,
                "Total Return (%)": round(m.get("total_return", 0.0) * 100, 2),
                "CAGR (%)": round(m.get("cagr", 0.0) * 100, 2),
                "Ann. Vol (%)": round(m.get("annual_volatility", 0.0) * 100, 2),
                "Sharpe": round(m.get("sharpe_ratio", 0.0), 2),
                "Sortino": round(m.get("sortino_ratio", 0.0), 2),
                "Max DD (%)": round(m.get("max_drawdown", 0.0) * 100, 2),
                "Calmar": round(m.get("calmar_ratio", 0.0), 2),
                "Weekly Win (%)": round(m.get("weekly_win_rate", 0.0) * 100, 2),
                "Avg Exposure (%)": round(m.get("avg_exposure", 1.0) * 100, 1),
            }
        )
    return pd.DataFrame(rows)


def plot_equity_and_drawdown(results: Dict[str, BacktestResult], title: str = "VNSP Backtest vs Benchmarks"):
    """Create 2-panel Plotly chart: Cumulative Equity Curve + Drawdown."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.68, 0.32],
        subplot_titles=("Cumulative Return (%)", "Drawdown (%)"),
    )

    colors = {
        "VNSP Regime-Aware": "#1f77b4",
        "VNSP Pure Top-K": "#2ca02c",
        "VN-Index Buy & Hold": "#d62728",
        "VN100 Equal-Weight": "#7f7f7f",
    }

    for name, res in results.items():
        eq = res.equity_curve
        color = colors.get(name, None)
        fig.add_trace(
            go.Scatter(
                x=eq["date"],
                y=eq["cum_return"] * 100.0,
                name=name,
                mode="lines",
                line=dict(width=2.4 if "VNSP" in name else 1.7, color=color),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=eq["date"],
                y=eq["drawdown"] * 100.0,
                name=f"{name} DD",
                mode="lines",
                showlegend=False,
                line=dict(width=1.4, color=color),
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        title=title,
        height=640,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Return (%)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    return fig


def plot_market_regime_history(market_oof: pd.DataFrame, vni_df: pd.DataFrame):
    """Plot VN-Index price colored by predicted regime + 3-class probability stack."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    m = market_oof.copy()
    m["date"] = pd.to_datetime(m["date"]).dt.normalize()
    v = vni_df[["date", "close"]].copy()
    v["date"] = pd.to_datetime(v["date"]).dt.normalize()
    df = m.merge(v, on="date", how="inner").sort_values("date")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.60, 0.40],
        subplot_titles=("VN-Index & Predicted Market Regime (OOS)", "Regime Probabilities"),
    )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["close"],
            mode="lines",
            name="VN-Index",
            line=dict(color="#222222", width=1.6),
        ),
        row=1,
        col=1,
    )

    regime_colors = {"Bullish": "#2ca02c", "Sideways": "#ff7f0e", "Bearish": "#d62728"}
    for reg, col in regime_colors.items():
        sub = df[df["mkt_pred_regime"] == reg]
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["close"],
                mode="markers",
                name=reg,
                marker=dict(size=5, color=col),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(x=df["date"], y=df["mkt_prob_bull"], name="P(Bullish)", stackgroup="one", line=dict(color="#2ca02c")),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["mkt_prob_sideways"], name="P(Sideways)", stackgroup="one", line=dict(color="#ff7f0e")),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["mkt_prob_bear"], name="P(Bearish)", stackgroup="one", line=dict(color="#d62728")),
        row=2,
        col=1,
    )

    fig.update_layout(height=620, template="plotly_white", hovermode="x unified")
    return fig


def plot_decile_returns(decile_df: pd.DataFrame):
    """Bar chart of average 5-session forward return by predicted score bucket."""
    import plotly.graph_objects as go

    fig = go.Figure(
        data=[
            go.Bar(
                x=decile_df["label"],
                y=decile_df["mean_fwd_ret_5d"] * 100.0,
                text=[f"{v*100:.2f}%" for v in decile_df["mean_fwd_ret_5d"]],
                textposition="outside",
                marker_color="#1f77b4",
            )
        ]
    )
    fig.update_layout(
        title="Mean 5-Session Forward Return by Composite Score Quantile (VN100 OOS)",
        yaxis_title="Mean 5D Forward Return (%)",
        template="plotly_white",
        height=400,
    )
    return fig


def plot_rolling_ic(ic_df: pd.DataFrame):
    """Plot Daily & Rolling 20-Session Spearman Rank IC."""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Bar(x=ic_df["date"], y=ic_df["rank_ic"], name="Daily Rank IC", opacity=0.35))
    fig.add_trace(
        go.Scatter(
            x=ic_df["date"],
            y=ic_df["rolling_ic"],
            name="20D Rolling IC",
            line=dict(color="#1f77b4", width=2.2),
        )
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="black")
    fig.update_layout(
        title="Out-of-Sample Cross-Sectional Rank IC (VN100)",
        yaxis_title="Spearman Rank IC",
        template="plotly_white",
        height=380,
    )
    return fig


def export_daily_report(
    as_of_date: pd.Timestamp,
    market_signal: Dict[str, Any],
    ranked_today_df: pd.DataFrame,
    recommended_weights: Dict[str, float],
    output_dir: str | Path,
) -> Dict[str, Path]:
    """Export daily VN100 ranking CSV and standalone HTML dashboard to Google Drive."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date_tag = pd.Timestamp(as_of_date).strftime("%Y%m%d")

    df = ranked_today_df.sort_values("rank").copy()
    df["suggested_weight_pct"] = df["symbol"].map(lambda s: round(recommended_weights.get(s, 0.0) * 100.0, 2))

    display_cols = [
        c
        for c in [
            "rank",
            "symbol",
            "sector",
            "close",
            "prob_up",
            "vol_20d",
            "downside_vol_20d",
            "mdd_60d",
            "beta_60d",
            "turnover_20d_bn",
            "risk_penalty",
            "risk_tier",
            "composite_score",
            "tier",
            "suggested_weight_pct",
        ]
        if c in df.columns
    ]

    csv_path = out_dir / f"daily_vn100_ranking_{date_tag}.csv"
    df[display_cols].to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Build lightweight standalone HTML summary
    top15 = df[display_cols].head(15).copy()
    bot10 = df[display_cols].tail(10).copy()
    for pct_col in ["prob_up", "vol_20d", "downside_vol_20d", "mdd_60d"]:
        if pct_col in top15.columns:
            top15[pct_col] = (top15[pct_col] * 100.0).round(2)
            bot10[pct_col] = (bot10[pct_col] * 100.0).round(2)

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>VNSP Daily Report - {date_tag}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #1f2937; }}
  .card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 10px; padding: 16px 20px; margin-bottom: 20px; }}
  h1, h2 {{ color: #0f172a; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-bottom: 24px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 6px 8px; text-align: right; }}
  th {{ background: #1e293b; color: #fff; text-align: center; }}
  td:nth-child(2), td:nth-child(3), td:nth-child(12), td:nth-child(14) {{ text-align: left; }}
  .note {{ font-size: 12px; color: #64748b; }}
</style>
</head>
<body>
<h1>Vietnam Stock Prediction (VNSP) — Daily Report ({pd.Timestamp(as_of_date).strftime("%Y-%m-%d")})</h1>
<div class="card">
  <h2>1. Market Prediction (VN-Index — Horizon 5 phiên)</h2>
  <p><strong>Trạng thái dự báo:</strong> {market_signal.get("mkt_pred_regime")}
     (<strong>Trạng thái áp dụng sau Confidence Gate:</strong> {ranked_today_df["effective_regime"].iloc[0] if "effective_regime" in ranked_today_df.columns and not ranked_today_df.empty else market_signal.get("mkt_pred_regime")}) |
     <strong>P(Bullish):</strong> {market_signal.get("mkt_prob_bull", 0)*100:.1f}% |
     <strong>P(Sideways):</strong> {market_signal.get("mkt_prob_sideways", 0)*100:.1f}% |
     <strong>P(Bearish):</strong> {market_signal.get("mkt_prob_bear", 0)*100:.1f}% |
     <strong>Độ tin cậy:</strong> {market_signal.get("mkt_confidence", 0)*100:.1f}%</p>
  <p><strong>Tỷ trọng cổ phiếu gợi ý:</strong> {sum(recommended_weights.values())*100:.1f}% (Tiền mặt: {(1.0 - sum(recommended_weights.values()))*100:.1f}%)</p>
</div>
<h2>2. Top 15 Cổ phiếu VN100 Triển vọng nhất (Risk-Adjusted Ranking)</h2>
{top15.to_html(index=False, border=0)}
<h2>3. Bottom 10 Cổ phiếu VN100 Rủi ro / Kém hấp dẫn nhất</h2>
{bot10.to_html(index=False, border=0)}
<p class="note">Disclaimer: Báo cáo phục vụ mục đích nghiên cứu định lượng, không phải khuyến nghị đầu tư tài chính.</p>
</body>
</html>
"""
    html_path = out_dir / f"daily_vnsp_report_{date_tag}.html"
    html_path.write_text(html, encoding="utf-8")

    return {"csv": csv_path, "html": html_path}
