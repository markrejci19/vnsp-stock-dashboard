"""Interactive reporting, Plotly dashboards, and daily Google Drive export utilities."""

from .dashboard import (
    build_comparison_table,
    export_daily_report,
    plot_decile_returns,
    plot_equity_and_drawdown,
    plot_market_regime_history,
    plot_rolling_ic,
)

__all__ = [
    "build_comparison_table",
    "plot_equity_and_drawdown",
    "plot_market_regime_history",
    "plot_decile_returns",
    "plot_rolling_ic",
    "export_daily_report",
]
