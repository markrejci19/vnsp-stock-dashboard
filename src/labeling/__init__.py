"""Target labeling modules for Market Prediction and Stock Prediction."""

from .targets import MARKET_REGIME_MAP, build_market_targets, build_stock_targets

__all__ = ["MARKET_REGIME_MAP", "build_market_targets", "build_stock_targets"]
