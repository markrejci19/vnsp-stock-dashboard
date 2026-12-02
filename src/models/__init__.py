"""Time-series validation splitters and ML models for Market and Stock prediction."""

from .splitter import WalkForwardFold, generate_walk_forward_folds, get_final_train_val_dates
from .market_model import (
    MarketEnsembleModel,
    evaluate_market_predictions,
    fit_final_market_model,
    walk_forward_train_market,
)
from .stock_model import (
    StockEnsembleModel,
    evaluate_stock_predictions,
    fit_final_stock_model,
    walk_forward_train_stock,
)

__all__ = [
    "WalkForwardFold",
    "generate_walk_forward_folds",
    "get_final_train_val_dates",
    "MarketEnsembleModel",
    "walk_forward_train_market",
    "fit_final_market_model",
    "evaluate_market_predictions",
    "StockEnsembleModel",
    "walk_forward_train_stock",
    "fit_final_stock_model",
    "evaluate_stock_predictions",
]
