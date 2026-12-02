"""Pure NumPy/Pandas point-in-time technical & risk indicators."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-smoothed Relative Strength Index (0..100)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> Tuple[pd.Series, pd.Series]:
    """Return price-normalized (macd_norm, macd_hist_norm)."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - sig
    denom = close.replace(0.0, np.nan)
    return macd / denom, hist / denom


def compute_atr_pct(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """Average True Range normalized by Close price."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    return atr / close.replace(0.0, np.nan)


def compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """Average Directional Index (trend strength 0..100)."""
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=close.index).ewm(
        alpha=1.0 / window, min_periods=window, adjust=False
    ).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=close.index).ewm(
        alpha=1.0 / window, min_periods=window, adjust=False
    ).mean() / atr

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = dx.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    return adx


def compute_bollinger(
    close: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> Tuple[pd.Series, pd.Series]:
    """Return Bollinger Band width and %B position."""
    ma = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std()
    upper = ma + num_std * std
    lower = ma - num_std * std
    width = (upper - lower) / ma.replace(0.0, np.nan)
    pct_b = (close - lower) / (upper - lower).replace(0.0, np.nan)
    return width, pct_b


def compute_stoch_k(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """Fast Stochastic %K (0..100)."""
    lowest_low = low.rolling(window, min_periods=window).min()
    highest_high = high.rolling(window, min_periods=window).max()
    return 100.0 * (close - lowest_low) / (highest_high - lowest_low).replace(0.0, np.nan)


def compute_cci(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Commodity Channel Index."""
    tp = (high + low + close) / 3.0
    ma = tp.rolling(window, min_periods=window).mean()
    mad = tp.rolling(window, min_periods=window).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
    )
    return (tp - ma) / (0.015 * mad.replace(0.0, np.nan))


def compute_mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    window: int = 14,
) -> pd.Series:
    """Money Flow Index (volume-weighted RSI, 0..100)."""
    tp = (high + low + close) / 3.0
    mf = tp * volume.fillna(0.0)
    tp_diff = tp.diff()
    pos_mf = np.where(tp_diff > 0, mf, 0.0)
    neg_mf = np.where(tp_diff < 0, mf, 0.0)

    pos_sum = pd.Series(pos_mf, index=close.index).rolling(window, min_periods=window).sum()
    neg_sum = pd.Series(neg_mf, index=close.index).rolling(window, min_periods=window).sum()
    ratio = pos_sum / neg_sum.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + ratio)).fillna(50.0)


def compute_rolling_max_drawdown(close: pd.Series, window: int = 60) -> pd.Series:
    """Rolling drawdown from trailing peak over `window` sessions (<= 0)."""
    rolling_peak = close.rolling(window, min_periods=max(5, window // 4)).max()
    return close / rolling_peak.replace(0.0, np.nan) - 1.0


def compute_downside_vol(
    returns: pd.Series,
    window: int = 20,
    annualize: bool = True,
) -> pd.Series:
    """Trailing downside semi-volatility (sqrt(mean(min(r, 0)^2)))."""
    neg_sq = np.minimum(returns.fillna(0.0), 0.0) ** 2
    semi_var = pd.Series(neg_sq, index=returns.index).rolling(window, min_periods=max(5, window // 2)).mean()
    dvol = np.sqrt(semi_var)
    if annualize:
        dvol = dvol * np.sqrt(252.0)
    return dvol
