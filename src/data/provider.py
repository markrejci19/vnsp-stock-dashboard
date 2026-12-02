"""Resilient data adapters for Vietnam stocks/indices (DNSE, VNDirect, yfinance, vnstock) and Global Macro."""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# VN100 core constituent universe (HOSE) with ICB-aligned sector grouping.
FALLBACK_VN100_SECTORS: Dict[str, str] = {
    # Banks
    "ACB": "Banks", "BID": "Banks", "CTG": "Banks", "EIB": "Banks", "HDB": "Banks",
    "LPB": "Banks", "MBB": "Banks", "MSB": "Banks", "NAB": "Banks", "OCB": "Banks",
    "SHB": "Banks", "SSB": "Banks", "STB": "Banks", "TCB": "Banks", "TPB": "Banks",
    "VCB": "Banks", "VIB": "Banks", "VPB": "Banks",
    # Securities & Financial Services
    "BSI": "Securities", "CTS": "Securities", "DSE": "Securities", "EVF": "Financials",
    "FTS": "Securities", "HCM": "Securities", "SSI": "Securities", "VCI": "Securities",
    "VIX": "Securities", "VND": "Securities", "BVH": "Insurance",
    # Real Estate & Industrial Parks
    "AGG": "Real Estate", "BCM": "Real Estate", "DIG": "Real Estate", "DXG": "Real Estate",
    "DXS": "Real Estate", "HDC": "Real Estate", "HDG": "Real Estate", "KBC": "Industrial Parks",
    "KDH": "Real Estate", "KOS": "Real Estate", "NLG": "Real Estate", "PDR": "Real Estate",
    "SIP": "Industrial Parks", "SJS": "Real Estate", "SZC": "Industrial Parks", "TCH": "Real Estate",
    "VHM": "Real Estate", "VIC": "Real Estate", "VPI": "Real Estate", "VRE": "Real Estate",
    # Steel & Basic Materials
    "AAA": "Materials", "BFC": "Chemicals", "BMP": "Materials", "DCM": "Chemicals",
    "DGC": "Chemicals", "DHC": "Materials", "DPM": "Chemicals", "GVR": "Materials",
    "HPG": "Steel", "HSG": "Steel", "HT1": "Materials", "NKG": "Steel",
    "PHR": "Materials", "PTB": "Materials", "VGC": "Materials",
    # Technology & Telecom
    "CMG": "Technology", "CTR": "Technology", "FPT": "Technology",
    # Retail & Consumer
    "ANV": "Food & Beverage", "DBC": "Food & Beverage", "DGW": "Retail", "FRT": "Retail",
    "HAG": "Food & Beverage", "IMP": "Healthcare", "KDC": "Food & Beverage", "MSN": "Consumer",
    "MWG": "Retail", "PAN": "Food & Beverage", "PNJ": "Retail", "SAB": "Food & Beverage",
    "SBT": "Food & Beverage", "TLG": "Consumer", "VHC": "Food & Beverage", "VNM": "Food & Beverage",
    # Oil & Gas / Energy / Utilities
    "BWE": "Utilities", "GAS": "Oil & Gas", "GEG": "Utilities", "NT2": "Utilities",
    "PLX": "Oil & Gas", "POW": "Utilities", "PVD": "Oil & Gas", "PVT": "Oil & Gas",
    "REE": "Utilities",
    # Industrials, Construction & Logistics
    "ASM": "Industrials", "BCG": "Industrials", "CII": "Construction", "GEX": "Industrials",
    "GMD": "Logistics", "HAH": "Logistics", "HHV": "Construction", "PC1": "Industrials",
    "SCS": "Logistics", "VCG": "Construction", "VJC": "Aviation", "VSC": "Logistics",
}

FALLBACK_VN100_SYMBOLS: List[str] = list(FALLBACK_VN100_SECTORS.keys())


def _standardize_ohlcv_columns(df: pd.DataFrame, is_index: bool = False) -> pd.DataFrame:
    """Standardize OHLCV column names, dtypes, and VND price units."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]

    rename_map = {
        "time": "date",
        "tradingDate": "date",
        "Date": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "close",
        "Volume": "volume",
        "vol": "volume",
    }
    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})

    if "date" not in out.columns and isinstance(out.index, pd.DatetimeIndex):
        out = out.reset_index().rename(columns={out.index.name or "index": "date"})

    required = ["date", "open", "high", "low", "close", "volume"]
    for col in required:
        if col not in out.columns:
            out[col] = np.nan

    out = out[required].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["date", "close"]).drop_duplicates(subset=["date"], keep="last")
    out = out.sort_values("date").reset_index(drop=True)

    # Convert thousand-VND quotes (e.g., 45.6 -> 45,600 VND) to full VND for stocks
    if not is_index and not out.empty:
        median_close = float(out["close"].median())
        if 0 < median_close < 1000.0:
            for col in ["open", "high", "low", "close"]:
                out[col] = out[col] * 1000.0

    return out


def _date_to_unix(date_str: str, end_of_day: bool = False) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    ts = int(dt.timestamp())
    return ts + 86399 if end_of_day else ts


class VnstockDataProvider:
    """Multi-source adapter for Vietnam stocks/indices (DNSE, VNDirect, yfinance, vnstock)."""

    def __init__(
        self,
        sources: Sequence[str] = ("DNSE", "VNDIRECT", "YFINANCE", "VCI"),
        request_delay_sec: float = 0.25,
        max_retries: int = 3,
    ) -> None:
        self.sources = [str(s).upper() for s in sources]
        self.request_delay_sec = float(request_delay_sec)
        self.max_retries = int(max_retries)

    def _sleep(self, multiplier: float = 1.0) -> None:
        if self.request_delay_sec > 0:
            time.sleep(self.request_delay_sec * multiplier)

    def fetch_vn100_universe(self) -> pd.DataFrame:
        """Fetch VN100 constituent symbols and sector metadata (live if available, else built-in)."""
        symbols: List[str] = []
        sector_map: Dict[str, str] = dict(FALLBACK_VN100_SECTORS)

        # Try vnstock Listing API if installed
        try:
            from vnstock import Listing  # type: ignore

            listing = Listing()
            raw_group = listing.symbols_by_group("VN100")
            if isinstance(raw_group, pd.Series):
                symbols = [str(s).strip().upper() for s in raw_group.dropna().tolist()]
            elif isinstance(raw_group, pd.DataFrame):
                sym_col = "symbol" if "symbol" in raw_group.columns else raw_group.columns[0]
                symbols = [str(s).strip().upper() for s in raw_group[sym_col].dropna().tolist()]

            try:
                ind_df = listing.symbols_by_industries()
                if isinstance(ind_df, pd.DataFrame) and not ind_df.empty:
                    sym_c = next((c for c in ["symbol", "ticker"] if c in ind_df.columns), None)
                    sec_c = next(
                        (c for c in ["icb_name2", "icb_name3", "industry", "sector"] if c in ind_df.columns),
                        None,
                    )
                    if sym_c and sec_c:
                        live_map = dict(
                            zip(
                                ind_df[sym_c].astype(str).str.upper(),
                                ind_df[sec_c].fillna("Unknown").astype(str),
                            )
                        )
                        sector_map.update(live_map)
            except Exception:
                pass
        except Exception:
            pass

        # Try newer vnstock Reference API if installed
        if not symbols:
            try:
                from vnstock import Reference  # type: ignore

                ref = Reference()
                df_ref = ref.index.members("VN100")
                if isinstance(df_ref, pd.DataFrame) and not df_ref.empty:
                    sym_col = "symbol" if "symbol" in df_ref.columns else df_ref.columns[0]
                    symbols = [str(s).strip().upper() for s in df_ref[sym_col].dropna().tolist()]
            except Exception:
                pass

        if not symbols:
            logger.info("Using built-in VN100 universe (%d symbols with sector mapping).", len(FALLBACK_VN100_SYMBOLS))
            symbols = list(FALLBACK_VN100_SYMBOLS)

        seen = set()
        unique_symbols = []
        for s in symbols:
            if s and s not in seen:
                seen.add(s)
                unique_symbols.append(s)

        return pd.DataFrame(
            {
                "symbol": unique_symbols,
                "sector": [sector_map.get(s, "Unknown") for s in unique_symbols],
                "universe": "VN100",
            }
        )

    def _fetch_dnse(self, symbol: str, start_date: str, end_date: str, is_index: bool) -> pd.DataFrame:
        """Fetch daily adjusted OHLCV from DNSE Entrade public TradingView API."""
        ep = "index" if is_index else "stock"
        t_from = _date_to_unix(start_date, end_of_day=False)
        t_to = _date_to_unix(end_date, end_of_day=True)
        url = (
            f"https://services.entrade.com.vn/chart-api/v2/ohlcs/{ep}"
            f"?from={t_from}&to={t_to}&symbol={symbol.upper()}&resolution=1D"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        ts_list = payload.get("t", [])
        if not ts_list:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

        # Convert unix seconds (+7h Vietnam timezone shift) to VN calendar date
        dates = pd.to_datetime(np.asarray(ts_list, dtype=np.int64) + 7 * 3600, unit="s").normalize()
        df = pd.DataFrame(
            {
                "date": dates,
                "open": payload.get("o", []),
                "high": payload.get("h", []),
                "low": payload.get("l", []),
                "close": payload.get("c", []),
                "volume": payload.get("v", []),
            }
        )
        return _standardize_ohlcv_columns(df, is_index=is_index)

    def _fetch_vndirect(self, symbol: str, start_date: str, end_date: str, is_index: bool) -> pd.DataFrame:
        """Fetch daily OHLCV from VNDirect public DChart API."""
        t_from = _date_to_unix(start_date, end_of_day=False)
        t_to = _date_to_unix(end_date, end_of_day=True)
        url = (
            f"https://dchart-api.vndirect.com.vn/dchart/history"
            f"?resolution=D&symbol={symbol.upper()}&from={t_from}&to={t_to}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        ts_list = payload.get("t", [])
        if not ts_list:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

        dates = pd.to_datetime(np.asarray(ts_list, dtype=np.int64) + 7 * 3600, unit="s").normalize()
        df = pd.DataFrame(
            {
                "date": dates,
                "open": payload.get("o", []),
                "high": payload.get("h", []),
                "low": payload.get("l", []),
                "close": payload.get("c", []),
                "volume": payload.get("v", []),
            }
        )
        return _standardize_ohlcv_columns(df, is_index=is_index)

    def _fetch_yfinance(self, symbol: str, start_date: str, end_date: str, is_index: bool) -> pd.DataFrame:
        """Fallback fetcher via Yahoo Finance (.VN suffix for HOSE stocks)."""
        if is_index:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        import yfinance as yf  # type: ignore

        raw = yf.download(
            f"{symbol.upper()}.VN",
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        return _standardize_ohlcv_columns(raw, is_index=False)

    def _fetch_single_vnstock(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        source: str,
        is_index: bool = False,
    ) -> pd.DataFrame:
        if source == "DNSE":
            return self._fetch_dnse(symbol, start_date, end_date, is_index)
        if source == "VNDIRECT":
            return self._fetch_vndirect(symbol, start_date, end_date, is_index)
        if source == "YFINANCE":
            return self._fetch_yfinance(symbol, start_date, end_date, is_index)

        # Optional vnstock library sources (VCI / TCBS / SSI)
        try:
            from vnstock import Vnstock  # type: ignore

            stock_obj = Vnstock().stock(symbol=symbol, source=source)
            df = stock_obj.quote.history(start=start_date, end=end_date, interval="1D")
            return _standardize_ohlcv_columns(df, is_index=is_index)
        except ImportError:
            pass

        from vnstock import Market  # type: ignore

        mkt = Market(source=source.lower()) if source else Market()
        if is_index:
            df = mkt.index(symbol).ohlcv(start=start_date, end=end_date, interval="1D")
        else:
            df = mkt.equity(symbol).ohlcv(start=start_date, end=end_date, interval="1D")
        return _standardize_ohlcv_columns(df, is_index=is_index)

    def fetch_ohlcv(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        is_index: bool = False,
    ) -> pd.DataFrame:
        """Fetch OHLCV with multi-source fallback and exponential backoff retries."""
        last_error: Optional[Exception] = None
        for source in self.sources:
            for attempt in range(1, self.max_retries + 1):
                try:
                    df = self._fetch_single_vnstock(
                        symbol=symbol,
                        start_date=start_date,
                        end_date=end_date,
                        source=source,
                        is_index=is_index,
                    )
                    self._sleep(1.0)
                    if not df.empty:
                        df["symbol"] = symbol.upper()
                        return df
                    break
                except Exception as exc:
                    last_error = exc
                    logger.debug(
                        "[%s][%s] Attempt %d/%d failed: %s",
                        symbol,
                        source,
                        attempt,
                        self.max_retries,
                        exc,
                    )
                    self._sleep(multiplier=float(1.5**attempt))

        logger.warning("Failed to fetch %s from all sources %s. Last error: %s", symbol, self.sources, last_error)
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "symbol"])


class MacroDataProvider:
    """Download global macro / cross-market indicators via yfinance."""

    def __init__(self, macro_tickers: Optional[Dict[str, str]] = None) -> None:
        self.macro_tickers = macro_tickers or {
            "sp500": "^GSPC",
            "dxy": "DX-Y.NYB",
            "usdvnd": "VND=X",
            "us10y": "^TNX",
            "wti": "CL=F",
        }

    def fetch_macro(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch daily close series for configured global macro tickers."""
        try:
            import yfinance as yf  # type: ignore
        except ImportError:
            logger.warning("yfinance not installed; skipping macro data download.")
            return pd.DataFrame(columns=["date"])

        series_dict: Dict[str, pd.Series] = {}
        for name, ticker in self.macro_tickers.items():
            try:
                raw = yf.download(
                    ticker,
                    start=start_date,
                    end=end_date,
                    interval="1d",
                    auto_adjust=True,
                    progress=False,
                )
                if raw is None or raw.empty:
                    logger.warning("No macro data returned for %s (%s)", name, ticker)
                    continue
                if isinstance(raw.columns, pd.MultiIndex):
                    close_s = raw["Close"].iloc[:, 0]
                else:
                    close_s = raw["Close"]
                close_s = pd.to_numeric(close_s, errors="coerce")
                close_s.index = pd.to_datetime(close_s.index).tz_localize(None).normalize()
                series_dict[f"macro_{name}"] = close_s
            except Exception as exc:
                logger.warning("Failed to fetch macro %s (%s): %s", name, ticker, exc)

        if not series_dict:
            return pd.DataFrame(columns=["date"])

        macro_df = pd.DataFrame(series_dict).sort_index()
        macro_df = macro_df.reset_index().rename(columns={"index": "date", "Date": "date"})
        macro_df["date"] = pd.to_datetime(macro_df["date"]).dt.normalize()
        return macro_df
