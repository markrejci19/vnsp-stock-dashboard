"""Incremental data loader persisting raw datasets to Google Drive (Parquet)."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
from tqdm.auto import tqdm

from src.data.provider import MacroDataProvider, VnstockDataProvider
from src.utils.io import StoragePaths, load_parquet, save_parquet

logger = logging.getLogger(__name__)


def _merge_incremental(existing: pd.DataFrame, incoming: pd.DataFrame, key_cols: List[str]) -> pd.DataFrame:
    """Merge existing and newly downloaded rows, keeping the latest record per key."""
    if existing.empty:
        return incoming.sort_values(key_cols).reset_index(drop=True)
    if incoming.empty:
        return existing.sort_values(key_cols).reset_index(drop=True)
    combined = pd.concat([existing, incoming], ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"]).dt.normalize()
    combined = combined.drop_duplicates(subset=key_cols, keep="last")
    return combined.sort_values(key_cols).reset_index(drop=True)


class DataPipelineLoader:
    """Manages incremental downloads and Google Drive Parquet checkpoints."""

    def __init__(
        self,
        config: Dict[str, Any],
        paths: StoragePaths,
        vn_provider: Optional[VnstockDataProvider] = None,
        macro_provider: Optional[MacroDataProvider] = None,
    ) -> None:
        self.config = config
        self.paths = paths
        data_cfg = config.get("data", {})
        self.start_date: str = data_cfg.get("start_date", "2018-01-01")
        self.end_date: str = data_cfg.get("end_date") or date.today().strftime("%Y-%m-%d")

        self.vn_provider = vn_provider or VnstockDataProvider(
            sources=data_cfg.get("vnstock_sources", ["VCI", "TCBS"]),
            request_delay_sec=data_cfg.get("request_delay_sec", 0.8),
            max_retries=data_cfg.get("max_retries", 3),
        )
        self.macro_provider = macro_provider or MacroDataProvider(
            macro_tickers=data_cfg.get("macro_tickers")
        )

    def _next_fetch_start(self, existing: pd.DataFrame, lookback_overlap_days: int = 5) -> str:
        """Determine incremental fetch start date with a small overlap to catch adjustments."""
        if existing.empty or "date" not in existing.columns:
            return self.start_date
        last_dt = pd.to_datetime(existing["date"]).max()
        if pd.isna(last_dt):
            return self.start_date
        next_dt = (last_dt - timedelta(days=lookback_overlap_days)).date()
        return max(next_dt, pd.to_datetime(self.start_date).date()).strftime("%Y-%m-%d")

    def update_vn100_universe(self, force_refresh: bool = False) -> pd.DataFrame:
        """Fetch or load VN100 symbol list + sector mapping from Google Drive."""
        if self.paths.vn100_symbols_path.exists() and not force_refresh:
            df = load_parquet(self.paths.vn100_symbols_path)
            logger.info("Loaded cached VN100 universe (%d symbols) from Drive.", len(df))
            return df

        df = self.vn_provider.fetch_vn100_universe()
        save_parquet(df, self.paths.vn100_symbols_path)
        logger.info("Saved VN100 universe (%d symbols) to %s", len(df), self.paths.vn100_symbols_path)
        return df

    def update_indices(
        self,
        index_symbols: Optional[List[str]] = None,
        incremental: bool = True,
    ) -> pd.DataFrame:
        """Download or incrementally update VNINDEX, VN30, VN100 indices to Drive."""
        index_symbols = index_symbols or ["VNINDEX", "VN30", "VN100"]
        existing = load_parquet(self.paths.indices_path) if self.paths.indices_path.exists() else pd.DataFrame()

        frames: List[pd.DataFrame] = []
        for idx_sym in index_symbols:
            sub_existing = (
                existing[existing["symbol"] == idx_sym].copy()
                if (not existing.empty and "symbol" in existing.columns)
                else pd.DataFrame()
            )
            fetch_start = self._next_fetch_start(sub_existing) if incremental else self.start_date
            if fetch_start > self.end_date:
                frames.append(sub_existing)
                continue

            incoming = self.vn_provider.fetch_ohlcv(
                symbol=idx_sym,
                start_date=fetch_start,
                end_date=self.end_date,
                is_index=True,
            )
            merged = _merge_incremental(sub_existing, incoming, key_cols=["symbol", "date"])
            frames.append(merged)

        result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if not result.empty:
            save_parquet(result, self.paths.indices_path)
            logger.info("Saved indices (%d rows) to %s", len(result), self.paths.indices_path)
        return result

    def update_macro(self, incremental: bool = True) -> pd.DataFrame:
        """Download or incrementally update global macro indicators to Drive."""
        existing = load_parquet(self.paths.macro_path) if self.paths.macro_path.exists() else pd.DataFrame()
        fetch_start = self._next_fetch_start(existing) if incremental else self.start_date

        if fetch_start <= self.end_date:
            incoming = self.macro_provider.fetch_macro(start_date=fetch_start, end_date=self.end_date)
            merged = _merge_incremental(existing, incoming, key_cols=["date"])
        else:
            merged = existing

        if not merged.empty:
            save_parquet(merged, self.paths.macro_path)
            logger.info("Saved macro data (%d rows) to %s", len(merged), self.paths.macro_path)
        return merged

    def update_stocks(
        self,
        symbols: Optional[List[str]] = None,
        incremental: bool = True,
        show_progress: bool = True,
    ) -> Dict[str, int]:
        """Download/update each VN100 stock with per-symbol Drive checkpointing.

        Returns a summary dict {symbol: row_count} for successfully updated symbols.
        """
        if symbols is None:
            universe_df = self.update_vn100_universe(force_refresh=False)
            symbols = universe_df["symbol"].tolist()

        summary: Dict[str, int] = {}
        iterator = tqdm(symbols, desc="Updating VN100 stocks") if show_progress else symbols

        for sym in iterator:
            sym_path = self.paths.stock_raw_path(sym)
            existing = load_parquet(sym_path) if sym_path.exists() else pd.DataFrame()
            fetch_start = self._next_fetch_start(existing) if incremental else self.start_date

            if fetch_start <= self.end_date:
                incoming = self.vn_provider.fetch_ohlcv(
                    symbol=sym,
                    start_date=fetch_start,
                    end_date=self.end_date,
                    is_index=False,
                )
                merged = _merge_incremental(existing, incoming, key_cols=["symbol", "date"])
            else:
                merged = existing

            if not merged.empty:
                save_parquet(merged, sym_path)
                summary[sym] = len(merged)

        logger.info("Updated %d / %d VN100 stocks on Drive.", len(summary), len(symbols))
        return summary

    def load_all_raw_stocks(self) -> pd.DataFrame:
        """Load and concatenate all per-symbol raw stock Parquets from Google Drive."""
        files = sorted(self.paths.data_raw_stocks.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(
                f"No stock Parquet files found in {self.paths.data_raw_stocks}. Run update_stocks() first."
            )
        frames = [load_parquet(p) for p in files]
        panel = pd.concat(frames, ignore_index=True)
        panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
        panel["symbol"] = panel["symbol"].astype(str).str.upper()

        # Attach sector metadata if available
        if self.paths.vn100_symbols_path.exists():
            meta = load_parquet(self.paths.vn100_symbols_path)[["symbol", "sector"]].drop_duplicates("symbol")
            panel = panel.merge(meta, on="symbol", how="left")
            panel["sector"] = panel["sector"].fillna("Unknown")
        else:
            panel["sector"] = "Unknown"

        return panel.sort_values(["symbol", "date"]).reset_index(drop=True)
