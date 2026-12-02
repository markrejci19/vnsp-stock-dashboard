"""Google Drive / Local storage I/O and configuration utilities for VNSP."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def is_colab() -> bool:
    """Return True if running inside Google Colab."""
    try:
        import google.colab  # type: ignore # noqa: F401
        return True
    except ImportError:
        return False


def mount_google_drive(mount_point: str = "/content/drive", force_remount: bool = False) -> bool:
    """Mount Google Drive when running on Google Colab.

    Returns True if Drive is mounted (or already mounted), False outside Colab.
    """
    if not is_colab():
        logger.info("Not running on Google Colab; skipping Google Drive mount.")
        return False

    from google.colab import drive  # type: ignore

    mount_path = Path(mount_point)
    if mount_path.exists() and (mount_path / "MyDrive").exists() and not force_remount:
        logger.info("Google Drive already mounted at %s", mount_point)
        return True

    drive.mount(mount_point, force_remount=force_remount)
    logger.info("Mounted Google Drive at %s", mount_point)
    return True


def load_config(config_path: str | Path = "config/config.yaml") -> Dict[str, Any]:
    """Load YAML master configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class StoragePaths:
    """Structured persistent storage layout on Google Drive (or local fallback)."""

    root: Path
    data_raw: Path
    data_raw_stocks: Path
    data_processed: Path
    models_market: Path
    models_stock: Path
    reports_backtest: Path
    reports_daily: Path

    def ensure_dirs(self) -> "StoragePaths":
        """Create all storage directories if they do not exist."""
        for p in (
            self.root,
            self.data_raw,
            self.data_raw_stocks,
            self.data_processed,
            self.models_market,
            self.models_stock,
            self.reports_backtest,
            self.reports_daily,
        ):
            p.mkdir(parents=True, exist_ok=True)
        return self

    @property
    def vn100_symbols_path(self) -> Path:
        return self.data_raw / "vn100_symbols.parquet"

    @property
    def indices_path(self) -> Path:
        return self.data_raw / "indices.parquet"

    @property
    def macro_path(self) -> Path:
        return self.data_raw / "macro.parquet"

    def stock_raw_path(self, symbol: str) -> Path:
        return self.data_raw_stocks / f"{symbol.upper()}.parquet"

    @property
    def clean_stocks_path(self) -> Path:
        return self.data_processed / "vn100_clean.parquet"

    @property
    def clean_indices_path(self) -> Path:
        return self.data_processed / "indices_clean.parquet"

    @property
    def market_features_path(self) -> Path:
        return self.data_processed / "market_features.parquet"

    @property
    def stock_features_path(self) -> Path:
        return self.data_processed / "stock_features.parquet"

    @property
    def market_oof_path(self) -> Path:
        return self.data_processed / "market_oof_predictions.parquet"

    @property
    def stock_oof_path(self) -> Path:
        return self.data_processed / "stock_oof_predictions.parquet"


def get_storage_paths(
    config: Optional[Dict[str, Any]] = None,
    root_override: Optional[str | Path] = None,
    auto_mount: bool = True,
) -> StoragePaths:
    """Resolve storage paths (Google Drive on Colab, local fallback otherwise)."""
    if root_override is not None:
        root = Path(root_override)
    else:
        storage_cfg = (config or {}).get("storage", {})
        if is_colab():
            if auto_mount:
                mount_google_drive()
            root = Path(storage_cfg.get("colab_drive_root", "/content/drive/MyDrive/VNSP"))
        else:
            root = Path(storage_cfg.get("local_root", "./drive_outputs"))

    paths = StoragePaths(
        root=root,
        data_raw=root / "data" / "raw",
        data_raw_stocks=root / "data" / "raw" / "stocks",
        data_processed=root / "data" / "processed",
        models_market=root / "models" / "market",
        models_stock=root / "models" / "stock",
        reports_backtest=root / "reports" / "backtest",
        reports_daily=root / "reports" / "daily",
    )
    return paths.ensure_dirs()


def save_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Save DataFrame as compressed Parquet file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(target, index=False, compression="snappy")
    return target


def load_parquet(path: str | Path) -> pd.DataFrame:
    """Load DataFrame from Parquet file."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Parquet file not found: {target}")
    return pd.read_parquet(target)


def save_json(payload: Dict[str, Any], path: str | Path) -> Path:
    """Write dictionary to JSON with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    return target


def load_json(path: str | Path) -> Dict[str, Any]:
    """Read JSON file into dictionary."""
    target = Path(path)
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_artifact(obj: Any, path: str | Path) -> Path:
    """Persist Python/ML model object using joblib."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, target, compress=3)
    return target


def load_artifact(path: str | Path) -> Any:
    """Load persisted Python/ML model object."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Artifact not found: {target}")
    return joblib.load(target)
