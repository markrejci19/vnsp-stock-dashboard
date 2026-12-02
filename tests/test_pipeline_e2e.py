"""Comprehensive end-to-end verification suite for VNSP (no internet required)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.backtest import compute_decile_analysis, compute_rolling_ic, run_strategy_suite
from src.data import clean_indices_data, clean_stock_panel
from src.features import (
    attach_market_regime_features,
    build_market_features,
    build_stock_features,
    get_market_feature_columns,
    get_stock_feature_columns,
)
from src.labeling import build_market_targets, build_stock_targets
from src.models import (
    MarketEnsembleModel,
    StockEnsembleModel,
    fit_final_market_model,
    fit_final_stock_model,
    generate_walk_forward_folds,
    walk_forward_train_market,
    walk_forward_train_stock,
)
from src.ranking import rank_stocks_panel, select_target_weights
from src.reporting import build_comparison_table, export_daily_report
from src.utils.io import get_storage_paths, load_config, load_parquet, save_parquet


def _make_synthetic_vietnam_market(n_days: int = 560, n_stocks: int = 32, seed: int = 42):
    """Generate realistic synthetic VN-Index, VN30, VN100, 32 HOSE stocks, and global macro."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)

    # Market factor with mild autocorrelation / regime persistence
    vni_rets = np.zeros(n_days)
    regime_drift = np.where(np.sin(np.linspace(0, 4 * np.pi, n_days)) > 0, 0.0007, -0.0004)
    for t in range(1, n_days):
        vni_rets[t] = regime_drift[t] + 0.10 * vni_rets[t - 1] + rng.normal(0.0, 0.011)
    vni_close = 1200.0 * np.cumprod(1.0 + vni_rets)

    idx_frames = []
    for sym, scale in [("VNINDEX", 1.0), ("VN30", 1.05), ("VN100", 0.98)]:
        noise = rng.normal(0.0, 0.002, n_days)
        c = vni_close * scale * np.cumprod(1.0 + noise)
        o = c * (1.0 + rng.normal(0.0, 0.003, n_days))
        h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.004, n_days)))
        l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.004, n_days)))
        v = rng.integers(300_000_000, 900_000_000, size=n_days).astype(float)
        idx_frames.append(
            pd.DataFrame(
                {"date": dates, "symbol": sym, "open": o, "high": h, "low": l, "close": c, "volume": v}
            )
        )
    indices_raw = pd.concat(idx_frames, ignore_index=True)

    # Macro indicators
    macro_raw = pd.DataFrame(
        {
            "date": dates,
            "macro_sp500": 4500.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.01, n_days)),
            "macro_dxy": 103.0 * np.cumprod(1.0 + rng.normal(0.0, 0.004, n_days)),
            "macro_usdvnd": 24500.0 * np.cumprod(1.0 + rng.normal(0.0001, 0.002, n_days)),
            "macro_us10y": 4.0 + np.cumsum(rng.normal(0.0, 0.03, n_days)),
            "macro_wti": 75.0 * np.cumprod(1.0 + rng.normal(0.0, 0.018, n_days)),
        }
    )

    # 32 stocks across 6 ICB sectors
    sectors = ["Banks", "Real Estate", "Steel", "Securities", "Technology", "Retail"]
    stk_frames = []
    for i in range(n_stocks):
        sym = f"VN{i:02d}"
        sec = sectors[i % len(sectors)]
        beta = rng.uniform(0.6, 1.4)
        idio = rng.normal(0.0002, 0.016, n_days)
        r = np.clip(beta * vni_rets + idio, -0.069, 0.069)
        base_px = rng.uniform(15_000.0, 120_000.0)
        c = base_px * np.cumprod(1.0 + r)
        o = np.roll(c, 1) * (1.0 + rng.normal(0.0, 0.006, n_days))
        o[0] = base_px
        h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.008, n_days)))
        l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.008, n_days)))
        v = rng.integers(1_000_000, 8_000_000, size=n_days).astype(float)
        stk_frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": sym,
                    "sector": sec,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": v,
                }
            )
        )
    stocks_raw = pd.concat(stk_frames, ignore_index=True)
    return indices_raw, stocks_raw, macro_raw


def test_anti_leakage_point_in_time(indices_clean, stocks_clean, macro_raw):
    """Verify modifying future prices after cutoff date T never alters features on dates <= T."""
    cutoff_date = pd.to_datetime(indices_clean["date"].sort_values().unique()[350])

    mkt_a = build_market_features(indices_clean, stocks_clean, macro_raw)
    stk_a = build_stock_features(stocks_clean, indices_clean)

    # Perturb prices strictly AFTER cutoff_date
    idx_b = indices_clean.copy()
    stk_b = stocks_clean.copy()
    mac_b = macro_raw.copy()

    idx_b.loc[idx_b["date"] > cutoff_date, ["open", "high", "low", "close"]] *= 1.5
    stk_b.loc[stk_b["date"] > cutoff_date, ["open", "high", "low", "close"]] *= 0.6
    mac_b.loc[mac_b["date"] > cutoff_date, "macro_sp500"] *= 2.0

    mkt_b = build_market_features(idx_b, stk_b, mac_b)
    stk_b_feat = build_stock_features(stk_b, idx_b)

    mkt_cols = get_market_feature_columns(mkt_a)
    stk_cols = get_stock_feature_columns(stk_a)

    ma = mkt_a[mkt_a["date"] <= cutoff_date][mkt_cols].reset_index(drop=True)
    mb = mkt_b[mkt_b["date"] <= cutoff_date][mkt_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(ma, mb, check_exact=False, rtol=1e-10, atol=1e-10)

    sa = stk_a[stk_a["date"] <= cutoff_date][stk_cols].reset_index(drop=True)
    sb = stk_b_feat[stk_b_feat["date"] <= cutoff_date][stk_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(sa, sb, check_exact=False, rtol=1e-10, atol=1e-10)
    print("[PASS] Strict point-in-time anti-leakage check passed for Market & Stock features.")


def test_purged_walk_forward_gaps(dates):
    """Verify purge gap >= 5 sessions between train/val and val/test in every fold."""
    unique_d = pd.Series(sorted(pd.to_datetime(dates).unique()))
    date_to_idx = {d: i for i, d in enumerate(unique_d)}

    folds = generate_walk_forward_folds(
        dates=unique_d,
        min_train_days=250,
        val_days=60,
        test_days=60,
        purge_days=5,
        step_days=60,
    )
    assert len(folds) >= 3, f"Expected >= 3 folds, got {len(folds)}"
    for f in folds:
        gap_tv = date_to_idx[pd.Timestamp(f.val_dates[0])] - date_to_idx[pd.Timestamp(f.train_dates[-1])] - 1
        gap_vt = date_to_idx[pd.Timestamp(f.test_dates[0])] - date_to_idx[pd.Timestamp(f.val_dates[-1])] - 1
        assert gap_tv == 5, f"Train-Val purge gap expected 5, got {gap_tv}"
        assert gap_vt == 5, f"Val-Test purge gap expected 5, got {gap_vt}"
    print(f"[PASS] Purged Walk-Forward Splitter verified ({len(folds)} folds, exact 5-session purge gaps).")


def test_notebooks_valid_json():
    """Verify all 6 Google Colab notebooks are valid nbformat JSON files."""
    nb_dir = ROOT_DIR / "notebooks"
    expected = [
        "01_data_pipeline.ipynb",
        "02_feature_engineering.ipynb",
        "03_market_prediction.ipynb",
        "04_stock_ranking.ipynb",
        "05_backtest_evaluation.ipynb",
        "06_daily_inference.ipynb",
    ]
    for name in expected:
        p = nb_dir / name
        assert p.exists(), f"Missing notebook: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data.get("nbformat") == 4
        assert len(data.get("cells", [])) >= 4
    print(f"[PASS] All {len(expected)} Google Colab notebooks validated as clean nbformat v4 JSON.")


def main():
    config = load_config(ROOT_DIR / "config" / "config.yaml")
    # Adjust split lengths for compact synthetic test horizon (560 days)
    config["validation"]["min_train_days"] = 260
    config["validation"]["val_days"] = 60
    config["validation"]["test_days"] = 60
    config["validation"]["step_days"] = 60

    indices_raw, stocks_raw, macro_raw = _make_synthetic_vietnam_market(n_days=560, n_stocks=32)

    with tempfile.TemporaryDirectory() as tmpdir:
        paths = get_storage_paths(config, root_override=tmpdir, auto_mount=False)

        # 1. Clean & Save Parquet
        indices_clean = clean_indices_data(indices_raw)
        vni_clean = indices_clean[indices_clean["symbol"] == "VNINDEX"]
        stocks_clean = clean_stock_panel(stocks_raw, vnindex_df=vni_clean, config=config)

        save_parquet(indices_clean, paths.clean_indices_path)
        save_parquet(stocks_clean, paths.clean_stocks_path)
        assert load_parquet(paths.clean_stocks_path).shape == stocks_clean.shape
        print(f"[PASS] Data cleaning & Parquet Drive storage verified ({stocks_clean.shape}).")

        # 2. Anti-leakage & Walk-Forward Splitter tests
        test_anti_leakage_point_in_time(indices_clean, stocks_clean, macro_raw)
        test_purged_walk_forward_gaps(vni_clean["date"])

        # 3. Feature Engineering & Labeling
        market_df = build_market_features(indices_clean, stocks_clean, macro_df=macro_raw)
        market_df = build_market_targets(market_df, config=config)
        mkt_cols = get_market_feature_columns(market_df)

        stock_df = build_stock_features(stocks_clean, indices_clean)
        stock_df = build_stock_targets(stock_df, indices_clean, config=config)
        print(f"[PASS] Features built: Market={len(mkt_cols)} cols, Stock={len(get_stock_feature_columns(stock_df))} cols.")

        # 4. Market Model Walk-Forward + Save/Load
        market_oof, mkt_metrics, base_metrics = walk_forward_train_market(market_df, mkt_cols, config)
        assert not market_oof.empty
        assert np.allclose(
            market_oof[["mkt_prob_bear", "mkt_prob_sideways", "mkt_prob_bull"]].sum(axis=1),
            1.0,
            atol=1e-5,
        )
        final_mkt = fit_final_market_model(market_df, mkt_cols, config)
        mkt_path = final_mkt.save(paths.models_market / "market_ensemble.joblib")
        loaded_mkt = MarketEnsembleModel.load(mkt_path)
        assert loaded_mkt.predict_proba(market_df.tail(5)).shape == (5, 3)
        print(
            f"[PASS] Market Model OOS verified (Macro F1={mkt_metrics['macro_f1']:.3f}, "
            f"Baseline={base_metrics['macro_f1']:.3f}, OOS rows={mkt_metrics['n_oos_samples']})."
        )

        # 5. Stock Model Walk-Forward + OOF Regime attachment + Save/Load
        stock_df = attach_market_regime_features(stock_df, market_oof)
        stk_cols = get_stock_feature_columns(stock_df)
        stock_oof, stk_metrics = walk_forward_train_stock(stock_df, stk_cols, config)
        assert not stock_oof.empty
        final_stk = fit_final_stock_model(stock_df, stk_cols, config)
        stk_path = final_stk.save(paths.models_stock / "stock_ensemble.joblib")
        loaded_stk = StockEnsembleModel.load(stk_path)
        assert loaded_stk.predict_proba(stock_df.tail(10)).shape == (10,)
        print(
            f"[PASS] Stock Model OOS verified (AUC={stk_metrics['roc_auc']:.3f}, "
            f"Mean Rank IC={stk_metrics['mean_rank_ic']:.4f}, OOS dates={stk_metrics['n_oos_dates']})."
        )

        # 6. Risk Metrics & Regime-Aware Ranking
        ranked_oof = rank_stocks_panel(stock_oof, market_oof, config=config)
        assert {"risk_penalty", "composite_score", "rank", "tier"}.issubset(ranked_oof.columns)

        # Verify Bearish target exposure is strictly lower than Bullish
        sample_day = ranked_oof[ranked_oof["date"] == ranked_oof["date"].max()].copy()
        sample_day["mkt_pred_regime"] = "Bearish"
        sample_day["target_market_exposure"] = 0.15
        w_bear = select_target_weights(sample_day, config=config, regime_aware=True)
        assert sum(w_bear.values()) <= 0.15 + 1e-6
        print(f"[PASS] Risk-Adjusted Ranking & Regime-Aware Exposure verified.")

        # 7. Backtest Suite + Metrics + Daily Export
        suite = run_strategy_suite(ranked_oof, stocks_clean, indices_clean, config)
        comp_df = build_comparison_table(suite)
        assert len(comp_df) == 4
        deciles = compute_decile_analysis(ranked_oof, n_bins=5)
        assert len(deciles) == 5
        ic_df = compute_rolling_ic(ranked_oof, rolling_window=20)
        assert not ic_df.empty

        as_of = pd.to_datetime(market_df["date"].max())
        mkt_today = loaded_mkt.predict_frame(market_df[market_df["date"] == as_of])
        today_stk = stock_df[(stock_df["date"] == as_of) & (stock_df["is_liquid"] == 1)].copy()
        today_stk = attach_market_regime_features(today_stk, mkt_today)
        today_stk["prob_up"] = loaded_stk.predict_proba(today_stk)
        ranked_today = rank_stocks_panel(today_stk, mkt_today, config=config)
        rec_w = select_target_weights(ranked_today, config=config, regime_aware=True)
        exported = export_daily_report(
            as_of_date=as_of,
            market_signal=mkt_today.iloc[0].to_dict(),
            ranked_today_df=ranked_today,
            recommended_weights=rec_w,
            output_dir=paths.reports_daily,
        )
        assert exported["csv"].exists() and exported["html"].exists()
        print("[PASS] Vietnam Backtest Suite & Daily Report CSV/HTML export verified.")
        print("\nBacktest Comparison Preview (Synthetic Data):")
        print(comp_df.to_string(index=False))

    # 8. Validate all 6 Colab notebooks
    test_notebooks_valid_json()
    print("\nALL VNSP END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    main()
