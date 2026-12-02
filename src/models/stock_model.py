"""Stock Prediction Model (VN100 Panel: LightGBM + CatBoost Ensemble + Time Decay)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.models.splitter import generate_walk_forward_folds, get_final_train_val_dates
from src.utils.io import load_artifact, save_artifact

logger = logging.getLogger(__name__)


def _compute_time_decay_weights(dates: pd.Series, half_life_days: Optional[float]) -> np.ndarray:
    """Exponential sample weights emphasizing more recent market regimes."""
    if not half_life_days or half_life_days <= 0:
        return np.ones(len(dates), dtype=float)
    d = pd.to_datetime(dates)
    days_ago = (d.max() - d).dt.days.values.astype(float)
    weights = np.power(0.5, days_ago / float(half_life_days))
    return weights / np.mean(weights)


class StockEnsembleModel:
    """Binary probability ensemble (LightGBM + CatBoost, with sklearn fallback) for VN100."""

    def __init__(self, model_cfg: Dict[str, Any], feature_cols: List[str]) -> None:
        self.model_cfg = model_cfg
        self.feature_cols = list(feature_cols)
        self.models: Dict[str, Any] = {}
        self.weights: Dict[str, float] = {}
        self.train_medians_: Optional[pd.Series] = None

    def _prepare_X(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[self.feature_cols].astype(float).replace([np.inf, -np.inf], np.nan)

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        target_col: str = "target_stock",
    ) -> "StockEnsembleModel":
        X_train = self._prepare_X(train_df)
        y_train = train_df[target_col].astype(int).values
        X_val = self._prepare_X(val_df)
        y_val = val_df[target_col].astype(int).values

        half_life = self.model_cfg.get("time_decay_half_life_days", 500)
        sample_weight = _compute_time_decay_weights(train_df["date"], half_life)

        self.train_medians_ = X_train.median().fillna(0.0)
        cfg_weights = self.model_cfg.get("ensemble_weights", {"lgbm": 0.5, "catboost": 0.5})
        self.models = {}
        self.weights = {}

        # 1. LightGBM Binary Classifier
        if self.model_cfg.get("use_lgbm", True):
            try:
                import lightgbm as lgb  # type: ignore

                params = dict(self.model_cfg.get("lgbm_params", {}))
                clf = lgb.LGBMClassifier(**params)
                clf.fit(
                    X_train,
                    y_train,
                    sample_weight=sample_weight,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
                )
                self.models["lgbm"] = clf
                self.weights["lgbm"] = float(cfg_weights.get("lgbm", 0.5))
            except ImportError:
                logger.warning("lightgbm not installed; skipping LGBM in StockEnsembleModel.")

        # 2. CatBoost Binary Classifier
        if self.model_cfg.get("use_catboost", True):
            try:
                from catboost import CatBoostClassifier, Pool  # type: ignore

                params = dict(self.model_cfg.get("catboost_params", {}))
                clf = CatBoostClassifier(**params)
                tr_pool = Pool(X_train.fillna(self.train_medians_), y_train, weight=sample_weight)
                va_pool = Pool(X_val.fillna(self.train_medians_), y_val)
                clf.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=50, verbose=False)
                self.models["catboost"] = clf
                self.weights["catboost"] = float(cfg_weights.get("catboost", 0.5))
            except ImportError:
                logger.warning("catboost not installed; skipping CatBoost in StockEnsembleModel.")

        # 3. Fallback (when running locally without LGBM/CatBoost)
        if not self.models:
            logger.warning("Using sklearn HistGradientBoostingClassifier fallback for StockModel.")
            hgb = HistGradientBoostingClassifier(
                max_depth=5,
                max_iter=250,
                learning_rate=0.04,
                min_samples_leaf=50,
                l2_regularization=5.0,
                early_stopping=True,
                random_state=42,
            )
            hgb.fit(X_train.fillna(self.train_medians_), y_train, sample_weight=sample_weight)
            self.models["hgb_fallback"] = hgb
            self.weights["hgb_fallback"] = 1.0

        total_w = sum(self.weights.values())
        self.weights = {k: v / total_w for k, v in self.weights.items()}
        return self

    def predict_proba_components(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Return individual member probabilities and weighted ensemble probability."""
        X = self._prepare_X(df)
        X_filled = X.fillna(self.train_medians_)

        out: Dict[str, np.ndarray] = {}
        ens = np.zeros(len(X), dtype=float)
        for name, model in self.models.items():
            inp = X if name == "lgbm" else X_filled
            p = model.predict_proba(inp)[:, 1]
            out[name] = p
            ens += self.weights[name] * p
        out["ensemble"] = np.clip(ens, 1e-6, 1.0 - 1e-6)
        return out

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_proba_components(df)["ensemble"]

    def get_feature_importance(self) -> pd.DataFrame:
        imp_df = pd.DataFrame({"feature": self.feature_cols})
        total = np.zeros(len(self.feature_cols), dtype=float)
        used = 0
        for name, model in self.models.items():
            if hasattr(model, "feature_importances_"):
                vals = np.asarray(model.feature_importances_, dtype=float)
                if vals.sum() > 0:
                    vals = vals / vals.sum()
                    imp_df[f"imp_{name}"] = vals
                    total += self.weights[name] * vals
                    used += 1
        imp_df["importance"] = total if used > 0 else np.nan
        return imp_df.sort_values("importance", ascending=False).reset_index(drop=True)

    def save(self, path: str | Path) -> Path:
        return save_artifact(self, path)

    @staticmethod
    def load(path: str | Path) -> "StockEnsembleModel":
        return load_artifact(path)


def evaluate_stock_predictions(
    oof_df: pd.DataFrame,
    score_col: str = "prob_up",
    top_k: int = 10,
) -> Dict[str, Any]:
    """Compute Classification + Cross-Sectional Quantitative Ranking metrics (IC, ICIR, Spread)."""
    df = oof_df.dropna(subset=["target_stock", "fwd_ret_5d", score_col]).copy()
    y_true = df["target_stock"].astype(int).values
    p_pred = np.clip(df[score_col].values.astype(float), 1e-6, 1.0 - 1e-6)

    daily_ics: List[float] = []
    top_rets: List[float] = []
    bot_rets: List[float] = []
    top_hits: List[float] = []

    for _, grp in df.groupby("date", sort=True):
        if len(grp) < max(top_k * 2, 15):
            continue
        ic, _ = spearmanr(grp[score_col].values, grp["fwd_ret_5d"].values)
        if np.isfinite(ic):
            daily_ics.append(float(ic))
        ordered = grp.sort_values(score_col, ascending=False)
        top_g = ordered.head(top_k)
        bot_g = ordered.tail(top_k)
        top_rets.append(float(top_g["fwd_ret_5d"].mean()))
        bot_rets.append(float(bot_g["fwd_ret_5d"].mean()))
        top_hits.append(float((top_g["fwd_ret_5d"] > 0).mean()))

    ic_arr = np.asarray(daily_ics, dtype=float)
    mean_ic = float(np.mean(ic_arr)) if len(ic_arr) > 0 else np.nan
    std_ic = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else np.nan
    icir = float(mean_ic / std_ic) if (np.isfinite(std_ic) and std_ic > 0) else np.nan

    mean_top = float(np.mean(top_rets)) if top_rets else np.nan
    mean_bot = float(np.mean(bot_rets)) if bot_rets else np.nan

    return {
        "n_oos_rows": int(len(df)),
        "n_oos_dates": int(df["date"].nunique()),
        "roc_auc": float(roc_auc_score(y_true, p_pred)) if len(np.unique(y_true)) == 2 else np.nan,
        "pr_auc": float(average_precision_score(y_true, p_pred)) if len(np.unique(y_true)) == 2 else np.nan,
        "log_loss": float(log_loss(y_true, p_pred)),
        "brier_score": float(brier_score_loss(y_true, p_pred)),
        "mean_rank_ic": mean_ic,
        "std_rank_ic": std_ic,
        "icir": icir,
        "ic_positive_pct": float((ic_arr > 0).mean()) if len(ic_arr) > 0 else np.nan,
        "mean_top_k_fwd_ret_5d": mean_top,
        "mean_bottom_k_fwd_ret_5d": mean_bot,
        "top_minus_bottom_spread_5d": float(mean_top - mean_bot) if (np.isfinite(mean_top) and np.isfinite(mean_bot)) else np.nan,
        "hit_rate_top_k": float(np.mean(top_hits)) if top_hits else np.nan,
    }


def walk_forward_train_stock(
    stock_df: pd.DataFrame,
    feature_cols: List[str],
    config: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run Purged Walk-Forward CV for VN100 Stock Prediction Model."""
    val_cfg = config.get("validation", {})
    stk_cfg = config.get("models", {}).get("stock", {})
    top_k = int(config.get("ranking", {}).get("top_k", 10))

    # Train/eval only on liquid VN100 stocks with valid labels
    labeled = stock_df[
        (stock_df["is_liquid"] == 1) & (stock_df["target_stock"].notna())
    ].sort_values(["date", "symbol"]).reset_index(drop=True)

    folds = generate_walk_forward_folds(
        dates=labeled["date"],
        min_train_days=int(val_cfg.get("min_train_days", 750)),
        val_days=int(val_cfg.get("val_days", 125)),
        test_days=int(val_cfg.get("test_days", 125)),
        purge_days=int(val_cfg.get("purge_days", 5)),
        step_days=int(val_cfg.get("step_days", 125)),
    )

    oof_frames: List[pd.DataFrame] = []
    keep_meta = [
        c
        for c in [
            "date",
            "symbol",
            "sector",
            "close",
            "open",
            "avg_turnover_20d",
            "vol_20d",
            "downside_vol_20d",
            "mdd_60d",
            "beta_60d",
            "floor_count_20d",
            "floor_count_60d",
            "is_locked_ceiling_open",
            "is_locked_floor_day",
            "target_stock",
            "fwd_ret_5d",
            "fwd_ret_5d_open",
            "fwd_excess_ret_5d",
        ]
        if c in labeled.columns
    ]

    for fold in folds:
        logger.info("Stock %s", fold.summary)
        tr_df = labeled[labeled["date"].isin(fold.train_dates)]
        va_df = labeled[labeled["date"].isin(fold.val_dates)]
        te_df = labeled[labeled["date"].isin(fold.test_dates)]

        model = StockEnsembleModel(model_cfg=stk_cfg, feature_cols=feature_cols)
        model.fit(tr_df, va_df, target_col="target_stock")

        comp = model.predict_proba_components(te_df)
        out = te_df[keep_meta].copy()
        out["fold_id"] = fold.fold_id
        out["prob_up"] = comp["ensemble"]
        if "lgbm" in comp:
            out["prob_lgbm"] = comp["lgbm"]
        if "catboost" in comp:
            out["prob_catboost"] = comp["catboost"]
        oof_frames.append(out)

    oof_df = pd.concat(oof_frames, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    metrics = evaluate_stock_predictions(oof_df, score_col="prob_up", top_k=top_k)
    return oof_df, metrics


def fit_final_stock_model(
    stock_df: pd.DataFrame,
    feature_cols: List[str],
    config: Dict[str, Any],
) -> StockEnsembleModel:
    """Train final production Stock Model on all available liquid labeled VN100 history."""
    val_cfg = config.get("validation", {})
    stk_cfg = config.get("models", {}).get("stock", {})

    labeled = stock_df[
        (stock_df["is_liquid"] == 1) & (stock_df["target_stock"].notna())
    ].sort_values(["date", "symbol"]).reset_index(drop=True)

    train_dates, val_dates = get_final_train_val_dates(
        dates=labeled["date"],
        val_days=int(val_cfg.get("val_days", 125)),
        purge_days=int(val_cfg.get("purge_days", 5)),
    )
    tr_df = labeled[labeled["date"].isin(train_dates)]
    va_df = labeled[labeled["date"].isin(val_dates)]

    model = StockEnsembleModel(model_cfg=stk_cfg, feature_cols=feature_cols)
    model.fit(tr_df, va_df, target_col="target_stock")
    return model
