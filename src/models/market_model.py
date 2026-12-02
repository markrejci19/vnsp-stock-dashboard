"""Market Prediction Model (VN-Index 3-Class: Bearish / Sideways / Bullish)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.labeling.targets import MARKET_REGIME_MAP
from src.models.splitter import generate_walk_forward_folds, get_final_train_val_dates
from src.utils.io import load_artifact, save_artifact

logger = logging.getLogger(__name__)


def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to predicted class probabilities."""
    eps = 1e-7
    logits = np.log(np.clip(probs, eps, 1.0))
    return softmax(logits / max(temperature, 0.05), axis=1)


def _fit_temperature(val_probs: np.ndarray, val_y: np.ndarray) -> float:
    """Find optimal temperature scalar T minimizing multi-class log-loss on validation set."""
    def objective(t: float) -> float:
        scaled = _apply_temperature(val_probs, t)
        return float(log_loss(val_y, scaled, labels=[0, 1, 2]))

    res = minimize_scalar(objective, bounds=(0.25, 4.0), method="bounded")
    return float(res.x) if res.success else 1.0


class MarketEnsembleModel:
    """Ensemble of LightGBM + CatBoost (with sklearn fallback) + Temperature Calibration."""

    def __init__(self, model_cfg: Dict[str, Any], feature_cols: List[str]) -> None:
        self.model_cfg = model_cfg
        self.feature_cols = list(feature_cols)
        self.models: Dict[str, Any] = {}
        self.weights: Dict[str, float] = {}
        self.temperature: float = 1.0
        self.train_medians_: Optional[pd.Series] = None

    def _prepare_X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.feature_cols].astype(float).replace([np.inf, -np.inf], np.nan)
        return X

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        target_col: str = "target_market",
    ) -> "MarketEnsembleModel":
        X_train = self._prepare_X(train_df)
        y_train = train_df[target_col].astype(int).values
        X_val = self._prepare_X(val_df)
        y_val = val_df[target_col].astype(int).values

        self.train_medians_ = X_train.median().fillna(0.0)
        cfg_weights = self.model_cfg.get("ensemble_weights", {"lgbm": 0.5, "catboost": 0.5})
        self.models = {}
        self.weights = {}

        # 1. LightGBM Multiclass
        if self.model_cfg.get("use_lgbm", True):
            try:
                import lightgbm as lgb  # type: ignore

                params = dict(self.model_cfg.get("lgbm_params", {}))
                clf = lgb.LGBMClassifier(**params)
                clf.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
                )
                self.models["lgbm"] = clf
                self.weights["lgbm"] = float(cfg_weights.get("lgbm", 0.5))
            except ImportError:
                logger.warning("lightgbm not installed; skipping LGBM in MarketEnsembleModel.")

        # 2. CatBoost Multiclass
        if self.model_cfg.get("use_catboost", True):
            try:
                from catboost import CatBoostClassifier  # type: ignore

                params = dict(self.model_cfg.get("catboost_params", {}))
                clf = CatBoostClassifier(**params)
                clf.fit(
                    X_train.fillna(self.train_medians_),
                    y_train,
                    eval_set=(X_val.fillna(self.train_medians_), y_val),
                    early_stopping_rounds=50,
                    verbose=False,
                )
                self.models["catboost"] = clf
                self.weights["catboost"] = float(cfg_weights.get("catboost", 0.5))
            except ImportError:
                logger.warning("catboost not installed; skipping CatBoost in MarketEnsembleModel.")

        # 3. Fallback (when running in minimal local env without LGBM/CatBoost)
        if not self.models:
            logger.warning("Using sklearn HistGradientBoostingClassifier fallback for MarketModel.")
            hgb = HistGradientBoostingClassifier(
                max_depth=4,
                max_iter=250,
                learning_rate=0.04,
                min_samples_leaf=25,
                l2_regularization=5.0,
                class_weight="balanced",
                early_stopping=True,
                random_state=42,
            )
            hgb.fit(X_train.fillna(self.train_medians_), y_train)
            self.models["hgb_fallback"] = hgb
            self.weights["hgb_fallback"] = 1.0

        # Normalize ensemble weights
        total_w = sum(self.weights.values())
        self.weights = {k: v / total_w for k, v in self.weights.items()}

        # Temperature scaling on validation fold
        if self.model_cfg.get("calibrate", True) and len(np.unique(y_val)) == 3:
            raw_val_probs = self._predict_raw_proba(X_val)
            self.temperature = _fit_temperature(raw_val_probs, y_val)
        else:
            self.temperature = 1.0

        return self

    def _predict_raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = np.zeros((len(X), 3), dtype=float)
        X_filled = X.fillna(self.train_medians_)
        for name, model in self.models.items():
            inp = X if name == "lgbm" else X_filled
            p = model.predict_proba(inp)
            probs += self.weights[name] * p
        return probs

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._prepare_X(df)
        raw = self._predict_raw_proba(X)
        return _apply_temperature(raw, self.temperature)

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame of Market probabilities, regime label, confidence & continuous score."""
        probs = self.predict_proba(df)
        pred_cls = np.argmax(probs, axis=1)
        sorted_p = np.sort(probs, axis=1)
        confidence = sorted_p[:, -1] - sorted_p[:, -2]

        out = pd.DataFrame(
            {
                "date": pd.to_datetime(df["date"]).values,
                "mkt_prob_bear": probs[:, 0],
                "mkt_prob_sideways": probs[:, 1],
                "mkt_prob_bull": probs[:, 2],
                "mkt_pred_class": pred_cls,
                "mkt_pred_regime": [MARKET_REGIME_MAP[int(c)] for c in pred_cls],
                "mkt_confidence": confidence,
                "mkt_score": probs[:, 2] - probs[:, 0],
            }
        )
        return out

    def get_feature_importance(self) -> pd.DataFrame:
        """Return averaged normalized feature importance across ensemble members."""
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
    def load(path: str | Path) -> "MarketEnsembleModel":
        return load_artifact(path)


def evaluate_market_predictions(oof_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute statistical + economic metrics on Out-of-Sample Market predictions."""
    df = oof_df.dropna(subset=["target_market"]).copy()
    y_true = df["target_market"].astype(int).values
    y_pred = df["mkt_pred_class"].astype(int).values
    probs = df[["mkt_prob_bear", "mkt_prob_sideways", "mkt_prob_bull"]].values

    # Economic accuracy: actual mean 5d return inside each predicted regime
    econ = {}
    for cls_id, name in MARKET_REGIME_MAP.items():
        sub = df[df["mkt_pred_class"] == cls_id]
        econ[name] = {
            "count": int(len(sub)),
            "mean_fwd_ret_5d": float(sub["fwd_ret_5d"].mean()) if len(sub) > 0 else np.nan,
            "median_fwd_ret_5d": float(sub["fwd_ret_5d"].median()) if len(sub) > 0 else np.nan,
            "hit_rate_pos": float((sub["fwd_ret_5d"] > 0).mean()) if len(sub) > 0 else np.nan,
        }

    return {
        "n_oos_samples": int(len(df)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, np.clip(probs, 1e-7, 1.0), labels=[0, 1, 2])),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "economic_by_predicted_regime": econ,
    }


def walk_forward_train_market(
    market_df: pd.DataFrame,
    feature_cols: List[str],
    config: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Run Purged Walk-Forward CV for Market Model + Logistic Regression Baseline."""
    val_cfg = config.get("validation", {})
    mkt_cfg = config.get("models", {}).get("market", {})

    labeled = market_df.dropna(subset=["target_market"]).sort_values("date").reset_index(drop=True)
    folds = generate_walk_forward_folds(
        dates=labeled["date"],
        min_train_days=int(val_cfg.get("min_train_days", 750)),
        val_days=int(val_cfg.get("val_days", 125)),
        test_days=int(val_cfg.get("test_days", 125)),
        purge_days=int(val_cfg.get("purge_days", 5)),
        step_days=int(val_cfg.get("step_days", 125)),
    )

    oof_frames: List[pd.DataFrame] = []
    base_frames: List[pd.DataFrame] = []

    for fold in folds:
        logger.info("Market %s", fold.summary)
        tr_df = labeled[labeled["date"].isin(fold.train_dates)]
        va_df = labeled[labeled["date"].isin(fold.val_dates)]
        te_df = labeled[labeled["date"].isin(fold.test_dates)]

        # Primary Ensemble Model
        model = MarketEnsembleModel(model_cfg=mkt_cfg, feature_cols=feature_cols)
        model.fit(tr_df, va_df, target_col="target_market")
        pred_te = model.predict_frame(te_df)
        pred_te["fold_id"] = fold.fold_id
        pred_te["target_market"] = te_df["target_market"].values
        pred_te["fwd_ret_5d"] = te_df["fwd_ret_5d"].values
        oof_frames.append(pred_te)

        # Baseline Logistic Regression
        base_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, class_weight="balanced", C=0.2)),
            ]
        )
        tr_val = pd.concat([tr_df, va_df], ignore_index=True)
        X_tr_b = tr_val[feature_cols].replace([np.inf, -np.inf], np.nan)
        y_tr_b = tr_val["target_market"].astype(int).values
        X_te_b = te_df[feature_cols].replace([np.inf, -np.inf], np.nan)
        base_pipe.fit(X_tr_b, y_tr_b)
        b_probs = base_pipe.predict_proba(X_te_b)
        b_df = pd.DataFrame(
            {
                "date": te_df["date"].values,
                "mkt_prob_bear": b_probs[:, 0],
                "mkt_prob_sideways": b_probs[:, 1],
                "mkt_prob_bull": b_probs[:, 2],
                "mkt_pred_class": np.argmax(b_probs, axis=1),
                "target_market": te_df["target_market"].values,
                "fwd_ret_5d": te_df["fwd_ret_5d"].values,
            }
        )
        base_frames.append(b_df)

    oof_df = pd.concat(oof_frames, ignore_index=True).sort_values("date").reset_index(drop=True)
    base_oof_df = pd.concat(base_frames, ignore_index=True).sort_values("date").reset_index(drop=True)

    metrics = evaluate_market_predictions(oof_df)
    baseline_metrics = evaluate_market_predictions(base_oof_df)
    return oof_df, metrics, baseline_metrics


def fit_final_market_model(
    market_df: pd.DataFrame,
    feature_cols: List[str],
    config: Dict[str, Any],
) -> MarketEnsembleModel:
    """Train final production Market Model on all available labeled history."""
    val_cfg = config.get("validation", {})
    mkt_cfg = config.get("models", {}).get("market", {})
    labeled = market_df.dropna(subset=["target_market"]).sort_values("date").reset_index(drop=True)

    train_dates, val_dates = get_final_train_val_dates(
        dates=labeled["date"],
        val_days=int(val_cfg.get("val_days", 125)),
        purge_days=int(val_cfg.get("purge_days", 5)),
    )
    tr_df = labeled[labeled["date"].isin(train_dates)]
    va_df = labeled[labeled["date"].isin(val_dates)]

    model = MarketEnsembleModel(model_cfg=mkt_cfg, feature_cols=feature_cols)
    model.fit(tr_df, va_df, target_col="target_market")
    return model
