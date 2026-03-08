"""Enhanced LightGBM bid predictor with log-space modeling and lag features.

Improvements over lgbm_regime.py:
- Trains in log-space to better handle the heavy-tailed bid distribution
- Excludes dead features (all-NaN/zero columns)
- Explicit lag features (t-2 through t-5 via prev_winning_bid shifts)
- First differences and percentage changes between lags
- Selective derived features: ranges, CoV, trends, spread ratio
- Tuned hyperparameters: learning_rate=0.03, num_leaves=63
"""

from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from feature_engineering import FEATURE_NAMES
from model import Model, Prediction
from models import register_model

logger = logging.getLogger(__name__)

# Features that are always NaN or zero in the dataset
_DEAD_FEATURES = frozenset([
    "regime_prob_high_mev", "current_regime",
    "kalman_fair_value", "kalman_uncertainty", "kalman_gain",
    "kalman_innovation", "kalman_drift",
    "vol_5m", "vol_15m", "vol_30m", "vol_60m",
    "cex_dex_spread_avg", "cex_dex_spread_median",
    "cex_dex_spread_avg_15r", "cex_dex_spread_median_15r",
    "cex_dex_spread_avg_30r", "cex_dex_spread_median_30r",
    "cex_dex_spread_avg_60r", "cex_dex_spread_median_60r",
    "triangular_arb_profit", "eth_price",
    "eth_return_1m", "eth_return_5m",
])

_BASE_FEATURES = [f for f in FEATURE_NAMES if f not in _DEAD_FEATURES]

_BID_FLOOR = 1e-6


def _engineer_train_features(X: pd.DataFrame) -> pd.DataFrame:
    """Build feature set for training — has access to full DataFrame for shifts."""
    df = X[_BASE_FEATURES].copy()

    # --- Explicit lag features via shift (prev_winning_bid is already t-1) ---
    bid_col = X["prev_winning_bid"]
    for lag in [2, 3, 5, 10]:
        df[f"bid_lag{lag}"] = bid_col.shift(lag - 1)

    # --- First differences ---
    df["bid_diff_1"] = bid_col - bid_col.shift(1)
    df["bid_diff_2"] = bid_col - bid_col.shift(2)
    df["bid_diff_5"] = bid_col - bid_col.shift(4)

    # --- Percentage changes ---
    bid_shifted_1 = bid_col.shift(1)
    df["bid_pct_1"] = np.where(
        bid_shifted_1.abs() > _BID_FLOOR,
        (bid_col - bid_shifted_1) / bid_shifted_1,
        0.0,
    )

    # --- Log-transformed bid features ---
    df["log_prev_bid"] = np.log(np.maximum(bid_col, _BID_FLOOR))
    df["log_prev_second"] = np.log(np.maximum(X["prev_second_price"], _BID_FLOOR))

    # --- Rolling range ---
    for w in [5, 15, 60]:
        df[f"bid_range_{w}r"] = X[f"bid_max_{w}r"] - X[f"bid_min_{w}r"]

    # --- CoV ---
    for w in [5, 15]:
        mean_col = X[f"bid_mean_{w}r"]
        std_col = X[f"bid_std_{w}r"]
        df[f"bid_cov_{w}r"] = np.where(mean_col.abs() > 1e-12, std_col / mean_col, 0.0)

    # --- Bid deviation from rolling means ---
    df["bid_vs_mean_5r"] = X["prev_winning_bid"] - X["bid_mean_5r"]
    df["bid_vs_mean_60r"] = X["prev_winning_bid"] - X["bid_mean_60r"]

    # --- Spread ratio ---
    df["spread_ratio"] = np.where(
        X["prev_winning_bid"].abs() > 1e-12,
        X["prev_bid_spread"] / X["prev_winning_bid"],
        0.0,
    )

    # --- Multi-scale trend ---
    df["trend_5_60"] = X["bid_mean_5r"] - X["bid_mean_60r"]

    # --- Cyclical time ---
    df["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24)

    return df


def _engineer_predict_features(X_window: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Build feature set for prediction from the expanding eval window.

    Uses the last few rows of the window to compute lag/diff features.
    """
    last_row = X_window.iloc[[-1]]
    df = last_row[_BASE_FEATURES].copy()

    # --- Explicit lag features from window ---
    bid_vals = X_window["prev_winning_bid"].values
    n = len(bid_vals)
    for lag in [2, 3, 5, 10]:
        idx = n - lag
        df[f"bid_lag{lag}"] = float(bid_vals[idx]) if idx >= 0 else np.nan

    # --- First differences ---
    cur = bid_vals[-1] if n >= 1 else np.nan
    prev1 = bid_vals[-2] if n >= 2 else np.nan
    prev2 = bid_vals[-3] if n >= 3 else np.nan
    prev5 = bid_vals[-5] if n >= 5 else np.nan

    df["bid_diff_1"] = cur - prev1 if n >= 2 else np.nan
    df["bid_diff_2"] = cur - prev2 if n >= 3 else np.nan
    df["bid_diff_5"] = cur - prev5 if n >= 5 else np.nan

    # --- Percentage change ---
    df["bid_pct_1"] = (cur - prev1) / prev1 if n >= 2 and abs(prev1) > _BID_FLOOR else 0.0

    # --- Log features ---
    df["log_prev_bid"] = np.log(max(float(last_row["prev_winning_bid"].iloc[0]), _BID_FLOOR))
    df["log_prev_second"] = np.log(max(float(last_row["prev_second_price"].iloc[0]), _BID_FLOOR))

    # --- Rolling range ---
    for w in [5, 15, 60]:
        df[f"bid_range_{w}r"] = float(last_row[f"bid_max_{w}r"].iloc[0]) - float(last_row[f"bid_min_{w}r"].iloc[0])

    # --- CoV ---
    for w in [5, 15]:
        mean_v = float(last_row[f"bid_mean_{w}r"].iloc[0])
        std_v = float(last_row[f"bid_std_{w}r"].iloc[0])
        df[f"bid_cov_{w}r"] = std_v / mean_v if abs(mean_v) > 1e-12 else 0.0

    # --- Bid deviation ---
    bid = float(last_row["prev_winning_bid"].iloc[0])
    df["bid_vs_mean_5r"] = bid - float(last_row["bid_mean_5r"].iloc[0])
    df["bid_vs_mean_60r"] = bid - float(last_row["bid_mean_60r"].iloc[0])

    # --- Spread ratio ---
    df["spread_ratio"] = (
        float(last_row["prev_bid_spread"].iloc[0]) / bid
        if abs(bid) > 1e-12
        else 0.0
    )

    # --- Trend ---
    df["trend_5_60"] = float(last_row["bid_mean_5r"].iloc[0]) - float(last_row["bid_mean_60r"].iloc[0])

    # --- Cyclical time ---
    hour = float(last_row["hour"].iloc[0])
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    return df.reindex(columns=feature_names)


@register_model("lgbm_enhanced")
class LgbmEnhancedModel(Model):
    """Enhanced LightGBM with log-space training, lag features, and dead feature exclusion."""

    def __init__(self) -> None:
        self._lgb_params = {
            "objective": "regression_l1",
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_child_samples": 25,
            "feature_fraction": 0.75,
            "bagging_fraction": 0.8,
            "bagging_freq": 3,
            "lambda_l1": 0.001,
            "lambda_l2": 0.05,
            "verbose": -1,
        }
        self._num_boost_round = 1500
        self._early_stopping_rounds = 80

        self._model_point: lgb.Booster | None = None
        self._model_q05: lgb.Booster | None = None
        self._model_q95: lgb.Booster | None = None
        self._feature_names: list[str] = []

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        X_eng = _engineer_train_features(X)
        self._feature_names = list(X_eng.columns)

        # Log-transform target
        y_log = np.log(np.maximum(y, _BID_FLOOR))

        # Chronological 80/20 split for early stopping
        split = int(len(X_eng) * 0.8)
        train_data = lgb.Dataset(X_eng.iloc[:split], label=y_log.iloc[:split])
        val_data = lgb.Dataset(
            X_eng.iloc[split:], label=y_log.iloc[split:], reference=train_data
        )

        callbacks = [lgb.early_stopping(self._early_stopping_rounds, verbose=False)]

        # Point model (MAE in log-space)
        self._model_point = lgb.train(
            self._lgb_params,
            train_data,
            num_boost_round=self._num_boost_round,
            valid_sets=[val_data],
            callbacks=callbacks,
        )

        # Q5 lower bound
        q05_params = {**self._lgb_params, "objective": "quantile", "alpha": 0.05}
        self._model_q05 = lgb.train(
            q05_params,
            train_data,
            num_boost_round=self._num_boost_round,
            valid_sets=[val_data],
            callbacks=callbacks,
        )

        # Q95 upper bound
        q95_params = {**self._lgb_params, "objective": "quantile", "alpha": 0.95}
        self._model_q95 = lgb.train(
            q95_params,
            train_data,
            num_boost_round=self._num_boost_round,
            valid_sets=[val_data],
            callbacks=callbacks,
        )

        logger.info(
            "LgbmEnhancedModel trained — %d features, point best_iter=%d",
            len(self._feature_names),
            self._model_point.best_iteration,
        )

    def predict(self, X: pd.DataFrame) -> Prediction:
        if self._model_point is None:
            raise RuntimeError("Model not trained — call train() first")

        row = _engineer_predict_features(X, self._feature_names)

        # Predict in log-space, then exp back
        bid = max(0.0, float(np.exp(self._model_point.predict(row)[0])))
        lower = max(0.0, float(np.exp(self._model_q05.predict(row)[0])))
        upper = max(0.0, float(np.exp(self._model_q95.predict(row)[0])))

        lower = min(lower, bid)
        upper = max(upper, bid)

        return Prediction(round_id=0, bid=bid, lower=lower, upper=upper)

    def hyperparams(self) -> dict:
        return {
            "num_boost_round": self._num_boost_round,
            "early_stopping_rounds": self._early_stopping_rounds,
            "n_features": len(self._feature_names),
            "log_target": True,
            **{k: v for k, v in self._lgb_params.items() if k != "verbose"},
        }

    def feature_columns(self) -> list[str] | None:
        return None
