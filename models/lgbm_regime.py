"""LightGBM bid predictor with regime and Kalman features.

Refactored from bid_predictor.py to use the new DataFrame-based Model
interface. Feature engineering is handled upstream by feature_engineering.py.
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


@register_model("lgbm_regime")
class LgbmRegimeModel(Model):
    """LightGBM-based bid predictor.

    Trains point + quantile (q05, q95) models on the shared feature matrix.
    """

    def __init__(
        self,
        *,
        lgb_params: dict | None = None,
        num_boost_round: int = 500,
        early_stopping_rounds: int = 50,
    ) -> None:
        self._lgb_params = lgb_params or {
            "objective": "regression_l1",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
        }
        self._num_boost_round = num_boost_round
        self._early_stopping_rounds = early_stopping_rounds

        self._model_point: lgb.Booster | None = None
        self._model_q05: lgb.Booster | None = None
        self._model_q95: lgb.Booster | None = None

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        # Chronological 80/20 split for early stopping
        split = int(len(X) * 0.8)
        train_data = lgb.Dataset(X.iloc[:split], label=y.iloc[:split])
        val_data = lgb.Dataset(X.iloc[split:], label=y.iloc[split:], reference=train_data)

        callbacks = [lgb.early_stopping(self._early_stopping_rounds, verbose=False)]

        # Point model (MAE / L1)
        self._model_point = lgb.train(
            self._lgb_params, train_data,
            num_boost_round=self._num_boost_round,
            valid_sets=[val_data], callbacks=callbacks,
        )

        # Q5 model
        q05_params = {**self._lgb_params, "objective": "quantile", "alpha": 0.05}
        self._model_q05 = lgb.train(
            q05_params, train_data,
            num_boost_round=self._num_boost_round,
            valid_sets=[val_data], callbacks=callbacks,
        )

        # Q95 model
        q95_params = {**self._lgb_params, "objective": "quantile", "alpha": 0.95}
        self._model_q95 = lgb.train(
            q95_params, train_data,
            num_boost_round=self._num_boost_round,
            valid_sets=[val_data], callbacks=callbacks,
        )

        logger.info(
            "LgbmRegimeModel trained on %d samples (point best_iter=%d)",
            split, self._model_point.best_iteration,
        )

    def predict(self, X: pd.DataFrame) -> Prediction:
        if self._model_point is None:
            raise RuntimeError("Model not trained — call train() first")

        row = X.iloc[[-1]]
        bid = max(0.0, float(self._model_point.predict(row)[0]))
        lower = max(0.0, float(self._model_q05.predict(row)[0]))
        upper = max(0.0, float(self._model_q95.predict(row)[0]))

        lower = min(lower, bid)
        upper = max(upper, bid)

        return Prediction(round_id=0, bid=bid, lower=lower, upper=upper)

    def hyperparams(self) -> dict:
        return {
            "num_boost_round": self._num_boost_round,
            "early_stopping_rounds": self._early_stopping_rounds,
            **{k: v for k, v in self._lgb_params.items() if k != "verbose"},
        }
