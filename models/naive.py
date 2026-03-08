"""Naive baseline: predict the previous winning bid."""

from __future__ import annotations

import pandas as pd

from model import Model, Prediction
from models import register_model


@register_model("naive")
class NaiveModel(Model):
    """Predict winning_bid_{t+1} = winning_bid_t."""

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        pass

    def predict(self, X: pd.DataFrame) -> Prediction:
        bid = float(X["prev_winning_bid"].iloc[-1])
        return Prediction(round_id=0, bid=bid, lower=bid, upper=bid)

    def feature_columns(self) -> list[str]:
        return ["prev_winning_bid"]
