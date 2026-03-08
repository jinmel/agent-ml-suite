"""EMA baseline: exponential moving average of winning bids."""

from __future__ import annotations

import pandas as pd

from model import Model, Prediction
from models import register_model


@register_model("ema")
class EmaModel(Model):
    """Predict winning_bid_{t+1} = EMA(winning_bids, span)."""

    def __init__(self, span: int = 10) -> None:
        self._span = span

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        pass

    def predict(self, X: pd.DataFrame) -> Prediction:
        bids = pd.Series(X["prev_winning_bid"].values)
        ema = bids.ewm(span=self._span, adjust=False).mean()
        bid = float(ema.iloc[-1])
        return Prediction(round_id=0, bid=bid, lower=bid, upper=bid)

    def feature_columns(self) -> list[str]:
        return ["prev_winning_bid"]

    def hyperparams(self) -> dict:
        return {"span": self._span}
