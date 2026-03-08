"""Abstract model interface for Timeboost bid prediction.

All prediction models implement the Model ABC, ensuring a unified interface
for training, inference, and evaluation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass
class Prediction:
    """Single-round bid prediction with confidence interval."""

    round_id: int
    bid: float       # predicted optimal bid (ETH)
    lower: float     # lower bound (e.g. 5th percentile)
    upper: float     # upper bound (e.g. 95th percentile)


class Model(ABC):
    """Base class for Timeboost bid prediction models.

    Subclasses must implement ``train`` and ``predict``.
    The shared evaluation pipeline (``evaluate_model``) handles
    walk-forward evaluation so all models are compared identically.
    """

    name: str = ""  # set by @register_model decorator

    @abstractmethod
    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit the model on feature matrix X and target y."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> Prediction:
        """Predict the next round's optimal bid from a feature DataFrame."""

    def hyperparams(self) -> dict:
        """Return model hyperparameters for eval report logging."""
        return {}

    def feature_columns(self) -> list[str] | None:
        """Return the subset of feature columns this model uses.

        ``None`` means use all available features.
        """
        return None
