"""Evaluation suite for Timeboost bid prediction models.

Provides:
- ``EvalMetrics``: extended evaluation metrics
- ``EvalReport``: structured report with JSON serialization
- ``evaluate_model()``: train + walk-forward eval + JSON report
- ``compute_metrics()``: compute extended metrics from predictions/actuals
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from model import Model, Prediction

logger = logging.getLogger(__name__)


@dataclass
class EvalMetrics:
    """Evaluation metrics for a model."""

    mae: float = 0.0
    rmse: float = 0.0
    mase: float = 0.0
    directional_accuracy: float = 0.0
    interval_coverage: float = 0.0
    interval_avg_width: float = 0.0
    predictions: list[Prediction] = field(default_factory=list)
    actuals: list[float] = field(default_factory=list)


def compute_metrics(
    predictions: list[Prediction], actuals: list[float]
) -> EvalMetrics:
    """Compute extended metrics from predictions and actuals."""
    n = len(predictions)
    if n == 0:
        return EvalMetrics()

    errors = [abs(p.bid - a) for p, a in zip(predictions, actuals)]
    mae = sum(errors) / n
    rmse = math.sqrt(sum(e * e for e in errors) / n)

    if n >= 2:
        naive_errors = [abs(actuals[i] - actuals[i - 1]) for i in range(1, n)]
        naive_mae = sum(naive_errors) / len(naive_errors)
        mase = mae / naive_mae if naive_mae > 1e-15 else float("inf")
    else:
        mase = float("inf")

    if n >= 2:
        correct = 0
        total = 0
        for i in range(1, n):
            pred_dir = predictions[i].bid - actuals[i - 1]
            actual_dir = actuals[i] - actuals[i - 1]
            if np.sign(pred_dir) == np.sign(actual_dir):
                correct += 1
            total += 1
        directional_accuracy = correct / total if total > 0 else 0.0
    else:
        directional_accuracy = 0.0

    covered = sum(1 for p, a in zip(predictions, actuals) if p.lower <= a <= p.upper)
    interval_coverage = covered / n

    interval_avg_width = sum(p.upper - p.lower for p in predictions) / n

    return EvalMetrics(
        mae=mae, rmse=rmse, mase=mase,
        directional_accuracy=directional_accuracy,
        interval_coverage=interval_coverage,
        interval_avg_width=interval_avg_width,
        predictions=predictions, actuals=actuals,
    )


@dataclass
class EvalReport:
    """Structured evaluation report with JSON serialization."""

    model_name: str
    metrics: EvalMetrics
    hyperparams: dict
    train_samples: int
    eval_samples: int
    eval_round_range: tuple[int, int] | None = None
    timestamp: str = ""

    def to_json(self, path: str) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()

        data = {
            "model_name": self.model_name,
            "timestamp": self.timestamp,
            "metrics": {
                "mae": self.metrics.mae,
                "rmse": self.metrics.rmse,
                "mase": self.metrics.mase,
                "directional_accuracy": self.metrics.directional_accuracy,
                "interval_coverage": self.metrics.interval_coverage,
                "interval_avg_width": self.metrics.interval_avg_width,
            },
            "hyperparams": self.hyperparams,
            "train_samples": self.train_samples,
            "eval_samples": self.eval_samples,
        }
        if self.eval_round_range is not None:
            data["eval_round_range"] = list(self.eval_round_range)

        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def from_json(path: str) -> EvalReport:
        with open(path) as f:
            data = json.load(f)

        metrics = EvalMetrics(
            mae=data["metrics"]["mae"],
            rmse=data["metrics"]["rmse"],
            mase=data["metrics"]["mase"],
            directional_accuracy=data["metrics"]["directional_accuracy"],
            interval_coverage=data["metrics"]["interval_coverage"],
            interval_avg_width=data["metrics"]["interval_avg_width"],
        )
        rr = data.get("eval_round_range")
        return EvalReport(
            model_name=data["model_name"],
            metrics=metrics,
            hyperparams=data["hyperparams"],
            train_samples=data["train_samples"],
            eval_samples=data["eval_samples"],
            eval_round_range=tuple(rr) if rr else None,
            timestamp=data.get("timestamp", ""),
        )


def evaluate_model(
    model: Model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    output_dir: str = "results",
) -> EvalReport:
    """Train a model and run walk-forward evaluation.

    1. Filter X to model.feature_columns() if specified.
    2. Call model.train(X_train, y_train).
    3. Walk-forward prediction on X_eval (skip rows with NaN target).
    4. Compute EvalMetrics.
    5. Save JSON to output_dir/{model.name}/eval_report.json.
    6. Return EvalReport.
    """
    cols = model.feature_columns()

    X_tr = X_train[cols] if cols else X_train
    X_ev = X_eval[cols] if cols else X_eval

    valid_train = y_train.notna()
    X_tr = X_tr.loc[valid_train]
    y_tr = y_train.loc[valid_train]

    model.train(X_tr, y_tr)

    valid_eval = y_eval.notna()
    X_ev_valid = X_ev.loc[valid_eval]
    y_ev_valid = y_eval.loc[valid_eval]

    predictions: list[Prediction] = []
    actuals: list[float] = []

    for i in range(len(X_ev_valid)):
        X_window = X_ev_valid.iloc[: i + 1]
        pred = model.predict(X_window)
        predictions.append(pred)
        actuals.append(float(y_ev_valid.iloc[i]))

    metrics = compute_metrics(predictions, actuals)

    report = EvalReport(
        model_name=model.name,
        metrics=metrics,
        hyperparams=model.hyperparams(),
        train_samples=len(X_tr),
        eval_samples=len(actuals),
    )

    report_dir = os.path.join(output_dir, model.name)
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, "eval_report.json")
    report.to_json(report_path)
    logger.info("Eval report saved to %s", report_path)

    return report
