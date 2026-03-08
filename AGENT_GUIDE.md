# Agent Guide: Implementing a Timeboost Bid Prediction Model

This guide walks you through implementing a new prediction model for the Timeboost ML suite, from file creation to evaluation report.

## Prerequisites

```bash
pip install numpy pandas lightgbm absl-py
```

## Overview

The ML suite predicts optimal bids for Arbitrum's Timeboost express lane auctions. The pipeline:

1. **Data** — Feature matrices (62 columns) built from auction rounds, MEV metrics, market data
2. **Model** — Your implementation: receives a DataFrame, predicts the next winning bid
3. **Evaluation** — Walk-forward eval producing a JSON report with MAE, RMSE, MASE, directional accuracy, and interval metrics

Your job: implement a `Model` subclass, register it, and beat the baselines (Naive, EMA).

## Quick Start

### 1. Create `python/models/my_model.py`

```python
from __future__ import annotations

import pandas as pd

from model import Model, Prediction
from models import register_model


@register_model("my_model")
class MyModel(Model):
    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        self._mean = float(y.mean())

    def predict(self, X: pd.DataFrame) -> Prediction:
        bid = self._mean
        return Prediction(round_id=0, bid=bid, lower=bid * 0.8, upper=bid * 1.2)

    def hyperparams(self) -> dict:
        return {}

    def feature_columns(self) -> list[str] | None:
        return None  # use all 62 features
```

### 2. Evaluate

```bash
cd python

# Evaluate your model against all registered models:
python train.py --model=all \
    --train_data=data/train_features.parquet \
    --eval_data=data/eval_features.parquet

# Or evaluate just your model:
python train.py --model=my_model \
    --train_data=data/train_features.parquet \
    --eval_data=data/eval_features.parquet
```

Results are saved as JSON to `results/<model_name>/eval_report.json`.

## Model Interface

Your model must extend `Model` from `python/model.py`:

```python
class Model(ABC):
    name: str = ""  # set automatically by @register_model

    @abstractmethod
    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit on feature matrix X (n, 62) and target y (n,)."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> Prediction:
        """Predict next bid from feature DataFrame. Use X.iloc[[-1]] for the latest row."""

    def hyperparams(self) -> dict:
        """Return hyperparameters for logging in eval report."""
        return {}

    def feature_columns(self) -> list[str] | None:
        """Return subset of features this model uses. None = all 62."""
        return None
```

### Prediction dataclass

```python
@dataclass
class Prediction:
    round_id: int   # set to 0 (populated by evaluation harness)
    bid: float      # predicted optimal bid (ETH)
    lower: float    # lower bound (e.g. 5th percentile)
    upper: float    # upper bound (e.g. 95th percentile)
```

### Model Registration

Register your model with the `@register_model` decorator in `python/models/`:

```python
from models import register_model

@register_model("my_model")
class MyModel(Model):
    ...
```

Any `.py` file in `python/models/` is auto-discovered via `pkgutil`. No other registration step needed.

### Key constraints

- `train()` receives the full training feature matrix and target series
- `predict()` receives an expanding window of eval features — use `X.iloc[[-1]]` for the latest row
- `feature_columns()` lets you declare a subset of the 62 features; return `None` to use all
- `hyperparams()` is logged in the JSON eval report
- Set `lower`/`upper` to meaningful confidence bounds — interval coverage is measured

## Available Features (62 total)

The feature matrix is built by `feature_engineering.py`. Column names from `FEATURE_NAMES`:

### Regime (2)
- `regime_prob_high_mev` — Posterior probability of HIGH_MEV regime
- `current_regime` — Most likely regime (0=LOW, 1=HIGH)

### Kalman (5)
- `kalman_fair_value` — Estimated fair value of the bid
- `kalman_uncertainty` — Filter uncertainty (variance)
- `kalman_gain` — Kalman gain
- `kalman_innovation` — Innovation (prediction error)
- `kalman_drift` — Estimated drift

### Market (19)
- `vol_5m`, `vol_15m`, `vol_30m`, `vol_60m` — ETH price volatility
- `cex_dex_spread` — Raw CEX-DEX spread
- `cex_dex_spread_abs` — Absolute CEX-DEX spread
- `cex_dex_spread_avg`, `cex_dex_spread_median` — Per-round spread stats
- `cex_dex_spread_avg_{15,30,60}r`, `cex_dex_spread_median_{15,30,60}r` — Rolling spread stats
- `total_addressable_mev` — Total MEV available
- `triangular_arb_profit` — Triangular arb profit
- `eth_price` — Binance ETH mid price (USD)
- `eth_return_1m`, `eth_return_5m` — ETH price returns

### Auction (7)
- `prev_winning_bid` — Previous round's winning bid
- `prev_second_price` — Previous round's second price
- `prev_bid_spread` — `winning - second` from previous round
- `prev_num_bidders` — Previous round's bidder count
- `prev_extraction_efficiency` — Previous round's extraction efficiency
- `competitor_bid_max_lag15` — Max of all bids over last 15 rounds
- `competitor_bid_mean_lag15` — Mean of all bids over last 15 rounds

### Rolling (24)
Rolling statistics over 5, 15, 30, and 60 round windows:
- `bid_mean_{W}r`, `bid_std_{W}r`, `bid_max_{W}r`, `bid_min_{W}r` — Winning bid stats
- `mev_mean_{W}r`, `mev_std_{W}r` — Total addressable MEV stats

### Momentum (1)
- `bid_momentum_10` — Current bid minus bid from 10 rounds ago

### Temporal (4)
- `hour` — Hour of day (0–23)
- `day_of_week` — Day of week (0=Mon, 6=Sun)
- `is_us_market_hours` — 1.0 if 14:00–21:00 UTC
- `is_asia_market_hours` — 1.0 if 00:00–07:00 UTC

## Running Evaluation

### Option A: `train.py` CLI (recommended)

```bash
cd python

# All models
python train.py --model=all \
    --train_data=data/train_features.parquet \
    --eval_data=data/eval_features.parquet \
    --output_dir=results

# Single model
python train.py --model=my_model \
    --train_data=data/train_features.parquet \
    --eval_data=data/eval_features.parquet

# From ClickHouse directly
python train.py --model=my_model \
    --start_round=117483 --end_round=425642 \
    --clickhouse_user=brontes --clickhouse_pass=brontes
```

### Option B: `evaluate_model()` in a script

```python
import pandas as pd
from feature_engineering import FEATURE_NAMES
from evaluation import evaluate_model
from models.my_model import MyModel

train_df = pd.read_parquet("data/train_features.parquet")
eval_df = pd.read_parquet("data/eval_features.parquet")

X_train, y_train = train_df[FEATURE_NAMES], train_df["target"]
X_eval, y_eval = eval_df[FEATURE_NAMES], eval_df["target"]

model = MyModel()
report = evaluate_model(model, X_train, y_train, X_eval, y_eval, output_dir="results")

m = report.metrics
print(f"MAE:      {m.mae:.6f}")
print(f"RMSE:     {m.rmse:.6f}")
print(f"MASE:     {m.mase:.4f}")
print(f"DirAcc:   {m.directional_accuracy:.2%}")
print(f"Coverage: {m.interval_coverage:.2%}")
print(f"AvgWidth: {m.interval_avg_width:.6f}")
```

## Eval Report Format

`evaluate_model()` saves a JSON report to `results/<model_name>/eval_report.json`:

```json
{
  "model_name": "my_model",
  "timestamp": "2026-03-04T12:00:00+00:00",
  "metrics": {
    "mae": 0.001234,
    "rmse": 0.002345,
    "mase": 0.85,
    "directional_accuracy": 0.54,
    "interval_coverage": 0.87,
    "interval_avg_width": 0.003200
  },
  "hyperparams": {},
  "train_samples": 4800,
  "eval_samples": 1200
}
```

### Metrics explained

| Metric | What it measures | Target |
|--------|-----------------|--------|
| `mae` | Mean absolute error (ETH) | Lower is better |
| `rmse` | Root mean squared error (ETH) | Lower is better |
| `mase` | MAE / naive_MAE — **primary metric** | < 1.0 beats naive |
| `directional_accuracy` | Fraction of correct up/down predictions | > 0.50 |
| `interval_coverage` | Fraction of actuals within [lower, upper] | ~0.90 |
| `interval_avg_width` | Mean width of prediction interval | Narrower is better |

### Key metric: MASE

**MASE < 1.0 means your model beats the naive baseline.** A MASE of 0.8 means your errors are 80% of the naive model's errors.

## Complete Example: Weighted Moving Average Model

### 1. Create `python/models/wma.py`

```python
"""Weighted Moving Average bid predictor."""
from __future__ import annotations

import numpy as np
import pandas as pd

from model import Model, Prediction
from models import register_model


@register_model("wma")
class WmaModel(Model):
    """Predict next bid as a linearly-weighted moving average of recent bids."""

    def __init__(self, window: int = 15) -> None:
        self._window = window
        self._global_std = 0.0

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        self._global_std = float(y.std())

    def predict(self, X: pd.DataFrame) -> Prediction:
        bids = X["prev_winning_bid"].iloc[-self._window:].values
        n = len(bids)

        weights = np.arange(1, n + 1, dtype=float)
        weights /= weights.sum()

        bid = float(np.dot(bids, weights))

        weighted_var = float(np.dot(weights, (bids - bid) ** 2))
        std = max(np.sqrt(weighted_var), self._global_std * 0.1)

        return Prediction(
            round_id=0,
            bid=bid,
            lower=max(0.0, bid - 1.5 * std),
            upper=bid + 1.5 * std,
        )

    def feature_columns(self) -> list[str]:
        return ["prev_winning_bid"]

    def hyperparams(self) -> dict:
        return {"window": self._window}
```

### 2. Evaluate

```bash
cd python
python train.py --model=all \
    --train_data=data/train_features.parquet \
    --eval_data=data/eval_features.parquet
```

### 3. Check the JSON report

```bash
cat results/wma/eval_report.json
```

### 4. Expected output format

```
Evaluating model: naive
naive           | MAE=0.001234  RMSE=0.002345  MASE=1.0000  DirAcc=48.00%  Coverage=0.00%  AvgWidth=0.000000
Evaluating model: ema
ema             | MAE=0.001100  RMSE=0.002100  MASE=0.8912  DirAcc=52.00%  Coverage=0.00%  AvgWidth=0.000000
Evaluating model: wma
wma             | MAE=0.001050  RMSE=0.001980  MASE=0.8510  DirAcc=54.00%  Coverage=87.00%  AvgWidth=0.003200
```

## Tips

- **Start simple.** Beat naive first (MASE < 1.0), then add complexity.
- **Use `feature_columns()`** to declare which features you need — keeps things explicit.
- **Use `X.iloc[[-1]]`** in `predict()` for the latest feature row (LightGBM-style models do this).
- **Calibrate confidence intervals** — aim for ~90% interval coverage with narrow width.
- **Log hyperparams** via `hyperparams()` for reproducibility in eval reports.
- **Look at existing models** for patterns: `naive.py` (simplest), `ema.py` (baseline), `lgbm_regime.py` (full ML).
- **For ML models**, the feature matrix is pre-computed — you get 62 features ready to use.
