# Timeboost Express Lane Auction Price Predictor

## Implementation Plan

---

## System Overview

The system predicts the fair value and likely winning bid of the next Timeboost express lane round using a four-layer architecture. Each layer builds on the previous one, producing increasingly refined estimates that flow downstream as features.

```
Binance prices ──┐
CEX-DEX spreads ─┤
On-chain MEV ────┤
                 ▼
         ┌──────────────┐
         │   Layer 1    │  Regime Detection
         │  MS-AR Model │  → regime probabilities (high-MEV, low-MEV, collusive)
         └──────┬───────┘
                │ regime_probs, regime_id
                ▼
         ┌──────────────┐
         │   Layer 2    │  Fair Value Tracking
         │ Kalman Filter│  → smoothed fair value + uncertainty
         └──────┬───────┘
                │ fair_value, fair_value_var
                ▼
         ┌──────────────┐
         │   Layer 3    │  Feature-Rich Prediction
         │   LightGBM   │  → point prediction + prediction intervals
         └──────┬───────┘
                │ prediction, quantiles
                ▼
         ┌──────────────┐
         │   Layer 4    │  Online Adaptation
         │  FTRL/EMA    │  → final blended estimate + confidence
         │  Ensemble    │
         └──────────────┘
                │
                ▼
          Final Prediction
```

---

## Data Requirements

### Feature Sources

**Exogenous (external market data):**

- Binance ETH-USDT mid price, sampled at round boundaries (every 60s)
- Binance BTC-USDT mid price
- Realized volatility: rolling std of log returns over 5, 15, 30, 60 minute windows
- CEX-DEX spread: Binance ETH price minus Arbitrum DEX weighted mid price
- Total addressable MEV per round (from Brontes pipeline, aggregated across pools)

**Endogenous (auction system data):**

- Winning bid per round
- Second price (payment) per round
- Bid spread: winning_bid - second_price
- All competitor bids (15-minute lagged)
- Realized arbitrage profit by express lane controller
- Extraction efficiency: realized_profit / total_addressable_mev
- Number of active bidders per round

**Temporal features (engineered):**

- Hour of day, day of week (one-hot or cyclical encoding)
- US market hours flag, Asia market hours flag
- Rolling statistics of winning bids: mean, std, max, min over 5/15/30/60 rounds
- Rolling statistics of arb profits over same windows
- Lagged winning bids: t-1, t-2, t-5, t-15
- Bid momentum: winning_bid_t - EMA(winning_bid, span=10)

### Data Schema

```python
@dataclass
class RoundData:
    round_id: int
    timestamp: datetime

    # Auction outcomes
    winning_bid: float          # in ETH
    second_price: float         # in ETH (what winner pays)
    winner_address: str
    all_bids: list[float]       # all bids submitted this round
    num_bidders: int

    # MEV data
    realized_arb_profit: float  # ETH earned by controller
    total_addressable_mev: float # estimated total available MEV
    extraction_efficiency: float # realized / addressable

    # Market data at round boundary
    binance_eth_mid: float
    binance_btc_mid: float
    cex_dex_spread: float

    # Pre-computed volatility
    vol_5m: float
    vol_15m: float
    vol_30m: float
    vol_60m: float
```

---

## Layer 1: Regime Detection (Markov-Switching AR)

### Purpose

Classify the current market into one of 2-3 latent regimes and output the probability of each regime, plus transition probabilities for the next round. This conditions all downstream layers.

### Regimes (start with 2, expand to 3 if data supports it)

- **Low-MEV regime**: calm market, tight spreads, bids near reserve. Characterized by low volatility, low mean winning bid, low variance.
- **High-MEV regime**: volatile market, wide CEX-DEX spreads, elevated bids. Higher mean, higher variance, stronger correlation between volatility and bids.
- **Collusive regime** (optional 3rd state): bids systematically below expected value given market conditions. Detectable as a regime where extraction efficiency is high but bids remain at reserve.

### Model Specification

Markov-Switching AR(1) with exogenous variables and switching variance:

```
winning_bid_t = μ_{S_t} + β_{S_t} · X_t + φ_{S_t} · winning_bid_{t-1} + ε_t

where:
  S_t ∈ {0, 1} (or {0, 1, 2} for 3-state)
  X_t = [vol_15m, cex_dex_spread, total_addressable_mev]
  ε_t ~ N(0, σ²_{S_t})

  μ, β, φ, σ² all switch between regimes
```

### Implementation

```python
# Library: statsmodels
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

class RegimeDetector:
    def __init__(self, n_regimes=2, ar_order=1):
        self.n_regimes = n_regimes
        self.ar_order = ar_order
        self.model = None
        self.results = None

    def fit(self, winning_bids: pd.Series, exog: pd.DataFrame):
        """
        Fit MS-AR model.

        Args:
            winning_bids: Series of winning bid values indexed by round
            exog: DataFrame with columns [vol_15m, cex_dex_spread, total_addressable_mev]
        """
        self.model = MarkovAutoregression(
            endog=winning_bids,
            k_regimes=self.n_regimes,
            order=self.ar_order,
            switching_ar=False,       # AR coefficients same across regimes (simpler)
            switching_variance=True,  # variance differs by regime
            switching_trend=True,     # mean differs by regime
            exog=exog
        )
        # Fit with multiple random starts to avoid local optima
        self.results = self.model.fit(
            search_reps=20,
            em_iter=100
        )
        return self

    def get_regime_probs(self) -> np.ndarray:
        """
        Returns filtered regime probabilities for each round.
        Shape: (n_rounds, n_regimes)
        """
        return self.results.filtered_marginal_probabilities

    def predict_next_regime(self) -> dict:
        """
        Predict regime probabilities for the next round.
        Uses the transition matrix applied to the current filtered state.
        """
        current_probs = self.results.filtered_marginal_probabilities[-1]
        transition_matrix = self.results.regime_transition  # shape (n_regimes, n_regimes)
        next_probs = current_probs @ transition_matrix

        return {
            "regime_probs": next_probs,            # e.g. [0.85, 0.15]
            "current_regime": np.argmax(current_probs),
            "transition_matrix": transition_matrix,
            "regime_means": self.results.params[...]  # extract per-regime means
        }

    def get_regime_labels(self) -> np.ndarray:
        """Viterbi-decoded most likely regime sequence (for historical labeling)."""
        return self.results.smoothed_marginal_probabilities.argmax(axis=1)
```

### Key Decisions

- **Number of regimes**: Start with k=2. Compare BIC/AIC for k=2 vs k=3. Only add the collusive regime if BIC improves.
- **Exogenous variables**: Keep it minimal. vol_15m and total_addressable_mev are the highest signal. Adding too many inflates parameters.
- **Retraining frequency**: Refit the full model daily (or every N rounds). For live prediction, use the fitted transition matrix and filtered probabilities which update online.

### Output → Layer 2 and Layer 3

```python
regime_output = {
    "regime_probs": np.array([0.82, 0.18]),   # P(low-MEV), P(high-MEV)
    "current_regime": 0,                       # most likely current regime
    "regime_variance": {0: 0.0001, 1: 0.005}, # per-regime observation variance
    "regime_mean": {0: 0.003, 1: 0.025}       # per-regime mean bid
}
```

---

## Layer 2: Fair Value Tracking (Kalman Filter)

### Purpose

Maintain a smoothed estimate of the "true" express lane fair value by filtering noise from observed winning bids and second prices. Outputs a point estimate and uncertainty band.

### State-Space Formulation

**State equation** (how fair value evolves):
```
fair_value_t = fair_value_{t-1} + drift_t + η_t
η_t ~ N(0, Q_{S_t})

where Q_{S_t} is the process noise, conditioned on the current regime from Layer 1:
  - Low-MEV regime: Q_low = small (fair value changes slowly)
  - High-MEV regime: Q_high = large (fair value moves fast)
```

**Observation equation** (how we measure fair value):
```
[winning_bid_t  ]   [1]                     [ε₁_t]
[second_price_t ] = [1] × fair_value_t  +   [ε₂_t]
[addressable_mev] = [α]                     [ε₃_t]

ε₁ ~ N(bias_winner, R₁)    # winning bid overshoots fair value slightly
ε₂ ~ N(bias_runner, R₂)    # second price undershoots
ε₃ ~ N(0, R₃)              # addressable MEV is a scaled proxy
```

### Implementation

```python
# Library: pykalman (for EM learning) + custom regime-conditional logic
from pykalman import KalmanFilter
import numpy as np

class FairValueTracker:
    def __init__(self, regime_params: dict):
        """
        Args:
            regime_params: output from Layer 1 containing per-regime variances
        """
        self.regime_params = regime_params

        # State: [fair_value, drift]  (local linear trend model)
        # fair_value_t = fair_value_{t-1} + drift_{t-1} + η₁
        # drift_t = drift_{t-1} + η₂

        self.state_dim = 2
        self.obs_dim = 2  # winning_bid, second_price (add 3rd for MEV if desired)

        # Transition matrix (local linear trend)
        self.F = np.array([
            [1, 1],  # fair_value = fair_value + drift
            [0, 1]   # drift = drift (random walk)
        ])

        # Observation matrix
        # Both winning_bid and second_price observe fair_value (first state)
        self.H = np.array([
            [1, 0],  # winning_bid = fair_value + noise
            [1, 0]   # second_price = fair_value + noise
        ])

        # Initial state
        self.state_mean = np.array([0.003, 0.0])  # start near reserve
        self.state_cov = np.eye(2) * 0.01

        # Noise matrices (will be set per-regime)
        self.R = np.diag([0.001, 0.002])  # observation noise (winner less noisy than runner-up)

    def get_process_noise(self, regime_probs: np.ndarray) -> np.ndarray:
        """
        Blend process noise matrices across regimes weighted by probabilities.
        """
        Q_low = np.diag([1e-6, 1e-8])   # fair value barely moves in calm regime
        Q_high = np.diag([1e-3, 1e-5])  # fair value can jump in volatile regime

        Q = regime_probs[0] * Q_low + regime_probs[1] * Q_high
        return Q

    def update(self, observation: np.ndarray, regime_probs: np.ndarray) -> dict:
        """
        Single Kalman filter step.

        Args:
            observation: [winning_bid, second_price] for this round
            regime_probs: [P(low-MEV), P(high-MEV)] from Layer 1

        Returns:
            dict with fair_value, uncertainty, kalman_gain
        """
        Q = self.get_process_noise(regime_probs)

        # === Predict step ===
        predicted_mean = self.F @ self.state_mean
        predicted_cov = self.F @ self.state_cov @ self.F.T + Q

        # === Update step ===
        innovation = observation - self.H @ predicted_mean  # prediction error
        innovation_cov = self.H @ predicted_cov @ self.H.T + self.R  # S
        kalman_gain = predicted_cov @ self.H.T @ np.linalg.inv(innovation_cov)  # K

        self.state_mean = predicted_mean + kalman_gain @ innovation
        self.state_cov = (np.eye(self.state_dim) - kalman_gain @ self.H) @ predicted_cov

        return {
            "fair_value": self.state_mean[0],
            "drift": self.state_mean[1],
            "fair_value_var": self.state_cov[0, 0],  # uncertainty
            "kalman_gain": kalman_gain[0, 0],         # how much we trusted this observation
            "innovation": innovation[0]                # surprise factor
        }

    def predict_next(self, regime_probs: np.ndarray) -> dict:
        """Predict fair value for the NEXT round (before observing it)."""
        Q = self.get_process_noise(regime_probs)
        predicted_mean = self.F @ self.state_mean
        predicted_cov = self.F @ self.state_cov @ self.F.T + Q

        return {
            "predicted_fair_value": predicted_mean[0],
            "predicted_uncertainty": np.sqrt(predicted_cov[0, 0]),
            "prediction_interval_90": (
                predicted_mean[0] - 1.645 * np.sqrt(predicted_cov[0, 0]),
                predicted_mean[0] + 1.645 * np.sqrt(predicted_cov[0, 0])
            )
        }
```

### Key Decisions

- **Process noise (Q)**: This is the most important tuning parameter. Too small → filter is sluggish and misses real changes. Too large → filter is jittery and overfits to noise. Regime-conditioning from Layer 1 handles this adaptively.
- **Observation noise (R)**: Learn from data using EM (pykalman supports this). The ratio Q/R determines the Kalman gain — the filter's responsiveness.
- **Local linear trend vs random walk**: Start with random walk (state_dim=1). Add drift term only if winning bids show systematic trends (e.g., declining competition).
- **When bids are at reserve**: The filter will learn that observation noise is very small (all bids cluster), so it will trust observations highly. This is correct behavior — if everyone bids reserve, fair value IS near reserve.

### Output → Layer 3

```python
kalman_output = {
    "fair_value": 0.0042,          # smoothed fair value estimate
    "drift": -0.00001,             # trend direction
    "fair_value_var": 0.000003,    # uncertainty (variance)
    "kalman_gain": 0.35,           # filter responsiveness this round
    "innovation": 0.0015           # how surprising the last bid was
}
```

---

## Layer 3: Feature-Rich Prediction (LightGBM)

### Purpose

Combine regime probabilities (Layer 1), Kalman fair value (Layer 2), and all engineered features into a nonlinear prediction model. This is where the heavy feature engineering pays off — GBTs can capture interactions that linear models miss (e.g., "high volatility + low competition → bid stays low because no one competes despite opportunity").

### Feature Vector

```python
def build_features(round_data: RoundData,
                   regime_output: dict,
                   kalman_output: dict,
                   history: pd.DataFrame) -> dict:
    """
    Construct the full feature vector for LightGBM.

    Groups:
    1. Layer 1 outputs (regime)
    2. Layer 2 outputs (fair value)
    3. Market features (exogenous)
    4. Auction features (endogenous)
    5. Temporal features (engineered)
    """
    features = {}

    # --- Layer 1: Regime ---
    features["regime_prob_high_mev"] = regime_output["regime_probs"][1]
    features["current_regime"] = regime_output["current_regime"]

    # --- Layer 2: Kalman ---
    features["kalman_fair_value"] = kalman_output["fair_value"]
    features["kalman_uncertainty"] = kalman_output["fair_value_var"]
    features["kalman_gain"] = kalman_output["kalman_gain"]
    features["kalman_innovation"] = kalman_output["innovation"]
    features["kalman_drift"] = kalman_output["drift"]

    # --- Market (exogenous) ---
    features["vol_5m"] = round_data.vol_5m
    features["vol_15m"] = round_data.vol_15m
    features["vol_30m"] = round_data.vol_30m
    features["vol_60m"] = round_data.vol_60m
    features["cex_dex_spread"] = round_data.cex_dex_spread
    features["cex_dex_spread_abs"] = abs(round_data.cex_dex_spread)
    features["total_addressable_mev"] = round_data.total_addressable_mev
    features["eth_price"] = round_data.binance_eth_mid
    features["eth_return_1m"] = ...  # 1-minute log return
    features["eth_return_5m"] = ...  # 5-minute log return

    # --- Auction (endogenous) ---
    features["prev_winning_bid"] = history["winning_bid"].iloc[-1]
    features["prev_second_price"] = history["second_price"].iloc[-1]
    features["prev_bid_spread"] = features["prev_winning_bid"] - features["prev_second_price"]
    features["prev_num_bidders"] = history["num_bidders"].iloc[-1]
    features["prev_extraction_efficiency"] = history["extraction_efficiency"].iloc[-1]

    # Lagged competitor bids (15-min delay = ~15 rounds back)
    features["competitor_bid_max_lag15"] = history["all_bids"].iloc[-15]  # need to unpack
    features["competitor_bid_mean_lag15"] = ...

    # --- Rolling statistics ---
    for window in [5, 15, 30, 60]:
        w = history["winning_bid"].iloc[-window:]
        features[f"bid_mean_{window}r"] = w.mean()
        features[f"bid_std_{window}r"] = w.std()
        features[f"bid_max_{window}r"] = w.max()
        features[f"bid_min_{window}r"] = w.min()

        p = history["total_addressable_mev"].iloc[-window:]
        features[f"mev_mean_{window}r"] = p.mean()
        features[f"mev_std_{window}r"] = p.std()

    # Momentum
    features["bid_momentum_10"] = (
        features["prev_winning_bid"] - history["winning_bid"].iloc[-10:].mean()
    )

    # --- Temporal ---
    features["hour"] = round_data.timestamp.hour
    features["day_of_week"] = round_data.timestamp.weekday()
    features["is_us_market_hours"] = 13 <= round_data.timestamp.hour <= 21  # UTC
    features["is_asia_market_hours"] = 0 <= round_data.timestamp.hour <= 8  # UTC

    return features
```

### Model Training

```python
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit

class BidPredictor:
    def __init__(self):
        self.model_point = None       # point prediction
        self.model_quantile_lo = None # 5th percentile
        self.model_quantile_hi = None # 95th percentile

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Train with walk-forward validation.

        Args:
            X: feature matrix (n_rounds × n_features)
            y: target (winning_bid for next round)
        """
        # Point prediction (MAE is more robust than MSE for bid data with outliers)
        params_point = {
            "objective": "regression_l1",  # MAE
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 20,       # regularize given small data
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1
        }

        # Quantile predictions for prediction intervals
        params_q05 = {**params_point, "objective": "quantile", "alpha": 0.05}
        params_q95 = {**params_point, "objective": "quantile", "alpha": 0.95}

        # Walk-forward cross-validation
        # Purge gap: skip 15 rounds between train and test to avoid leakage
        # from lagged competitor bids
        tscv = TimeSeriesSplit(n_splits=5, gap=15)

        # Train final models on all data
        train_data = lgb.Dataset(X, label=y)
        self.model_point = lgb.train(params_point, train_data, num_boost_round=500)
        self.model_quantile_lo = lgb.train(params_q05, train_data, num_boost_round=500)
        self.model_quantile_hi = lgb.train(params_q95, train_data, num_boost_round=500)

    def predict(self, X: pd.DataFrame) -> dict:
        """
        Predict next round's winning bid with intervals.
        """
        point = self.model_point.predict(X)[0]
        q05 = self.model_quantile_lo.predict(X)[0]
        q95 = self.model_quantile_hi.predict(X)[0]

        return {
            "prediction": max(point, 0),  # bids can't be negative
            "interval_90": (max(q05, 0), max(q95, 0)),
            "interval_width": q95 - q05
        }

    def explain(self, X: pd.DataFrame) -> dict:
        """SHAP-based feature importance for this prediction."""
        import shap
        explainer = shap.TreeExplainer(self.model_point)
        shap_values = explainer.shap_values(X)

        feature_importance = dict(zip(X.columns, shap_values[0]))
        return dict(sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True))
```

### Key Decisions

- **Target variable**: Predict the NEXT round's winning bid. Shift y by 1 round.
- **Loss function**: Use MAE (L1) not MSE. Bid data will have fat tails from occasional high-MEV rounds, and MSE would overweight these outliers.
- **Regularization**: With limited training data (months of 60-second rounds = ~44k rounds/month), aggressive regularization is needed. min_child_samples=20, feature_fraction=0.8, early stopping.
- **Retraining**: Retrain daily with expanding window. Monitor feature importance drift via SHAP — if top features change significantly, investigate.

### Output → Layer 4

```python
lgbm_output = {
    "prediction": 0.0048,
    "interval_90": (0.0012, 0.0095),
    "interval_width": 0.0083,
    "top_features": {
        "kalman_fair_value": 0.0015,
        "vol_15m": 0.0008,
        "total_addressable_mev": 0.0006
    }
}
```

---

## Layer 4: Online Adaptation (Ensemble)

### Purpose

Blend predictions from multiple sources with adaptive weights that shift based on recent accuracy. This handles non-stationarity — if the GBM model degrades after a market regime change, the ensemble automatically downweights it in favor of simpler methods that adapt faster.

### Components to Ensemble

1. **LightGBM prediction** (Layer 3)
2. **Kalman fair value** (Layer 2)
3. **EMA baseline**: exponential moving average of recent winning bids
4. **Previous round**: naive baseline (winning_bid_{t-1})

### Implementation

```python
class OnlineEnsemble:
    """
    Multiplicative weights ensemble over base predictors.
    Weights adapt based on recent prediction accuracy.
    """

    def __init__(self, n_predictors=4, learning_rate=0.1, lookback=30):
        self.n = n_predictors
        self.lr = learning_rate
        self.lookback = lookback

        # Equal initial weights
        self.weights = np.ones(n_predictors) / n_predictors

        # Track recent losses per predictor
        self.loss_history = {i: [] for i in range(n_predictors)}

        # EMA state
        self.ema_value = None
        self.ema_alpha = 0.1  # smoothing factor

    def update_ema(self, winning_bid: float):
        """Update EMA baseline."""
        if self.ema_value is None:
            self.ema_value = winning_bid
        else:
            self.ema_value = self.ema_alpha * winning_bid + (1 - self.ema_alpha) * self.ema_value

    def predict(self,
                lgbm_pred: float,
                kalman_pred: float,
                prev_bid: float) -> dict:
        """
        Produce weighted ensemble prediction.

        Args:
            lgbm_pred: Layer 3 point prediction
            kalman_pred: Layer 2 fair value
            prev_bid: previous round's winning bid
        """
        base_predictions = np.array([
            lgbm_pred,
            kalman_pred,
            self.ema_value if self.ema_value else prev_bid,
            prev_bid
        ])

        # Weighted combination
        ensemble_pred = np.dot(self.weights, base_predictions)

        return {
            "final_prediction": max(ensemble_pred, 0),
            "component_predictions": {
                "lgbm": lgbm_pred,
                "kalman": kalman_pred,
                "ema": self.ema_value,
                "prev_bid": prev_bid
            },
            "weights": {
                "lgbm": self.weights[0],
                "kalman": self.weights[1],
                "ema": self.weights[2],
                "prev_bid": self.weights[3]
            }
        }

    def observe(self, actual_winning_bid: float, predictions: np.ndarray):
        """
        After observing the actual outcome, update weights.
        Uses multiplicative weights update (Hedge algorithm).

        Args:
            actual_winning_bid: what actually happened
            predictions: array of [lgbm, kalman, ema, prev_bid] predictions
        """
        # Absolute error per predictor
        losses = np.abs(predictions - actual_winning_bid)

        # Track history
        for i in range(self.n):
            self.loss_history[i].append(losses[i])
            if len(self.loss_history[i]) > self.lookback:
                self.loss_history[i].pop(0)

        # Multiplicative weights update
        # Lower loss → higher weight
        self.weights *= np.exp(-self.lr * losses)
        self.weights /= self.weights.sum()  # normalize

        # Update EMA
        self.update_ema(actual_winning_bid)
```

---

## Orchestrator: Putting It All Together

```python
class TimeboostPredictor:
    """
    Main orchestrator that runs all four layers in sequence.
    """

    def __init__(self):
        self.regime_detector = RegimeDetector(n_regimes=2)
        self.fair_value_tracker = FairValueTracker(regime_params={})
        self.bid_predictor = BidPredictor()
        self.ensemble = OnlineEnsemble()

        self.history = []  # rolling buffer of RoundData
        self.is_fitted = False

    def fit(self, historical_data: pd.DataFrame):
        """
        Batch training on historical data.
        Call once at startup, then retrain periodically (e.g., daily).
        """
        # Layer 1: Fit regime model
        self.regime_detector.fit(
            winning_bids=historical_data["winning_bid"],
            exog=historical_data[["vol_15m", "cex_dex_spread", "total_addressable_mev"]]
        )

        # Layer 2: Run Kalman filter over history to initialize state
        regime_probs = self.regime_detector.get_regime_probs()
        for t in range(len(historical_data)):
            obs = np.array([
                historical_data["winning_bid"].iloc[t],
                historical_data["second_price"].iloc[t]
            ])
            self.fair_value_tracker.update(obs, regime_probs[t])

        # Layer 3: Build features and train LightGBM
        features_list = []
        targets = []

        # We need at least 60 rounds of history for rolling features
        for t in range(60, len(historical_data) - 1):
            round_data = historical_data.iloc[t]
            regime_out = {"regime_probs": regime_probs[t], "current_regime": regime_probs[t].argmax()}
            # Reconstruct kalman output (simplified — in production, store these during the loop)
            kalman_out = {"fair_value": 0, "fair_value_var": 0, "kalman_gain": 0,
                         "innovation": 0, "drift": 0}

            features = build_features(round_data, regime_out, kalman_out,
                                     historical_data.iloc[:t+1])
            features_list.append(features)
            targets.append(historical_data["winning_bid"].iloc[t + 1])  # predict NEXT round

        X = pd.DataFrame(features_list)
        y = pd.Series(targets)
        self.bid_predictor.fit(X, y)

        self.is_fitted = True

    def predict_next_round(self, current_round: RoundData) -> dict:
        """
        Live prediction for the next round.
        Call this after each round completes and new data arrives.
        """
        # Layer 1: Get current regime
        regime_output = self.regime_detector.predict_next_regime()

        # Layer 2: Update Kalman with new observation, then predict
        kalman_update = self.fair_value_tracker.update(
            observation=np.array([current_round.winning_bid, current_round.second_price]),
            regime_probs=regime_output["regime_probs"]
        )
        kalman_prediction = self.fair_value_tracker.predict_next(regime_output["regime_probs"])

        # Layer 3: Build features and predict
        features = build_features(
            current_round, regime_output, kalman_update,
            pd.DataFrame(self.history[-60:])
        )
        lgbm_output = self.bid_predictor.predict(pd.DataFrame([features]))

        # Layer 4: Ensemble
        ensemble_output = self.ensemble.predict(
            lgbm_pred=lgbm_output["prediction"],
            kalman_pred=kalman_prediction["predicted_fair_value"],
            prev_bid=current_round.winning_bid
        )

        # Update ensemble with this round's actual result
        # (compare what we predicted LAST round vs what actually happened)
        if len(self.history) > 0:
            last_predictions = np.array([
                self._last_lgbm_pred,
                self._last_kalman_pred,
                self._last_ema_pred,
                self._last_prev_bid
            ])
            self.ensemble.observe(current_round.winning_bid, last_predictions)

        # Store for next round's ensemble update
        self._last_lgbm_pred = lgbm_output["prediction"]
        self._last_kalman_pred = kalman_prediction["predicted_fair_value"]
        self._last_ema_pred = self.ensemble.ema_value
        self._last_prev_bid = current_round.winning_bid

        # Store round
        self.history.append(current_round)

        return {
            "prediction": ensemble_output["final_prediction"],
            "prediction_interval": lgbm_output["interval_90"],
            "regime": {
                "current": regime_output["current_regime"],
                "probs": regime_output["regime_probs"].tolist()
            },
            "fair_value": {
                "estimate": kalman_prediction["predicted_fair_value"],
                "uncertainty": kalman_prediction["predicted_uncertainty"]
            },
            "ensemble_weights": ensemble_output["weights"],
            "feature_importance": self.bid_predictor.explain(pd.DataFrame([features]))
        }
```

---

## Evaluation Framework

### Metrics

```python
class Evaluator:
    """Walk-forward evaluation with purged gaps."""

    @staticmethod
    def evaluate(predictions: list[dict], actuals: list[float]) -> dict:
        preds = np.array([p["prediction"] for p in predictions])
        actual = np.array(actuals)

        # Point prediction metrics
        mae = np.mean(np.abs(preds - actual))
        rmse = np.sqrt(np.mean((preds - actual) ** 2))

        # Relative to naive baseline (previous round)
        naive_preds = np.roll(actual, 1)[1:]
        naive_mae = np.mean(np.abs(naive_preds - actual[1:]))
        mase = mae / naive_mae  # < 1.0 means better than naive

        # Directional accuracy (did we predict the direction of change?)
        actual_direction = np.sign(np.diff(actual))
        pred_direction = np.sign(preds[1:] - actual[:-1])
        directional_accuracy = np.mean(actual_direction == pred_direction)

        # Prediction interval coverage
        intervals = [p["prediction_interval"] for p in predictions]
        coverage = np.mean([
            lo <= a <= hi for (lo, hi), a in zip(intervals, actual)
        ])
        avg_width = np.mean([hi - lo for lo, hi in intervals])

        return {
            "mae": mae,
            "rmse": rmse,
            "mase": mase,  # < 1.0 = better than naive
            "directional_accuracy": directional_accuracy,
            "interval_coverage_90": coverage,  # target: 0.90
            "interval_avg_width": avg_width     # narrower is better
        }
```

### Walk-Forward Protocol

```
|------- train -------|--gap--|-- test --|
|------- train --------------|--gap--|-- test --|
|------- train ----------------------|--gap--|-- test --|

gap = 15 rounds (to purge lagged competitor bid leakage)
test = 60 rounds (1 hour of prediction)
expanding window: each fold adds more training data
```

### Baselines to Beat

1. **Previous round** (naive): predict winning_bid_{t+1} = winning_bid_t
2. **EMA-10**: exponential moving average with span=10
3. **Reserve price**: always predict the minimum reserve
4. **Layer 1 only**: regime-conditioned mean (no Kalman, no GBM)
5. **Layer 2 only**: Kalman fair value prediction (no GBM features)

If the full system can't beat the EMA baseline on MASE, the added complexity isn't justified.

---

## Implementation Roadmap

### Phase 1: Data Pipeline (Week 1)

- Define RoundData schema and storage (ClickHouse or Parquet)
- Ingest Timeboost auction results from on-chain data
- Connect Binance websocket feed for real-time market data
- Compute total addressable MEV per round from Brontes pipeline
- Build feature engineering functions with unit tests

### Phase 2: Layer 1 + Layer 2 (Week 2)

- Implement RegimeDetector with statsmodels MarkovAutoregression
- Validate regime labels against known volatile periods
- Implement FairValueTracker with pykalman
- Tune Q/R noise parameters via EM on historical data
- Verify Kalman output is smoother than raw bids

### Phase 3: Layer 3 (Week 3)

- Build full feature vector (build_features function)
- Train LightGBM with walk-forward validation
- Implement quantile regression for prediction intervals
- Run SHAP analysis — verify top features make domain sense
- Compare against baselines on MASE metric

### Phase 4: Layer 4 + Integration (Week 4)

- Implement OnlineEnsemble with multiplicative weights
- Build TimeboostPredictor orchestrator
- End-to-end backtest on 3+ months of historical data
- Run evaluation framework, report all metrics
- Identify failure modes (when does the model break?)

### Phase 5: Deployment (Week 5+)

- Real-time prediction loop integrated with bidding system
- Monitoring dashboard: regime probabilities, fair value tracking, ensemble weights
- Alerting on regime transitions and large prediction errors
- Daily model retraining pipeline
- A/B test: prediction-based bidding vs. current strategy

---

## Python Dependencies

```
# Core
numpy
pandas
scipy

# Layer 1: Regime Detection
statsmodels>=0.14.0    # MarkovAutoregression

# Layer 2: Kalman Filter
pykalman               # EM-based Kalman filter
filterpy               # alternative, includes UKF

# Layer 3: Gradient Boosted Trees
lightgbm>=4.0
scikit-learn           # TimeSeriesSplit, metrics
shap                   # feature importance

# Evaluation
matplotlib
seaborn

# Data / Infra
clickhouse-connect     # if using ClickHouse
pyarrow                # Parquet I/O
websockets             # Binance feed
```
