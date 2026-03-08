"""Layer 2: Fair Value Tracking via Kalman Filter.

Maintains a smoothed estimate of the express lane fair value by filtering
noise from winning bids and second prices, conditioned on regime
probabilities from Layer 1 (regime.py).  Outputs fair_value, drift,
uncertainty, and innovation as features for Layer 3 (LightGBM).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

logger = logging.getLogger(__name__)

# State-space dimensions
_STATE_DIM = 2
_OBS_DIM = 2

# Default noise matrices (from plan)
_Q_LOW_DEFAULT = np.diag([1e-6, 1e-8])
_Q_HIGH_DEFAULT = np.diag([1e-3, 1e-5])
_R_DEFAULT = np.diag([0.001, 0.002])


@dataclass
class FairValueOutput:
    """Single-step output from the fair value tracker."""

    fair_value: float  # smoothed estimate (state[0])
    drift: float  # trend component (state[1])
    fair_value_var: float  # posterior variance P[0,0]
    kalman_gain: np.ndarray  # shape (2, 2)
    innovation: np.ndarray  # shape (2,) — prediction residuals
    prediction_interval: tuple[float, float]  # (lower, upper) at confidence level


class FairValueTracker:
    """Kalman filter for fair value estimation with regime-conditional noise.

    State-space model (local linear trend):
        state  = [fair_value, drift]
        F      = [[1, 1], [0, 1]]
        H      = [[1, 0], [1, 0]]   (both obs measure fair_value)
        Q      = regime_probs[0]*Q_low + regime_probs[1]*Q_high
        R      = diag([R1, R2])      (winner less noisy than second price)
    """

    def __init__(
        self,
        *,
        q_low: np.ndarray | None = None,
        q_high: np.ndarray | None = None,
        r: np.ndarray | None = None,
        initial_mean: np.ndarray | None = None,
        initial_cov: np.ndarray | None = None,
        confidence: float = 0.90,
    ) -> None:
        self._q_low = np.array(q_low) if q_low is not None else _Q_LOW_DEFAULT.copy()
        self._q_high = np.array(q_high) if q_high is not None else _Q_HIGH_DEFAULT.copy()
        self._r = np.array(r) if r is not None else _R_DEFAULT.copy()
        self._initial_mean = (
            np.array(initial_mean) if initial_mean is not None else None
        )
        self._initial_cov = (
            np.array(initial_cov) if initial_cov is not None else None
        )
        self._confidence = confidence
        self._z = float(norm.ppf(0.5 + confidence / 2))

        # System matrices
        self._F = np.array([[1.0, 1.0], [0.0, 1.0]])
        self._H = np.array([[1.0, 0.0], [1.0, 0.0]])

        # Mutable state
        self._mean: np.ndarray | None = None
        self._cov: np.ndarray | None = None
        self._initialized: bool = False
        self._n_updates: int = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def state_mean(self) -> np.ndarray:
        if not self._initialized:
            raise RuntimeError("FairValueTracker not initialized — call update() first")
        assert self._mean is not None
        return self._mean.copy()

    @property
    def state_cov(self) -> np.ndarray:
        if not self._initialized:
            raise RuntimeError("FairValueTracker not initialized — call update() first")
        assert self._cov is not None
        return self._cov.copy()

    @property
    def n_updates(self) -> int:
        return self._n_updates

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def update(
        self, observation: np.ndarray, regime_probs: np.ndarray
    ) -> FairValueOutput:
        """Single predict+update step.  Auto-initializes on first call."""
        observation = np.asarray(observation, dtype=float)
        regime_probs = np.asarray(regime_probs, dtype=float)

        if not self._initialized:
            self._auto_init(observation)

        assert self._mean is not None and self._cov is not None

        Q = self._blend_process_noise(regime_probs)

        # --- Predict ---
        x_pred = self._F @ self._mean
        P_pred = self._F @ self._cov @ self._F.T + Q

        # --- Update ---
        innovation = observation - self._H @ x_pred
        S = self._H @ P_pred @ self._H.T + self._r
        K = P_pred @ self._H.T @ np.linalg.inv(S)

        self._mean = x_pred + K @ innovation

        # Joseph form for numerical stability
        IKH = np.eye(_STATE_DIM) - K @ self._H
        self._cov = IKH @ P_pred @ IKH.T + K @ self._r @ K.T
        # Symmetry enforcement
        self._cov = (self._cov + self._cov.T) / 2

        self._n_updates += 1

        return self._make_output(K, innovation)

    def predict_next(self, regime_probs: np.ndarray) -> FairValueOutput:
        """Predict-only step (no state mutation).  Raises if uninitialized."""
        if not self._initialized:
            raise RuntimeError(
                "FairValueTracker not initialized — call update() first"
            )
        assert self._mean is not None and self._cov is not None

        regime_probs = np.asarray(regime_probs, dtype=float)
        Q = self._blend_process_noise(regime_probs)

        x_pred = self._F @ self._mean
        P_pred = self._F @ self._cov @ self._F.T + Q

        fv = float(x_pred[0])
        fv_var = float(P_pred[0, 0])
        half = self._z * np.sqrt(fv_var)

        return FairValueOutput(
            fair_value=fv,
            drift=float(x_pred[1]),
            fair_value_var=fv_var,
            kalman_gain=np.zeros((_STATE_DIM, _OBS_DIM)),
            innovation=np.zeros(_OBS_DIM),
            prediction_interval=(fv - half, fv + half),
        )

    def filter_batch(
        self,
        observations: np.ndarray,
        regime_probs_seq: np.ndarray,
    ) -> list[FairValueOutput]:
        """Reset and run update() over a sequence of observations.

        Args:
            observations: shape (n, 2)
            regime_probs_seq: shape (n, 2) or (n, k) with k >= 2
        """
        observations = np.asarray(observations, dtype=float)
        regime_probs_seq = np.asarray(regime_probs_seq, dtype=float)

        if observations.ndim != 2 or observations.shape[1] != _OBS_DIM:
            raise ValueError(
                f"observations must have shape (n, {_OBS_DIM}), "
                f"got {observations.shape}"
            )
        if regime_probs_seq.ndim != 2:
            raise ValueError(
                f"regime_probs_seq must be 2-d, got shape {regime_probs_seq.shape}"
            )
        if observations.shape[0] != regime_probs_seq.shape[0]:
            raise ValueError(
                f"Length mismatch: observations has {observations.shape[0]} rows, "
                f"regime_probs_seq has {regime_probs_seq.shape[0]} rows"
            )

        self.reset()
        return [
            self.update(observations[i], regime_probs_seq[i])
            for i in range(len(observations))
        ]

    def reset(self) -> None:
        """Clear state, preserving configuration."""
        self._mean = None
        self._cov = None
        self._initialized = False
        self._n_updates = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _blend_process_noise(self, regime_probs: np.ndarray) -> np.ndarray:
        """Blend Q_low and Q_high using regime probabilities."""
        regime_probs = np.asarray(regime_probs, dtype=float)

        if len(regime_probs) > 2:
            logger.warning(
                "regime_probs has %d elements — using first two", len(regime_probs)
            )
            regime_probs = regime_probs[:2]

        if np.any(np.isnan(regime_probs)):
            logger.warning("NaN regime probabilities — falling back to uniform blend")
            regime_probs = np.array([0.5, 0.5])

        return float(regime_probs[0]) * self._q_low + float(regime_probs[1]) * self._q_high

    def _auto_init(self, observation: np.ndarray) -> None:
        """Initialize state from first observation."""
        if self._initial_mean is not None:
            self._mean = self._initial_mean.copy()
        else:
            self._mean = np.array([float(observation.mean()), 0.0])

        if self._initial_cov is not None:
            self._cov = self._initial_cov.copy()
        else:
            self._cov = np.eye(_STATE_DIM) * 1.0

        self._initialized = True

    def _make_output(
        self, K: np.ndarray, innovation: np.ndarray
    ) -> FairValueOutput:
        """Build FairValueOutput from current state."""
        assert self._mean is not None and self._cov is not None
        fv = float(self._mean[0])
        fv_var = float(self._cov[0, 0])
        half = self._z * np.sqrt(fv_var)
        return FairValueOutput(
            fair_value=fv,
            drift=float(self._mean[1]),
            fair_value_var=fv_var,
            kalman_gain=K.copy(),
            innovation=innovation.copy(),
            prediction_interval=(fv - half, fv + half),
        )
