"""Layer 1: Regime Detection via Markov-Switching Autoregression.

Classifies each round into a latent regime (low-MEV or high-MEV) based on
winning bid dynamics and exogenous market variables.  Outputs filtered regime
probabilities and transition matrix for downstream layers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

logger = logging.getLogger(__name__)

# Regime indices (assigned post-hoc by sorting on regime means)
LOW_MEV = 0
HIGH_MEV = 1


@dataclass
class RegimeOutput:
    """Per-round output from the regime detector."""

    regime_probs: np.ndarray  # shape (n_regimes,) — filtered probabilities
    current_regime: int  # argmax of regime_probs
    regime_means: np.ndarray  # per-regime intercept (μ_k)
    regime_variances: np.ndarray  # per-regime observation variance (σ²_k)
    transition_matrix: np.ndarray  # shape (n_regimes, n_regimes)


class RegimeDetector:
    """Two-regime Markov-Switching AR(1) model with exogenous variables.

    The model:
        winning_bid_t = μ_{S_t} + φ · winning_bid_{t-1}
                        + β_{S_t} · X_t + ε_t

    where S_t ∈ {LOW_MEV, HIGH_MEV}, variance σ² switches by regime,
    and X_t = [vol_15m, cex_dex_spread, total_addressable_mev].

    After fitting, regimes are relabelled so that LOW_MEV has the smaller
    intercept μ.
    """

    EXOG_COLS = ["vol_15m", "cex_dex_spread", "total_addressable_mev"]

    def __init__(
        self,
        n_regimes: int = 2,
        ar_order: int = 1,
        search_reps: int = 25,
        em_iter: int = 200,
        maxiter: int = 500,
    ) -> None:
        self.n_regimes = n_regimes
        self.ar_order = ar_order
        self.search_reps = search_reps
        self.em_iter = em_iter
        self.maxiter = maxiter

        self._model: MarkovAutoregression | None = None
        # statsmodels stubs are inaccurate — use Any for the results wrapper.
        self._results: Any = None
        self._regime_map: np.ndarray | None = None  # permutation to canonical order

    # ------------------------------------------------------------------
    # Internal accessor — narrows Optional for the type checker
    # ------------------------------------------------------------------

    @property
    def _res(self) -> Any:
        """Return fitted results or raise if not yet fitted."""
        if self._results is None:
            raise RuntimeError("RegimeDetector has not been fitted — call .fit() first")
        return self._results

    @property
    def _rmap(self) -> np.ndarray:
        """Return regime map or raise if not yet fitted."""
        if self._regime_map is None:
            raise RuntimeError("RegimeDetector has not been fitted — call .fit() first")
        return self._regime_map

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> RegimeDetector:
        """Fit the MS-AR model.

        Args:
            df: DataFrame with columns ``winning_bid`` + ``EXOG_COLS``,
                indexed chronologically (one row per round).
        """
        endog = df["winning_bid"]
        exog = df[self.EXOG_COLS]

        self._model = MarkovAutoregression(
            endog=endog,
            k_regimes=self.n_regimes,
            order=self.ar_order,
            switching_ar=False,
            switching_variance=True,
            switching_trend=True,
            exog=exog,
        )
        self._results = self._model.fit(
            search_reps=self.search_reps,
            em_iter=self.em_iter,
            maxiter=self.maxiter,
        )

        # Canonical ordering: regime 0 = lower intercept (low-MEV)
        raw_means = self._extract_regime_means()
        self._regime_map = np.argsort(raw_means)

        logger.info(
            "RegimeDetector fit — regimes: %s, AIC=%.2f, BIC=%.2f",
            dict(enumerate(raw_means[self._regime_map])),
            self._res.aic,
            self._res.bic,
        )
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def filter(self) -> np.ndarray:
        """Filtered regime probabilities for all training rounds.

        Returns:
            ndarray of shape (n_rounds, n_regimes) with columns in
            canonical order (col 0 = LOW_MEV, col 1 = HIGH_MEV).
        """
        # DataFrame (n_rounds, n_regimes) — reorder columns to canonical order
        raw: np.ndarray = self._res.filtered_marginal_probabilities.values
        return raw[:, self._rmap]

    def smooth(self) -> np.ndarray:
        """Smoothed regime probabilities (uses full sample, not causal).

        Same shape and ordering as :meth:`filter`.
        """
        raw: np.ndarray = self._res.smoothed_marginal_probabilities.values
        return raw[:, self._rmap]

    def viterbi(self) -> np.ndarray:
        """Most-likely regime sequence via Viterbi decoding.

        Returns:
            1-d int array of regime labels in canonical order.
        """
        raw_labels: np.ndarray = self.smooth().argmax(axis=1)
        return raw_labels

    def predict_next(self) -> RegimeOutput:
        """Predict regime probabilities for the next (unobserved) round.

        Applies the transition matrix to the last filtered state.
        Falls back to uniform probabilities if the filter produced NaNs.
        """
        filtered = self.filter()
        current_probs: np.ndarray = filtered[-1]  # already in canonical order

        # Fall back to uniform if filter hasn't stabilised
        if np.any(np.isnan(current_probs)):
            logger.warning("Filtered probabilities contain NaN — using uniform prior")
            current_probs = np.ones(self.n_regimes) / self.n_regimes

        tm = self.transition_matrix()
        next_probs: np.ndarray = current_probs @ tm

        return RegimeOutput(
            regime_probs=next_probs,
            current_regime=int(np.argmax(next_probs)),
            regime_means=self.regime_means(),
            regime_variances=self.regime_variances(),
            transition_matrix=tm,
        )

    # ------------------------------------------------------------------
    # Parameter accessors (all in canonical order)
    # ------------------------------------------------------------------

    def transition_matrix(self) -> np.ndarray:
        """Regime transition matrix P where P[i,j] = P(S_{t+1}=j | S_t=i).

        Rows and columns in canonical order.
        """
        # statsmodels stores shape (k_regimes, k_regimes, 1) where
        # raw[i, j, 0] = P(S_t=i | S_{t-1}=j), i.e. columns sum to 1.
        # We want rows to sum to 1: P[i,j] = P(S_{t+1}=j | S_t=i).
        raw: np.ndarray = self._res.regime_transition[:, :, -1]  # (k, k)
        p = raw.T  # now rows sum to 1
        rmap = self._rmap
        return p[np.ix_(rmap, rmap)]

    def regime_means(self) -> np.ndarray:
        """Per-regime intercepts μ_k in canonical order."""
        return self._extract_regime_means()[self._rmap]

    def regime_variances(self) -> np.ndarray:
        """Per-regime observation variances σ²_k in canonical order."""
        return self._extract_regime_variances()[self._rmap]

    @property
    def aic(self) -> float:
        return float(self._res.aic)

    @property
    def bic(self) -> float:
        return float(self._res.bic)

    def summary(self) -> str:
        """Statsmodels summary table."""
        return str(self._res.summary())

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _extract_regime_means(self) -> np.ndarray:
        """Extract raw (un-reordered) per-regime intercepts from params."""
        params = self._res.params
        # For MarkovAutoregression with switching_trend=True the first
        # k_regimes params are the regime intercepts (const[0], const[1], …).
        return np.array([params[f"const[{k}]"] for k in range(self.n_regimes)])

    def _extract_regime_variances(self) -> np.ndarray:
        """Extract raw per-regime variances from params."""
        params = self._res.params
        return np.array([params[f"sigma2[{k}]"] for k in range(self.n_regimes)])
