"""Shared feature engineering pipeline for Timeboost bid prediction.

Extracts the 62-feature computation from ``bid_predictor.py`` into a
reusable module.  Any model can call ``build_feature_matrix()`` to get
a ``(X, y)`` tuple ready for training or evaluation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from kalman import FairValueOutput, FairValueTracker
    from regime import RegimeDetector

from feature import RoundData

# ---------------------------------------------------------------------------
# Feature ordering constant — 62 features, must stay in sync with all models.
# ---------------------------------------------------------------------------

FEATURE_NAMES: list[str] = [
    # Regime (2)
    "regime_prob_high_mev",
    "current_regime",
    # Kalman (5)
    "kalman_fair_value",
    "kalman_uncertainty",
    "kalman_gain",
    "kalman_innovation",
    "kalman_drift",
    # Market (19)
    "vol_5m",
    "vol_15m",
    "vol_30m",
    "vol_60m",
    "cex_dex_spread",
    "cex_dex_spread_abs",
    "cex_dex_spread_avg",
    "cex_dex_spread_median",
    "cex_dex_spread_avg_15r",
    "cex_dex_spread_median_15r",
    "cex_dex_spread_avg_30r",
    "cex_dex_spread_median_30r",
    "cex_dex_spread_avg_60r",
    "cex_dex_spread_median_60r",
    "total_addressable_mev",
    "triangular_arb_profit",
    "eth_price",
    "eth_return_1m",
    "eth_return_5m",
    # Auction (7)
    "prev_winning_bid",
    "prev_second_price",
    "prev_bid_spread",
    "prev_num_bidders",
    "prev_extraction_efficiency",
    "competitor_bid_max_lag15",
    "competitor_bid_mean_lag15",
    # Rolling (24)
    "bid_mean_5r",
    "bid_std_5r",
    "bid_max_5r",
    "bid_min_5r",
    "bid_mean_15r",
    "bid_std_15r",
    "bid_max_15r",
    "bid_min_15r",
    "bid_mean_30r",
    "bid_std_30r",
    "bid_max_30r",
    "bid_min_30r",
    "bid_mean_60r",
    "bid_std_60r",
    "bid_max_60r",
    "bid_min_60r",
    "mev_mean_5r",
    "mev_std_5r",
    "mev_mean_15r",
    "mev_std_15r",
    "mev_mean_30r",
    "mev_std_30r",
    "mev_mean_60r",
    "mev_std_60r",
    # Momentum (1)
    "bid_momentum_10",
    # Temporal (4)
    "hour",
    "day_of_week",
    "is_us_market_hours",
    "is_asia_market_hours",
]

assert len(FEATURE_NAMES) == 62

# Names of feature groups that depend on optional components
_REGIME_FEATURES = {"regime_prob_high_mev", "current_regime"}
_KALMAN_FEATURES = {
    "kalman_fair_value",
    "kalman_uncertainty",
    "kalman_gain",
    "kalman_innovation",
    "kalman_drift",
}


# ---------------------------------------------------------------------------
# Per-round feature builder (private)
# ---------------------------------------------------------------------------


def _build_features_for_round(
    rounds: list[RoundData],
    idx: int,
    regime_probs: np.ndarray | None,
    kalman_output: FairValueOutput | None,
) -> dict[str, float]:
    """Build the 62-feature dict for round ``idx``.

    When *regime_probs* or *kalman_output* are ``None`` the corresponding
    feature columns are set to ``NaN``.
    """
    r = rounds[idx]
    f: dict[str, float] = {}
    nan = float("nan")

    # --- Regime (2) ---
    if regime_probs is not None:
        f["regime_prob_high_mev"] = float(regime_probs[1])
        f["current_regime"] = float(int(np.argmax(regime_probs)))
    else:
        f["regime_prob_high_mev"] = nan
        f["current_regime"] = nan

    # --- Kalman (5) ---
    if kalman_output is not None:
        f["kalman_fair_value"] = kalman_output.fair_value
        f["kalman_uncertainty"] = kalman_output.fair_value_var
        f["kalman_gain"] = float(kalman_output.kalman_gain[0, 0])
        f["kalman_innovation"] = float(kalman_output.innovation[0])
        f["kalman_drift"] = kalman_output.drift
    else:
        f["kalman_fair_value"] = nan
        f["kalman_uncertainty"] = nan
        f["kalman_gain"] = nan
        f["kalman_innovation"] = nan
        f["kalman_drift"] = nan

    # --- Market (19) ---
    f["vol_5m"] = r.vol_5m
    f["vol_15m"] = r.vol_15m
    f["vol_30m"] = r.vol_30m
    f["vol_60m"] = r.vol_60m
    f["cex_dex_spread"] = r.cex_dex_spread
    f["cex_dex_spread_abs"] = abs(r.cex_dex_spread)

    f["cex_dex_spread_avg"] = r.cex_dex_spread_avg
    f["cex_dex_spread_median"] = r.cex_dex_spread_median
    for window in [15, 30, 60]:
        start = max(0, idx - window + 1)
        avgs = np.array([rounds[j].cex_dex_spread_avg for j in range(start, idx + 1)])
        meds = np.array(
            [rounds[j].cex_dex_spread_median for j in range(start, idx + 1)]
        )
        f[f"cex_dex_spread_avg_{window}r"] = float(np.mean(avgs))
        f[f"cex_dex_spread_median_{window}r"] = float(np.median(meds))

    f["total_addressable_mev"] = r.total_addressable_mev
    f["triangular_arb_profit"] = r.triangular_arb_profit
    f["eth_price"] = r.binance_eth_mid

    if idx >= 1 and rounds[idx - 1].binance_eth_mid > 0:
        f["eth_return_1m"] = (
            (r.binance_eth_mid - rounds[idx - 1].binance_eth_mid)
            / rounds[idx - 1].binance_eth_mid
        )
    else:
        f["eth_return_1m"] = nan

    if idx >= 5 and rounds[idx - 5].binance_eth_mid > 0:
        f["eth_return_5m"] = (
            (r.binance_eth_mid - rounds[idx - 5].binance_eth_mid)
            / rounds[idx - 5].binance_eth_mid
        )
    else:
        f["eth_return_5m"] = nan

    # --- Auction (7) ---
    if idx >= 1:
        prev = rounds[idx - 1]
        f["prev_winning_bid"] = prev.winning_bid
        f["prev_second_price"] = prev.second_price
        f["prev_bid_spread"] = prev.winning_bid - prev.second_price
        f["prev_num_bidders"] = float(prev.num_bidders)
        f["prev_extraction_efficiency"] = prev.extraction_efficiency
    else:
        f["prev_winning_bid"] = nan
        f["prev_second_price"] = nan
        f["prev_bid_spread"] = nan
        f["prev_num_bidders"] = nan
        f["prev_extraction_efficiency"] = nan

    if idx >= 15:
        window_bids: list[float] = []
        for j in range(idx - 15, idx):
            window_bids.extend(rounds[j].all_bids)
        if window_bids:
            f["competitor_bid_max_lag15"] = max(window_bids)
            f["competitor_bid_mean_lag15"] = sum(window_bids) / len(window_bids)
        else:
            f["competitor_bid_max_lag15"] = nan
            f["competitor_bid_mean_lag15"] = nan
    else:
        f["competitor_bid_max_lag15"] = nan
        f["competitor_bid_mean_lag15"] = nan

    # --- Rolling (24) ---
    for window in [5, 15, 30, 60]:
        start = max(0, idx - window + 1)
        bids_arr = np.array([rounds[j].winning_bid for j in range(start, idx + 1)])
        mevs_arr = np.array(
            [rounds[j].total_addressable_mev for j in range(start, idx + 1)]
        )

        f[f"bid_mean_{window}r"] = float(bids_arr.mean())
        f[f"bid_std_{window}r"] = (
            float(bids_arr.std()) if len(bids_arr) > 1 else 0.0
        )
        f[f"bid_max_{window}r"] = float(bids_arr.max())
        f[f"bid_min_{window}r"] = float(bids_arr.min())

        f[f"mev_mean_{window}r"] = float(mevs_arr.mean())
        f[f"mev_std_{window}r"] = (
            float(mevs_arr.std()) if len(mevs_arr) > 1 else 0.0
        )

    # --- Momentum (1) ---
    if idx >= 1:
        lookback_m = min(10, idx)
        f["bid_momentum_10"] = r.winning_bid - rounds[idx - lookback_m].winning_bid
    else:
        f["bid_momentum_10"] = nan

    # --- Temporal (4) ---
    ts = r.timestamp
    hour = ts.hour
    f["hour"] = float(hour)
    f["day_of_week"] = float(ts.weekday())
    f["is_us_market_hours"] = 1.0 if 14 <= hour < 21 else 0.0
    f["is_asia_market_hours"] = 1.0 if 0 <= hour < 7 else 0.0

    return f


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_feature_matrix(
    rounds: list[RoundData],
    regime_detector: RegimeDetector | None = None,
    fair_value_tracker: FairValueTracker | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Compute the full 62-feature matrix for every round.

    Parameters
    ----------
    rounds:
        Chronologically ordered auction rounds.
    regime_detector:
        Optional Layer-1 regime detector.  When provided it is fitted on the
        rounds and its filtered probabilities feed regime + Kalman features.
    fair_value_tracker:
        Optional Layer-2 Kalman tracker.  Only used when *regime_detector*
        is also provided (it needs regime probabilities).

    Returns
    -------
    (X, y) where:
        X — DataFrame of shape (n, 62) with columns ``FEATURE_NAMES``.
        y — Series of length n.  ``y[i] = rounds[i+1].winning_bid`` for
            ``i < n-1``; the last element is ``NaN``.
    """
    n = len(rounds)

    # --- 1. Optionally fit regime detector ---
    regime_probs_all: np.ndarray | None = None
    if regime_detector is not None:
        df = pd.DataFrame(
            {
                "winning_bid": [r.winning_bid for r in rounds],
                "vol_15m": [r.vol_15m for r in rounds],
                "cex_dex_spread": [r.cex_dex_spread for r in rounds],
                "total_addressable_mev": [r.total_addressable_mev for r in rounds],
            }
        )
        regime_detector.fit(df)
        regime_probs_all = regime_detector.filter()  # shape (n-1, 2)

    # --- 2. Optionally run Kalman filter ---
    kalman_outputs: list[FairValueOutput] | None = None
    if fair_value_tracker is not None and regime_probs_all is not None:
        obs = np.array(
            [
                [rounds[i + 1].winning_bid, rounds[i + 1].second_price]
                for i in range(n - 1)
            ]
        )
        kalman_outputs = fair_value_tracker.filter_batch(obs, regime_probs_all)

    # --- 3. Build feature rows ---
    features_list: list[dict[str, float]] = []
    for idx in range(n):
        # Regime probs for round idx: comes from regime_probs_all[idx - 1]
        # when idx >= 1 (AR(1) drops first observation).
        regime_probs_i: np.ndarray | None = None
        if regime_probs_all is not None and idx >= 1:
            regime_probs_i = regime_probs_all[idx - 1]

        # Kalman output for round idx: comes from kalman_outputs[idx - 1]
        # when idx >= 1.
        kalman_output_i: FairValueOutput | None = None
        if kalman_outputs is not None and idx >= 1:
            kalman_output_i = kalman_outputs[idx - 1]

        features_list.append(
            _build_features_for_round(rounds, idx, regime_probs_i, kalman_output_i)
        )

    X = pd.DataFrame(features_list, columns=FEATURE_NAMES)

    # --- 4. Build target series ---
    targets = [rounds[i + 1].winning_bid for i in range(n - 1)] + [float("nan")]
    y = pd.Series(targets, name="target")

    return X, y
