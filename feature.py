"""Feature extractor for the Timeboost ML prediction pipeline.

Queries raw ClickHouse data by block range, joins tables on timestamp/block_number,
and assembles everything into RoundData instances — the primary format for the
Timeboost ML training/evaluation dataset.
"""

from __future__ import annotations

import logging
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from db_connector import (
    AtomicArbRow,
    AuctionRow,
    BidRow,
    BlockRow,
    BrontesDB,
    BundleHeaderRow,
    CexQuoteRow,
    MevBlockRow,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# RoundData
# ---------------------------------------------------------------------------


@dataclass
class RoundData:
    """Aggregated features for a single Timeboost express lane auction round."""

    round_id: int
    timestamp: datetime  # round_start_timestamp

    # Auction outcomes
    winning_bid: float  # ETH
    second_price: float  # ETH
    winner_address: str
    all_bids: list[float]  # all bid amounts for this round, in ETH
    num_bidders: int  # distinct bidder count

    # MEV data
    realized_arb_profit: float  # ETH
    total_addressable_mev: float  # ETH
    extraction_efficiency: float  # realized / addressable

    # Market data at round boundary
    binance_eth_mid: float  # (ask + bid) / 2
    binance_btc_mid: float
    cex_dex_spread: float  # binance_eth_mid - dex_eth_price (USD)

    # Per-block CEX-DEX spread statistics within this round
    cex_dex_spread_avg: float
    cex_dex_spread_median: float

    # Triangular arb profit (ETH)
    triangular_arb_profit: float

    # Pre-computed volatility (rolling std of log returns)
    vol_5m: float
    vol_15m: float
    vol_30m: float
    vol_60m: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _wei_to_eth(wei: int) -> float:
    return wei / 1e18


def _find_nearest_mid(
    quotes_sorted: list[CexQuoteRow], target_time: datetime
) -> float:
    """Binary search for latest quote <= target_time, return mid price.

    ``quotes_sorted`` must be sorted ascending by ``timestamp``.
    Returns 0.0 if no quote is found.
    """
    if not quotes_sorted:
        return 0.0

    # bisect on timestamps extracted from the quote objects
    timestamps = [q.timestamp for q in quotes_sorted]
    idx = bisect_right(timestamps, target_time) - 1
    if idx < 0:
        return 0.0

    q = quotes_sorted[idx]
    return (q.ask_price + q.bid_price) / 2.0


def _compute_volatility(
    mid_series: list[tuple[datetime, float]],
    round_start: datetime,
    minutes: int,
) -> float:
    """Compute std(log_returns) over the window [round_start - minutes, round_start].

    ``mid_series`` must be sorted ascending by timestamp.
    Returns 0.0 if fewer than 2 data points in the window.
    """
    window_start = round_start - timedelta(minutes=minutes)

    # Binary search for window boundaries
    ts_list = [t for t, _ in mid_series]
    lo = bisect_right(ts_list, window_start)
    hi = bisect_right(ts_list, round_start)

    if hi - lo < 2:
        return 0.0

    prices = np.array([mid_series[i][1] for i in range(lo, hi)])
    # Guard against zero/negative prices
    prices = prices[prices > 0]
    if len(prices) < 2:
        return 0.0

    log_returns = np.diff(np.log(prices))
    return float(np.std(log_returns))


def _assign_blocks_to_rounds(
    blocks: list[BlockRow], auctions: list[AuctionRow]
) -> dict[int, list[int]]:
    """Two-pointer walk assigning each block to the round whose time window contains it.

    Both ``blocks`` and ``auctions`` must be sorted ascending (by block_timestamp
    and round_start_timestamp respectively).  Returns ``{round_id: [block_numbers]}``.
    """
    result: dict[int, list[int]] = {}
    if not auctions or not blocks:
        return result

    ai = 0  # auction pointer
    for block in blocks:
        block_ts = datetime.fromtimestamp(block.block_timestamp, tz=timezone.utc)

        # Advance auction pointer while block is past current round's end
        while (
            ai < len(auctions) - 1
            and block_ts >= auctions[ai].round_end_timestamp
        ):
            ai += 1

        auction = auctions[ai]
        if auction.round_start_timestamp <= block_ts < auction.round_end_timestamp:
            result.setdefault(auction.round, []).append(block.block_number)

    return result


def _subsample_eth_series(
    eth_quotes: list[CexQuoteRow], interval_s: int = 1
) -> list[tuple[datetime, float]]:
    """Subsample ETH mid-price quotes to approximately ``interval_s`` second intervals."""
    if not eth_quotes:
        return []

    series: list[tuple[datetime, float]] = []
    last_ts: datetime | None = None

    for q in eth_quotes:
        mid = (q.ask_price + q.bid_price) / 2.0
        if mid <= 0:
            continue
        if last_ts is None or (q.timestamp - last_ts).total_seconds() >= interval_s:
            series.append((q.timestamp, mid))
            last_ts = q.timestamp

    return series


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_round_dataset(
    db: BrontesDB, start_block: int, end_block: int
) -> list[RoundData]:
    """Build a list of RoundData from ClickHouse data for the given block range.

    Steps:
      1. Convert block range to timestamp range.
      2. Bulk-fetch all raw data (6 independent queries).
      3. Build lookup indices.
      4. Iterate auctions and assemble each RoundData.
    """

    # ------------------------------------------------------------------
    # Step 1: block range → timestamp range
    # ------------------------------------------------------------------
    start_ts, end_ts = db.block_range_to_timestamp_range(start_block, end_block)
    start_dt = datetime.fromtimestamp(start_ts, tz=timezone.utc)
    end_dt = datetime.fromtimestamp(end_ts, tz=timezone.utc)

    # ------------------------------------------------------------------
    # Step 2: bulk-fetch raw data
    # ------------------------------------------------------------------
    auctions = db.query_auctions(start_time=start_dt, end_time=end_dt)
    if not auctions:
        logger.warning("No auctions found for block range %d–%d", start_block, end_block)
        return []

    auctions.sort(key=lambda a: a.round)
    min_round = auctions[0].round
    max_round = auctions[-1].round

    bids = db.query_bids(start_round=min_round, end_round=max_round)
    blocks = db.query_blocks(start_block=start_block, end_block=end_block)
    mev_blocks = db.query_mev_blocks(start_block=start_block, end_block=end_block)
    bundle_headers = db.query_bundle_headers(
        start_block=start_block, end_block=end_block, timeboosted_only=True,
    )

    tri_arbs = db.query_atomic_arbs(
        start_block=start_block, end_block=end_block,
        arb_type="Triangular Arbitrage",
    )

    # Pad 65 minutes left for vol_60m computation
    cex_start = start_dt - timedelta(minutes=65)
    eth_quotes = db.query_cex_quotes(
        start_time=cex_start, end_time=end_dt,
        exchange="Binance", symbol="ETH-USDT",
    )
    btc_quotes = db.query_cex_quotes(
        start_time=cex_start, end_time=end_dt,
        exchange="Binance", symbol="BTC-USDT",
    )

    # ------------------------------------------------------------------
    # Step 3: build lookup indices
    # ------------------------------------------------------------------

    # bids_by_round
    bids_by_round: dict[int, list[BidRow]] = {}
    for bid in bids:
        bids_by_round.setdefault(bid.round, []).append(bid)

    # blocks sorted for two-pointer walk
    blocks.sort(key=lambda b: b.block_timestamp)

    # blocks_by_round
    blocks_by_round = _assign_blocks_to_rounds(blocks, auctions)

    # mev_by_block
    mev_by_block: dict[int, MevBlockRow] = {m.block_number: m for m in mev_blocks}

    # bundles_by_round
    bundles_by_round: dict[int, list[BundleHeaderRow]] = {}
    for bh in bundle_headers:
        if bh.express_lane_round is not None:
            bundles_by_round.setdefault(bh.express_lane_round, []).append(bh)

    # blocks_by_num (for per-block spread computation)
    blocks_by_num: dict[int, BlockRow] = {b.block_number: b for b in blocks}

    # tri_arbs_by_block
    arbs_by_block: dict[int, list[AtomicArbRow]] = {}
    for arb in tri_arbs:
        arbs_by_block.setdefault(arb.block_number, []).append(arb)

    # CEX quotes sorted for binary search
    eth_quotes.sort(key=lambda q: q.timestamp)
    btc_quotes.sort(key=lambda q: q.timestamp)

    # Subsampled ETH mid series for volatility
    eth_mid_series = _subsample_eth_series(eth_quotes)

    # ------------------------------------------------------------------
    # Step 4: assemble RoundData for each auction
    # ------------------------------------------------------------------
    results: list[RoundData] = []

    for auction in auctions:
        rid = auction.round
        round_start = auction.round_start_timestamp

        # --- Auction outcomes ---
        winning_bid = _wei_to_eth(auction.first_price_amount)
        second_price = _wei_to_eth(auction.price)
        winner_address = auction.first_price_express_lane_controller

        round_bids = bids_by_round.get(rid, [])
        all_bids = [_wei_to_eth(b.amount) for b in round_bids]
        num_bidders = len({b.bidder for b in round_bids})

        # --- MEV data ---
        round_block_nums = blocks_by_round.get(rid, [])
        round_mev_blocks = [mev_by_block[bn] for bn in round_block_nums if bn in mev_by_block]

        if round_mev_blocks:
            avg_eth_price = sum(m.eth_price for m in round_mev_blocks) / len(round_mev_blocks)
        else:
            avg_eth_price = 0.0

        # Realized arb profit: sum of timeboosted bundle profits, converted to ETH
        round_bundles = bundles_by_round.get(rid, [])
        total_profit_usd = sum(bh.profit_usd for bh in round_bundles)
        realized_arb_profit = total_profit_usd / avg_eth_price if avg_eth_price > 0 else 0.0

        # Total addressable MEV: sum of per-block total_mev_profit_usd, converted to ETH
        total_mev_usd = sum(m.total_mev_profit_usd for m in round_mev_blocks)
        total_addressable_mev = total_mev_usd / avg_eth_price if avg_eth_price > 0 else 0.0

        extraction_efficiency = (
            realized_arb_profit / total_addressable_mev
            if total_addressable_mev > 0
            else 0.0
        )

        # --- CEX market data ---
        binance_eth_mid = _find_nearest_mid(eth_quotes, round_start)
        binance_btc_mid = _find_nearest_mid(btc_quotes, round_start)

        # cex_dex_spread: CEX ETH mid (USD) - DEX ETH price (USD)
        dex_eth_price = avg_eth_price  # Brontes pricing engine output
        cex_dex_spread = binance_eth_mid - dex_eth_price if dex_eth_price > 0 else 0.0

        # Per-block CEX-DEX spreads for avg/median
        per_block_spreads: list[float] = []
        for bn in round_block_nums:
            mev = mev_by_block.get(bn)
            block = blocks_by_num.get(bn)
            if mev is None or block is None or mev.eth_price <= 0:
                continue
            block_dt = datetime.fromtimestamp(block.block_timestamp, tz=timezone.utc)
            cex_mid = _find_nearest_mid(eth_quotes, block_dt)
            if cex_mid <= 0:
                continue
            per_block_spreads.append(cex_mid - mev.eth_price)

        cex_dex_spread_avg = float(np.mean(per_block_spreads)) if per_block_spreads else 0.0
        cex_dex_spread_median = float(np.median(per_block_spreads)) if per_block_spreads else 0.0

        # Triangular arb profit (USD → ETH)
        round_tri_arbs = [
            arb for bn in round_block_nums for arb in arbs_by_block.get(bn, [])
        ]
        tri_profit_usd = sum(a.profit_usd for a in round_tri_arbs)
        triangular_arb_profit = tri_profit_usd / avg_eth_price if avg_eth_price > 0 else 0.0

        # --- Volatility ---
        vol_5m = _compute_volatility(eth_mid_series, round_start, 5)
        vol_15m = _compute_volatility(eth_mid_series, round_start, 15)
        vol_30m = _compute_volatility(eth_mid_series, round_start, 30)
        vol_60m = _compute_volatility(eth_mid_series, round_start, 60)

        results.append(
            RoundData(
                round_id=rid,
                timestamp=round_start,
                winning_bid=winning_bid,
                second_price=second_price,
                winner_address=winner_address,
                all_bids=all_bids,
                num_bidders=num_bidders,
                realized_arb_profit=realized_arb_profit,
                total_addressable_mev=total_addressable_mev,
                extraction_efficiency=extraction_efficiency,
                binance_eth_mid=binance_eth_mid,
                binance_btc_mid=binance_btc_mid,
                cex_dex_spread=cex_dex_spread,
                cex_dex_spread_avg=cex_dex_spread_avg,
                cex_dex_spread_median=cex_dex_spread_median,
                triangular_arb_profit=triangular_arb_profit,
                vol_5m=vol_5m,
                vol_15m=vol_15m,
                vol_30m=vol_30m,
                vol_60m=vol_60m,
            )
        )

    logger.info("Built %d RoundData entries for blocks %d–%d", len(results), start_block, end_block)
    return results
