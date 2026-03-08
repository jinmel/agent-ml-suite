"""ClickHouse database connector for the Timeboost ML prediction pipeline.

Provides typed dataclasses for 7 ClickHouse tables and a BrontesDB client
with query methods for each table.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction


def _ensure_utc(dt: datetime) -> datetime:
    """Ensure a datetime is timezone-aware (UTC).

    ``clickhouse-connect`` returns naive datetimes for DateTime columns.
    All downstream code (feature.py, etc.) uses UTC-aware datetimes, so we
    normalise at the boundary.
    """
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt

import clickhouse_connect

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _limbs_to_int(limbs: list[int] | tuple[int, ...]) -> int:
    """Reconstruct a big integer from little-endian u64 limbs (malachite format)."""
    result = 0
    for i, limb in enumerate(limbs):
        result += limb << (64 * i)
    return result


def _limbs_to_rational(num_limbs: list | tuple, den_limbs: list | tuple) -> Fraction:
    """Convert a pair of u64-limb arrays into a Python Fraction."""
    num = _limbs_to_int(num_limbs)
    den = _limbs_to_int(den_limbs)
    if den == 0:
        return Fraction(0)
    return Fraction(num, den)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AuctionRow:
    """Row from ``timeboost.auction``."""

    block_number: int | None
    log_index: int | None
    tx_hash: str | None
    contract_address: str
    is_multi_bid_auction: bool
    round: int
    first_price_bidder: str
    first_price_express_lane_controller: str
    first_price_amount: int  # uint256 wei
    price: int  # uint256 wei
    round_start_timestamp: datetime
    round_end_timestamp: datetime

    @classmethod
    def from_tuple(cls, row: tuple) -> AuctionRow:
        return cls(
            block_number=row[0],
            log_index=row[1],
            tx_hash=row[2],
            contract_address=row[3],
            is_multi_bid_auction=bool(row[4]),
            round=row[5],
            first_price_bidder=row[6],
            first_price_express_lane_controller=row[7],
            first_price_amount=int(row[8]),
            price=int(row[9]),
            round_start_timestamp=_ensure_utc(row[10]),
            round_end_timestamp=_ensure_utc(row[11]),
        )


@dataclass(frozen=True)
class BidRow:
    """Row from ``timeboost.bids``."""

    timestamp: datetime
    chain_id: int
    bidder: str
    express_lane_controller: str
    auction_contract_address: str
    round: int
    amount: int
    signature: str

    @classmethod
    def from_tuple(cls, row: tuple) -> BidRow:
        return cls(
            timestamp=_ensure_utc(row[0]),
            chain_id=row[1],
            bidder=row[2],
            express_lane_controller=row[3],
            auction_contract_address=row[4],
            round=row[5],
            amount=row[6],
            signature=row[7],
        )


@dataclass(frozen=True)
class MevBlockRow:
    """Row from ``mev.mev_blocks`` (flat columns only)."""

    block_hash: str
    block_number: int
    eth_price: float
    total_gas_used: int  # UInt128
    total_priority_fee: int  # UInt128
    total_bribe: int  # UInt128
    total_mev_bribe: int  # UInt128
    total_mev_priority_fee_paid: int  # UInt128
    builder_address: str
    builder_name: str | None
    builder_eth_profit: float
    builder_profit_usd: float
    builder_mev_profit_usd: float
    total_mev_profit_usd: float
    timeboosted_profit_usd: float
    timeboosted_tx_count: int
    timeboosted_tx_mev_count: int
    run_id: int

    @classmethod
    def from_tuple(cls, row: tuple) -> MevBlockRow:
        return cls(
            block_hash=row[0],
            block_number=row[1],
            eth_price=row[2],
            total_gas_used=int(row[3]),
            total_priority_fee=int(row[4]),
            total_bribe=int(row[5]),
            total_mev_bribe=int(row[6]),
            total_mev_priority_fee_paid=int(row[7]),
            builder_address=row[8],
            builder_name=row[9],
            builder_eth_profit=row[10],
            builder_profit_usd=row[11],
            builder_mev_profit_usd=row[12],
            total_mev_profit_usd=row[13],
            timeboosted_profit_usd=row[14],
            timeboosted_tx_count=row[15],
            timeboosted_tx_mev_count=row[16],
            run_id=row[17],
        )


@dataclass(frozen=True)
class BundleHeaderRow:
    """Row from ``mev.bundle_header`` (flat columns only)."""

    block_number: int
    tx_index: int
    tx_hash: str
    eoa: str
    mev_contract: str | None
    fund: str
    profit_usd: float
    bribe_usd: float
    mev_type: str
    no_pricing_calculated: bool
    timeboosted: bool
    express_lane_controller: str | None
    express_lane_price: int | None  # uint256 wei
    express_lane_price_usd: float | None
    express_lane_round: int | None

    @classmethod
    def from_tuple(cls, row: tuple) -> BundleHeaderRow:
        return cls(
            block_number=row[0],
            tx_index=row[1],
            tx_hash=row[2],
            eoa=row[3],
            mev_contract=row[4],
            fund=row[5],
            profit_usd=row[6],
            bribe_usd=row[7],
            mev_type=row[8],
            no_pricing_calculated=bool(row[9]),
            timeboosted=bool(row[10]),
            express_lane_controller=row[11],
            express_lane_price=int(row[12]) if row[12] is not None else None,
            express_lane_price_usd=row[13],
            express_lane_round=row[14],
        )


@dataclass(frozen=True)
class CexQuoteRow:
    """Row from ``cex.normalized_quotes``."""

    exchange: str
    symbol: str
    timestamp: datetime  # stored as Int64 microseconds in CH
    ask_amount: float
    ask_price: float
    bid_price: float
    bid_amount: float

    @classmethod
    def from_tuple(cls, row: tuple) -> CexQuoteRow:
        return cls(
            exchange=row[0],
            symbol=row[1],
            timestamp=datetime.fromtimestamp(row[2] / 1_000_000, tz=timezone.utc),
            ask_amount=row[3],
            ask_price=row[4],
            bid_price=row[5],
            bid_amount=row[6],
        )


@dataclass(frozen=True)
class BlockRow:
    """Row from ``ethereum.blocks``."""

    block_number: int
    block_hash: str
    block_timestamp: int  # Unix seconds
    valid: bool

    @classmethod
    def from_tuple(cls, row: tuple) -> BlockRow:
        return cls(
            block_number=row[0],
            block_hash=row[1],
            block_timestamp=row[2],
            valid=bool(row[3]),
        )


@dataclass(frozen=True)
class AtomicArbRow:
    """Row from ``mev.atomic_arbs`` (selected columns only)."""

    tx_hash: str
    block_number: int
    arb_type: str
    profit_usd: float

    @classmethod
    def from_tuple(cls, row: tuple) -> AtomicArbRow:
        return cls(
            tx_hash=row[0],
            block_number=row[1],
            arb_type=row[2],
            profit_usd=row[3],
        )


@dataclass(frozen=True)
class DexPriceEntry:
    """A single token-pair pricing entry within a transaction.

    Decoded from the nested ``quote`` column of ``brontes.dex_price_mapping``.
    Rational numbers (stored as u64 limb arrays in ClickHouse) are converted
    to :class:`~fractions.Fraction` for exact arithmetic.
    """

    token0: str
    token1: str
    pre_state: Fraction
    post_state: Fraction
    pool_liquidity: Fraction
    goes_through_token0: str
    goes_through_token1: str
    is_transfer: bool
    first_hop_connections: int

    @property
    def pre_state_float(self) -> float:
        return float(self.pre_state)

    @property
    def post_state_float(self) -> float:
        return float(self.post_state)

    @property
    def pool_liquidity_float(self) -> float:
        return float(self.pool_liquidity)


@dataclass(frozen=True)
class DexPriceRow:
    """Row from ``brontes.dex_price_mapping``.

    Each row represents one transaction's DEX pricing snapshot. The ``quotes``
    list contains one :class:`DexPriceEntry` per token pair that was priced.
    """

    block_number: int
    tx_idx: int
    quotes: list[DexPriceEntry]

    @classmethod
    def from_tuple(cls, row: tuple) -> DexPriceRow:
        raw_quotes = row[2]  # Array(Tuple(...)) → list of nested tuples
        entries: list[DexPriceEntry] = []
        for pair_addrs, price_data in raw_quotes:
            pre_num, pre_den = price_data[0]
            post_num, post_den = price_data[1]
            liq_num, liq_den = price_data[2]
            goes_through = price_data[3]
            entries.append(DexPriceEntry(
                token0=pair_addrs[0],
                token1=pair_addrs[1],
                pre_state=_limbs_to_rational(pre_num, pre_den),
                post_state=_limbs_to_rational(post_num, post_den),
                pool_liquidity=_limbs_to_rational(liq_num, liq_den),
                goes_through_token0=goes_through[0],
                goes_through_token1=goes_through[1],
                is_transfer=bool(price_data[4]),
                first_hop_connections=price_data[5],
            ))
        return cls(
            block_number=row[0],
            tx_idx=row[1],
            quotes=entries,
        )


# ---------------------------------------------------------------------------
# Column lists for SELECT queries (must match dataclass field order)
# ---------------------------------------------------------------------------

_AUCTION_COLS = (
    "block_number, log_index, tx_hash, contract_address, is_multi_bid_auction, "
    "`round`, first_price_bidder, first_price_express_lane_controller, "
    "first_price_amount, price, round_start_timestamp, round_end_timestamp"
)

_BID_COLS = (
    "timestamp, chain_id, bidder, express_lane_controller, "
    "auction_contract_address, `round`, amount, signature"
)

_MEV_BLOCK_COLS = (
    "block_hash, block_number, eth_price, total_gas_used, total_priority_fee, "
    "total_bribe, total_mev_bribe, total_mev_priority_fee_paid, "
    "builder_address, builder_name, builder_eth_profit, builder_profit_usd, "
    "builder_mev_profit_usd, total_mev_profit_usd, timeboosted_profit_usd, "
    "timeboosted_tx_count, timeboosted_tx_mev_count, run_id"
)

_BUNDLE_HEADER_COLS = (
    "block_number, tx_index, tx_hash, eoa, mev_contract, fund, "
    "profit_usd, bribe_usd, mev_type, no_pricing_calculated, timeboosted, "
    "express_lane_controller, express_lane_price, express_lane_price_usd, "
    "express_lane_round"
)

_CEX_QUOTE_COLS = (
    "exchange, symbol, timestamp, ask_amount, ask_price, bid_price, bid_amount"
)

_BLOCK_COLS = "block_number, block_hash, block_timestamp, valid"

_DEX_PRICE_COLS = "block_number, tx_idx, quote"

_ATOMIC_ARB_COLS = "tx_hash, block_number, arb_type, profit_usd"


# ---------------------------------------------------------------------------
# BrontesDB
# ---------------------------------------------------------------------------

class BrontesDB:
    """Typed ClickHouse client for Brontes / Timeboost tables."""

    def __init__(self, client):
        self._client = client

    @classmethod
    def from_params(
        cls,
        host: str = "localhost",
        port: int = 8123,
        username: str = "brontes",
        password: str = "brontes",
    ) -> BrontesDB:
        client = clickhouse_connect.get_client(
            host=host, port=port, username=username, password=password,
        )
        return cls(client)

    @classmethod
    def from_env(cls) -> BrontesDB:
        """Create a client using the same env vars as ``scripts/dump_to_parquet.py``."""
        url = os.getenv("CLICKHOUSE_URL", "http://localhost")
        host = url.replace("http://", "").replace("https://", "")
        return cls.from_params(
            host=host,
            port=int(os.getenv("CLICKHOUSE_PORT", "8123")),
            username=os.getenv("CLICKHOUSE_USER", "brontes"),
            password=os.getenv("CLICKHOUSE_PASS", "brontes"),
        )

    # ------------------------------------------------------------------
    # Conversion helpers
    # ------------------------------------------------------------------

    def block_range_to_timestamp_range(
        self, start_block: int, end_block: int
    ) -> tuple[int, int]:
        """Return (start_ts, end_ts) Unix seconds for the given block range."""
        result = self._client.query(
            "SELECT min(block_timestamp), max(block_timestamp) "
            "FROM ethereum.blocks "
            "WHERE block_number >= %(start)s AND block_number <= %(end)s",
            parameters={"start": start_block, "end": end_block},
        )
        row = result.result_rows[0]
        return (int(row[0]), int(row[1]))

    def timestamp_range_to_block_range(
        self, start_ts: int, end_ts: int
    ) -> tuple[int, int]:
        """Return (start_block, end_block) for the given Unix-second range."""
        result = self._client.query(
            "SELECT min(block_number), max(block_number) "
            "FROM ethereum.blocks "
            "WHERE block_timestamp >= %(start)s AND block_timestamp <= %(end)s",
            parameters={"start": start_ts, "end": end_ts},
        )
        row = result.result_rows[0]
        return (int(row[0]), int(row[1]))

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def query_auctions(
        self,
        *,
        start_block: int | None = None,
        end_block: int | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[AuctionRow]:
        clauses: list[str] = []
        params: dict = {}
        if start_block is not None:
            clauses.append("block_number >= %(start_block)s")
            params["start_block"] = start_block
        if end_block is not None:
            clauses.append("block_number <= %(end_block)s")
            params["end_block"] = end_block
        if start_time is not None:
            clauses.append("round_start_timestamp >= %(start_time)s")
            params["start_time"] = start_time
        if end_time is not None:
            clauses.append("round_start_timestamp <= %(end_time)s")
            params["end_time"] = end_time

        sql = f"SELECT {_AUCTION_COLS} FROM timeboost.auction"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        result = self._client.query(sql, parameters=params)
        return [AuctionRow.from_tuple(r) for r in result.result_rows]

    def query_bids(
        self,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        start_round: int | None = None,
        end_round: int | None = None,
        chain_id: int | None = None,
    ) -> list[BidRow]:
        clauses: list[str] = []
        params: dict = {}
        if start_time is not None:
            clauses.append("timestamp >= %(start_time)s")
            params["start_time"] = start_time
        if end_time is not None:
            clauses.append("timestamp <= %(end_time)s")
            params["end_time"] = end_time
        if start_round is not None:
            clauses.append("`round` >= %(start_round)s")
            params["start_round"] = start_round
        if end_round is not None:
            clauses.append("`round` <= %(end_round)s")
            params["end_round"] = end_round
        if chain_id is not None:
            clauses.append("chain_id = %(chain_id)s")
            params["chain_id"] = chain_id

        sql = f"SELECT {_BID_COLS} FROM timeboost.bids"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        result = self._client.query(sql, parameters=params)
        return [BidRow.from_tuple(r) for r in result.result_rows]

    def query_mev_blocks(
        self,
        *,
        start_block: int | None = None,
        end_block: int | None = None,
    ) -> list[MevBlockRow]:
        clauses: list[str] = []
        params: dict = {}
        if start_block is not None:
            clauses.append("block_number >= %(start_block)s")
            params["start_block"] = start_block
        if end_block is not None:
            clauses.append("block_number <= %(end_block)s")
            params["end_block"] = end_block

        sql = f"SELECT {_MEV_BLOCK_COLS} FROM mev.mev_blocks"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        result = self._client.query(sql, parameters=params)
        return [MevBlockRow.from_tuple(r) for r in result.result_rows]

    def query_bundle_headers(
        self,
        *,
        start_block: int | None = None,
        end_block: int | None = None,
        timeboosted_only: bool = False,
        mev_type: str | None = None,
    ) -> list[BundleHeaderRow]:
        clauses: list[str] = []
        params: dict = {}
        if start_block is not None:
            clauses.append("block_number >= %(start_block)s")
            params["start_block"] = start_block
        if end_block is not None:
            clauses.append("block_number <= %(end_block)s")
            params["end_block"] = end_block
        if timeboosted_only:
            clauses.append("timeboosted = 1")
        if mev_type is not None:
            clauses.append("mev_type = %(mev_type)s")
            params["mev_type"] = mev_type

        sql = f"SELECT {_BUNDLE_HEADER_COLS} FROM mev.bundle_header"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        result = self._client.query(sql, parameters=params)
        return [BundleHeaderRow.from_tuple(r) for r in result.result_rows]

    def query_cex_quotes(
        self,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        exchange: str | None = None,
        symbol: str | None = None,
    ) -> list[CexQuoteRow]:
        clauses: list[str] = []
        params: dict = {}
        if start_time is not None:
            clauses.append("timestamp >= %(start_time_us)s")
            params["start_time_us"] = int(start_time.timestamp() * 1_000_000)
        if end_time is not None:
            clauses.append("timestamp <= %(end_time_us)s")
            params["end_time_us"] = int(end_time.timestamp() * 1_000_000)
        if exchange is not None:
            clauses.append("exchange = %(exchange)s")
            params["exchange"] = exchange
        if symbol is not None:
            clauses.append("symbol = %(symbol)s")
            params["symbol"] = symbol

        sql = f"SELECT {_CEX_QUOTE_COLS} FROM cex.normalized_quotes"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        result = self._client.query(sql, parameters=params)
        return [CexQuoteRow.from_tuple(r) for r in result.result_rows]

    def query_blocks(
        self,
        *,
        start_block: int | None = None,
        end_block: int | None = None,
        start_time: int | None = None,
        end_time: int | None = None,
        valid_only: bool = True,
    ) -> list[BlockRow]:
        clauses: list[str] = []
        params: dict = {}
        if start_block is not None:
            clauses.append("block_number >= %(start_block)s")
            params["start_block"] = start_block
        if end_block is not None:
            clauses.append("block_number <= %(end_block)s")
            params["end_block"] = end_block
        if start_time is not None:
            clauses.append("block_timestamp >= %(start_time)s")
            params["start_time"] = start_time
        if end_time is not None:
            clauses.append("block_timestamp <= %(end_time)s")
            params["end_time"] = end_time
        if valid_only:
            clauses.append("valid = 1")

        sql = f"SELECT {_BLOCK_COLS} FROM ethereum.blocks"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        result = self._client.query(sql, parameters=params)
        return [BlockRow.from_tuple(r) for r in result.result_rows]

    def query_dex_prices(
        self,
        *,
        start_block: int | None = None,
        end_block: int | None = None,
    ) -> list[DexPriceRow]:
        clauses: list[str] = []
        params: dict = {}
        if start_block is not None:
            clauses.append("block_number >= %(start_block)s")
            params["start_block"] = start_block
        if end_block is not None:
            clauses.append("block_number <= %(end_block)s")
            params["end_block"] = end_block

        sql = f"SELECT {_DEX_PRICE_COLS} FROM brontes.dex_price_mapping"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        result = self._client.query(sql, parameters=params)
        return [DexPriceRow.from_tuple(r) for r in result.result_rows]

    def query_atomic_arbs(
        self,
        *,
        start_block: int | None = None,
        end_block: int | None = None,
        arb_type: str | None = None,
    ) -> list[AtomicArbRow]:
        clauses: list[str] = []
        params: dict = {}
        if start_block is not None:
            clauses.append("block_number >= %(start_block)s")
            params["start_block"] = start_block
        if end_block is not None:
            clauses.append("block_number <= %(end_block)s")
            params["end_block"] = end_block
        if arb_type is not None:
            clauses.append("arb_type = %(arb_type)s")
            params["arb_type"] = arb_type

        sql = f"SELECT {_ATOMIC_ARB_COLS} FROM mev.atomic_arbs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        result = self._client.query(sql, parameters=params)
        return [AtomicArbRow.from_tuple(r) for r in result.result_rows]
