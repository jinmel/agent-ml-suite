"""Build the Timeboost round dataset for a range of auction rounds.

Splits the dataset chronologically into train and eval parquet files.

Usage:
    python make_dataset.py \
        --start_round=100 --end_round=200 \
        --clickhouse_user=brontes --clickhouse_pass=brontes

    python make_dataset.py \
        --start_round=100 --end_round=200 \
        --output_dir=./data --train_ratio=0.9 \
        --clickhouse_user=brontes --clickhouse_pass=brontes
"""

from __future__ import annotations

import dataclasses
import os
import warnings

import pandas as pd
from absl import app, flags, logging

from db_connector import BrontesDB
from feature import RoundData, build_round_dataset

FLAGS = flags.FLAGS

flags.DEFINE_integer("start_round", None, "First auction round (inclusive).", required=True)
flags.DEFINE_integer("end_round", None, "Last auction round (inclusive).", required=True)
flags.DEFINE_string("output_dir", ".", "Output directory for train/eval parquet files.")
flags.DEFINE_float("train_ratio", 0.8, "Fraction of rounds allocated to training (0–1).")
flags.DEFINE_string("clickhouse_host", "localhost", "ClickHouse host.")
flags.DEFINE_string("clickhouse_port", "8123", "ClickHouse port.")
flags.DEFINE_string("clickhouse_user", None, "ClickHouse username.", required=True)
flags.DEFINE_string("clickhouse_pass", None, "ClickHouse password.", required=True)
flags.DEFINE_bool("with_features", True, "Also save pre-computed feature matrix parquets.")


def _round_range_to_block_range(
    db: BrontesDB, start_round: int, end_round: int
) -> tuple[int, int]:
    """Query auction table to find the block range spanning the given rounds."""
    result = db._client.query(
        "SELECT min(round_start_timestamp), max(round_end_timestamp) "
        "FROM timeboost.auction "
        "WHERE `round` >= %(start)s AND `round` <= %(end)s",
        parameters={"start": start_round, "end": end_round},
    )
    row = result.result_rows[0]
    if row[0] is None or row[1] is None:
        raise ValueError(
            f"No auctions found for rounds {start_round}–{end_round}"
        )
    start_ts = int(row[0].timestamp())
    end_ts = int(row[1].timestamp())
    return db.timestamp_range_to_block_range(start_ts, end_ts)


def _rounds_to_dataframe(rounds: list[RoundData]) -> pd.DataFrame:
    """Convert a list of RoundData to a DataFrame."""
    return pd.DataFrame([dataclasses.asdict(r) for r in rounds])


def main(_):
    db = BrontesDB.from_params(
        host=FLAGS.clickhouse_host,
        port=int(FLAGS.clickhouse_port),
        username=FLAGS.clickhouse_user,
        password=FLAGS.clickhouse_pass,
    )

    start_round = FLAGS.start_round
    end_round = FLAGS.end_round

    logging.info("Resolving block range for rounds %d–%d...", start_round, end_round)
    start_block, end_block = _round_range_to_block_range(db, start_round, end_round)
    logging.info("Block range: %d–%d", start_block, end_block)

    logging.info("Building round dataset...")
    rounds = build_round_dataset(db, start_block, end_block)

    # Filter to requested round range
    rounds = [r for r in rounds if start_round <= r.round_id <= end_round]

    if not rounds:
        logging.warning("No rounds found for range %d–%d.", start_round, end_round)
        return

    logging.info("Assembled %d rounds.", len(rounds))

    # Chronological train/eval split
    split_idx = int(len(rounds) * FLAGS.train_ratio)
    train_rounds = rounds[:split_idx]
    eval_rounds = rounds[split_idx:]

    logging.info(
        "Split: %d train, %d eval (ratio=%.2f, boundary round_id=%s).",
        len(train_rounds),
        len(eval_rounds),
        FLAGS.train_ratio,
        train_rounds[-1].round_id if train_rounds else "N/A",
    )

    os.makedirs(FLAGS.output_dir, exist_ok=True)

    train_path = os.path.join(FLAGS.output_dir, "train.parquet")
    eval_path = os.path.join(FLAGS.output_dir, "eval.parquet")

    train_df = _rounds_to_dataframe(train_rounds) if train_rounds else pd.DataFrame()
    eval_df = _rounds_to_dataframe(eval_rounds) if eval_rounds else pd.DataFrame()

    train_df.to_parquet(train_path, index=False)
    eval_df.to_parquet(eval_path, index=False)

    logging.info("Wrote %s (%d rows).", train_path, len(train_df))
    logging.info("Wrote %s (%d rows).", eval_path, len(eval_df))

    if FLAGS.with_features:
        from feature_engineering import build_feature_matrix, FEATURE_NAMES
        from regime import RegimeDetector
        from kalman import FairValueTracker

        logging.info("Computing feature matrices ...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # Fit regime detector and Kalman tracker on ALL rounds, then
            # split the resulting feature matrix.  This avoids data leakage
            # from fitting a separate model on eval data alone.
            rd = RegimeDetector()
            fvt = FairValueTracker()
            X_all, y_all = build_feature_matrix(
                rounds, regime_detector=rd, fair_value_tracker=fvt,
            )

            X_train = X_all.iloc[:split_idx]
            y_train = y_all.iloc[:split_idx]
            X_eval = X_all.iloc[split_idx:]
            y_eval = y_all.iloc[split_idx:]

            if len(X_train) > 0:
                feat_train = X_train.copy()
                feat_train["target"] = y_train.values
                feat_train_path = os.path.join(FLAGS.output_dir, "train_features.parquet")
                feat_train.to_parquet(feat_train_path, index=False)
                logging.info("Wrote %s (%d rows × %d cols).", feat_train_path, len(feat_train), len(feat_train.columns))

            if len(X_eval) > 0:
                feat_eval = X_eval.copy()
                feat_eval["target"] = y_eval.values
                feat_eval_path = os.path.join(FLAGS.output_dir, "eval_features.parquet")
                feat_eval.to_parquet(feat_eval_path, index=False)
                logging.info("Wrote %s (%d rows × %d cols).", feat_eval_path, len(feat_eval), len(feat_eval.columns))


if __name__ == "__main__":
    app.run(main)
