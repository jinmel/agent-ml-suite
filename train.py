"""Train and evaluate Timeboost bid prediction models.

Usage:
    # Evaluate a specific model from parquet data:
    python train.py --model=lgbm_regime \
        --train_data=data/train_features.parquet --eval_data=data/eval_features.parquet

    # Evaluate all registered models:
    python train.py --model=all \
        --train_data=data/train_features.parquet --eval_data=data/eval_features.parquet

    # From ClickHouse directly:
    python train.py --model=lgbm_regime \
        --start_round=117483 --end_round=425642 \
        --clickhouse_user=brontes --clickhouse_pass=brontes
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from absl import app, flags, logging

from evaluation import evaluate_model
from feature_engineering import build_feature_matrix
from models import get_all_models, get_model

FLAGS = flags.FLAGS

# --- Data source flags ---
flags.DEFINE_string("train_data", None, "Path to train.parquet (from make_dataset.py).")
flags.DEFINE_string("eval_data", None, "Path to eval.parquet (from make_dataset.py).")
flags.DEFINE_integer("start_round", None, "First auction round (direct ClickHouse mode).")
flags.DEFINE_integer("end_round", None, "Last auction round (direct ClickHouse mode).")
flags.DEFINE_float("train_ratio", 0.8, "Train/eval split ratio (direct ClickHouse mode).")

# --- ClickHouse flags ---
flags.DEFINE_string("clickhouse_host", "localhost", "ClickHouse host.")
flags.DEFINE_string("clickhouse_port", "8123", "ClickHouse port.")
flags.DEFINE_string("clickhouse_user", None, "ClickHouse username.")
flags.DEFINE_string("clickhouse_pass", None, "ClickHouse password.")

# --- Model/output flags ---
flags.DEFINE_string("model", "all", "Model name (or 'all' for all registered models).")
flags.DEFINE_string("output_dir", "results", "Directory for eval reports.")


def _load_features_from_parquet() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load pre-computed feature matrices from parquet files."""
    logging.info("Loading train features from %s", FLAGS.train_data)
    train_df = pd.read_parquet(FLAGS.train_data)
    logging.info("Loading eval features from %s", FLAGS.eval_data)
    eval_df = pd.read_parquet(FLAGS.eval_data)

    # Expect columns = FEATURE_NAMES + "target"
    from feature_engineering import FEATURE_NAMES

    X_train = train_df[FEATURE_NAMES]
    y_train = train_df["target"]
    X_eval = eval_df[FEATURE_NAMES]
    y_eval = eval_df["target"]
    return X_train, y_train, X_eval, y_eval


def _load_features_from_clickhouse() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Build dataset from ClickHouse, compute features, split."""
    from db_connector import BrontesDB
    from feature import build_round_dataset
    from kalman import FairValueTracker
    from regime import RegimeDetector

    db = BrontesDB.from_params(
        host=FLAGS.clickhouse_host,
        port=int(FLAGS.clickhouse_port),
        username=FLAGS.clickhouse_user,
        password=FLAGS.clickhouse_pass,
    )

    from make_dataset import _round_range_to_block_range

    start_block, end_block = _round_range_to_block_range(
        db, FLAGS.start_round, FLAGS.end_round
    )

    logging.info("Building round dataset for blocks %d–%d ...", start_block, end_block)
    rounds = build_round_dataset(db, start_block, end_block)
    rounds = [r for r in rounds if FLAGS.start_round <= r.round_id <= FLAGS.end_round]

    logging.info("Computing feature matrix for %d rounds ...", len(rounds))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, y = build_feature_matrix(
            rounds,
            regime_detector=RegimeDetector(),
            fair_value_tracker=FairValueTracker(),
        )

    split = int(len(X) * FLAGS.train_ratio)
    return X.iloc[:split], y.iloc[:split], X.iloc[split:], y.iloc[split:]


def main(_):
    # --- Load data ---
    if FLAGS.train_data and FLAGS.eval_data:
        X_train, y_train, X_eval, y_eval = _load_features_from_parquet()
    elif FLAGS.start_round is not None and FLAGS.end_round is not None:
        X_train, y_train, X_eval, y_eval = _load_features_from_clickhouse()
    else:
        logging.error(
            "Provide either --train_data/--eval_data or --start_round/--end_round."
        )
        return

    logging.info("Train: %d samples | Eval: %d samples", len(X_train), len(X_eval))

    # --- Resolve models ---
    if FLAGS.model == "all":
        model_classes = get_all_models()
    else:
        model_classes = {FLAGS.model: get_model(FLAGS.model)}

    # --- Train and evaluate each model ---
    for name, model_cls in model_classes.items():
        logging.info("=" * 60)
        logging.info("Evaluating model: %s", name)
        logging.info("=" * 60)

        model = model_cls()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = evaluate_model(
                model, X_train, y_train, X_eval, y_eval,
                output_dir=FLAGS.output_dir,
            )

        m = report.metrics
        logging.info(
            "%-15s | MAE=%.6f  RMSE=%.6f  MASE=%.4f  DirAcc=%.2f%%  "
            "Coverage=%.2f%%  AvgWidth=%.6f",
            name, m.mae, m.rmse, m.mase,
            m.directional_accuracy * 100,
            m.interval_coverage * 100,
            m.interval_avg_width,
        )

    logging.info("Results saved to %s/", FLAGS.output_dir)


if __name__ == "__main__":
    app.run(main)
