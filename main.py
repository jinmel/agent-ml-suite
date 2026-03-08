from absl import app
from absl import flags
from absl import logging


FLAGS = flags.FLAGS


flags.DEFINE_string("clickhouse_host", "localhost", "clickhouse url")
flags.DEFINE_string("clickhouse_port", "8123", "clickhouse port")
flags.DEFINE_string("clickhouse_user", None, "Clickhouse username", required=True)
flags.DEFINE_string("clickhouse_pass", None, "Clickhouse password", required=True)


def main(_):
    logging.info("Timeboost auction prediction pipeline.")


if __name__ == '__main__':
    app.run(main)
