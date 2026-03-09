import logging
import os
from typing import Dict, List
from pyspark.sql.window import Window
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType
)
from pyspark.sql.streaming import StreamingQuery
import yaml


# ------------------------------------------------------------
# LOGGING
# ------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# SCHEMA
# ------------------------------------------------------------

CLAIM_SCHEMA = StructType([
    StructField("claim_id", StringType(), False),
    StructField("entity", StringType(), False),
    StructField("entity_type", StringType(), False),
    StructField("attribute", StringType(), False),
    StructField("claim_value", StringType(), False),
    StructField("claim_type", StringType(), False),
    StructField("source_url", StringType(), False),
    StructField("source_name", StringType(), False),
    StructField("article_id", StringType(), False),
    StructField("sentence", StringType(), True),
    StructField("confidence", DoubleType(), True),
    StructField("extracted_at", StringType(), False)
])


# ------------------------------------------------------------
# CONFIG LOADER
# ------------------------------------------------------------

def load_config(config_path="config/settings.yaml") -> Dict:

    if os.path.exists(config_path):
        with open(config_path) as f:
            return yaml.safe_load(f)

    return {}


# ------------------------------------------------------------
# SPARK SESSION
# ------------------------------------------------------------

def create_spark_session(app_name="SKDR_ConsensusAggregation"):

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.streaming.checkpointLocation", "/tmp/skdr/checkpoints")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    logger.info("Spark session created")

    return spark


# ------------------------------------------------------------
# STREAM READER
# ------------------------------------------------------------

class ClaimStreamReader:

    def __init__(self, spark, kafka_bootstrap_servers, kafka_topic):

        self.spark = spark
        self.kafka_bootstrap_servers = kafka_bootstrap_servers
        self.kafka_topic = kafka_topic

    def read_stream(self):

        logger.info(f"Reading from Kafka topic: {self.kafka_topic}")

        kafka_df = (
            self.spark.readStream
            .format("kafka")
            .option("kafka.bootstrap.servers", self.kafka_bootstrap_servers)
            .option("subscribe", self.kafka_topic)
            .option("startingOffsets", "earliest")
            .option("failOnDataLoss", "false")
            .load()
        )

        claims = (
            kafka_df
            .select(
                F.from_json(
                    F.col("value").cast("string"),
                    CLAIM_SCHEMA
                ).alias("claim")
            )
            .select("claim.*")
        )

        claims = claims.withColumn(
            "extracted_at",
            F.to_timestamp("extracted_at")
        )

        return claims


# ------------------------------------------------------------
# CONSENSUS AGGREGATION
# ------------------------------------------------------------

class ConsensusAggregator:

    def aggregate(self, claims_df: DataFrame):

        claims_df = claims_df.withWatermark("extracted_at", "1 minute")

        aggregated = (
            claims_df
            .groupBy(
                F.window("extracted_at", "1 minute"),
                "entity",
                "entity_type",
                "attribute",
                "claim_value",
                "claim_type"
            )
            .agg(
                F.approx_count_distinct("source_name").alias("num_sources"),
                F.collect_list("source_name").alias("sources"),
                F.avg("confidence").alias("avg_confidence")
            )
        )

        # extract window columns
        aggregated = aggregated \
            .withColumn("window_start", F.col("window.start")) \
            .withColumn("window_end", F.col("window.end"))

        # compute total sources per entity+attribute
        aggregated = aggregated.withColumn(
            "total_sources",
            F.sum("num_sources").over(
                Window.partitionBy("entity", "attribute", "window_start")
            )
        )

        result = aggregated.withColumn(
            "consensus_pct",
            F.col("num_sources") / F.col("total_sources")
        )

        result = result.select(
            F.expr("uuid()").alias("snapshot_id"),
            "window_start",
            "window_end",
            "entity",
            "entity_type",
            "attribute",
            "claim_value",
            "claim_type",
            "num_sources",
            "consensus_pct",
            "sources",
            F.current_timestamp().alias("created_at"),
            F.to_date("window_start").alias("event_date")
        )

        return result


# ------------------------------------------------------------
# STREAM WRITER
# ------------------------------------------------------------

class ConsensusStreamWriter:

    def __init__(self, output_path, checkpoint_path):

        self.output_path = output_path
        self.checkpoint_path = checkpoint_path

    def write_parquet(self, df):

        return (
            df.writeStream
            .format("parquet")
            .outputMode("complete")
            .option("path", self.output_path)
            .option("checkpointLocation", self.checkpoint_path)
            .partitionBy("event_date")
            .trigger(processingTime="10 seconds")
            .start()
        )

    def write_console(self, df):

        return (
            df.writeStream
            .format("console")
            .outputMode("complete")
            .option("truncate", False)
            .trigger(processingTime="10 seconds")
            .start()
        )


# ------------------------------------------------------------
# PIPELINE
# ------------------------------------------------------------

class ConsensusPipeline:

    def __init__(self, config):

        self.spark = create_spark_session()

        kafka_config = config.get("kafka", {})

        self.reader = ClaimStreamReader(
            self.spark,
            kafka_config.get("bootstrap_servers", "localhost:9092"),
            kafka_config.get("claims_topic", "skdr_claims")
        )

        self.aggregator = ConsensusAggregator()

        self.writer = ConsensusStreamWriter(
            "/tmp/skdr/output/consensus",
            "/tmp/skdr/checkpoints/consensus"
        )

        self.queries: List[StreamingQuery] = []

    def start(self, console=False):

        claims_stream = self.reader.read_stream()

        consensus = self.aggregator.aggregate(claims_stream)

        parquet_query = self.writer.write_parquet(consensus)
        self.queries.append(parquet_query)

        if console:
            console_query = self.writer.write_console(consensus)
            self.queries.append(console_query)

        logger.info("Streaming pipeline started")

    def await_termination(self):

        for q in self.queries:
            q.awaitTermination()


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--console",
        action="store_true",
        help="Print output to console"
    )

    args = parser.parse_args()

    config = load_config()

    pipeline = ConsensusPipeline(config)

    pipeline.start(console=args.console)

    pipeline.await_termination()


if __name__ == "__main__":
    main()