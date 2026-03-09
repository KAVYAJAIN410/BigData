#!/usr/bin/env python3

import argparse
import logging
import os
import sys
from typing import Dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/settings.yaml") -> Dict:
    paths = [
        config_path,
        os.path.join(os.path.dirname(__file__), "..", "config", "settings.yaml"),
        "settings.yaml"
    ]

    for p in paths:
        if os.path.exists(p):
            with open(p, "r") as f:
                return yaml.safe_load(f)

    return {}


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


ARTICLE_SCHEMA = StructType([
    StructField("id", StringType(), False),
    StructField("title", StringType(), True),
    StructField("body", StringType(), True),
    StructField("published_at", StringType(), True),
    StructField("source_url", StringType(), True),
    StructField("source_name", StringType(), True),
    StructField("ingested_at", StringType(), True)
])


def process_articles_streaming(
    spark: SparkSession,
    kafka_bootstrap: str,
    articles_topic: str,
    claims_topic: str,
    checkpoint_path: str
):

    from src.nlp.claim_extraction import extract_claims_from_article, get_default_components

    logger.info(f"Starting streaming extraction from Kafka topic: {articles_topic}")

    articles_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", kafka_bootstrap)
        .option("subscribe", articles_topic)
        .option("startingOffsets", "earliest")
        .load()
    )

    articles_df = articles_df.selectExpr("CAST(value AS STRING)")

    articles_df = articles_df.select(
        F.from_json(F.col("value"), ARTICLE_SCHEMA).alias("data")
    ).select("data.*")

    def process_batch(batch_df: DataFrame, batch_id: int):

        if batch_df.rdd.isEmpty():
            return

        extractor, engine, normalizer = get_default_components()

        articles = [row.asDict() for row in batch_df.collect()]

        all_claims = []

        for article in articles:
            try:
                claims = extract_claims_from_article(
                    article, extractor, engine, normalizer
                )
                all_claims.extend([c.to_dict() for c in claims])
            except Exception as e:
                logger.warning(f"Batch {batch_id}: extraction error: {e}")

        if not all_claims:
            return

        claims_df = spark.createDataFrame(all_claims, CLAIM_SCHEMA)

        kafka_df = claims_df.selectExpr("to_json(struct(*)) AS value")

        kafka_df.write \
            .format("kafka") \
            .option("kafka.bootstrap.servers", kafka_bootstrap) \
            .option("topic", claims_topic) \
            .save()

        logger.info(f"Batch {batch_id}: Extracted {len(all_claims)} claims")

    query = (
        articles_df.writeStream
        .foreachBatch(process_batch)
        .option("checkpointLocation", checkpoint_path)
        .trigger(processingTime="30 seconds")
        .start()
    )

    query.awaitTermination()


def main():

    parser = argparse.ArgumentParser(description="SKDR Claim Extraction Job")

    parser.add_argument(
        "--config", "-c",
        default="config/settings.yaml",
        help="Path to configuration file"
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("SKDR Claim Extraction Job Starting")
    logger.info("=" * 60)

    config = load_config(args.config)

    spark_config = config.get("spark", {})
    kafka_config = config.get("kafka", {})
    file_config = config.get("file_streaming", {})

    spark = (
        SparkSession.builder
        .appName("SKDR_ClaimExtraction")
        .master(spark_config.get("master", "local[*]"))
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    kafka_bootstrap = kafka_config.get("bootstrap_servers", "localhost:9092")
    articles_topic = kafka_config.get("articles_topic", "articles")
    claims_topic = kafka_config.get("claims_topic", "claims")

    checkpoint_path = os.path.join(
        file_config.get("checkpoint_path", "/tmp/skdr/checkpoints"),
        "extraction"
    )

    try:
        process_articles_streaming(
            spark,
            kafka_bootstrap,
            articles_topic,
            claims_topic,
            checkpoint_path
        )

    except KeyboardInterrupt:
        logger.info("Extraction stopped by user")

    except Exception as e:
        logger.error(f"Extraction job failed: {e}")
        raise

    finally:
        spark.stop()


if __name__ == "__main__":
    main()