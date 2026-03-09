#!/usr/bin/env python3
"""
SKDR Streaming Pipeline Job
============================

Spark-submit entrypoint for the complete streaming pipeline.
This job combines consensus aggregation and drift detection
in a single streaming application.

Usage:
    python jobs/streaming_pipeline_job.py --config config/settings.yaml
    
Or via spark-submit:
    spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0 \
        --py-files src.zip jobs/streaming_pipeline_job.py

Author: SKDR Team
"""

import argparse
import logging
import os
import sys
from typing import Dict, Optional, List

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.streaming import StreamingQuery
import yaml

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/settings.yaml") -> Dict:
    """Load configuration from YAML file."""
    paths_to_try = [
        config_path,
        os.path.join(os.path.dirname(__file__), "..", "config", "settings.yaml"),
        "settings.yaml"
    ]
    
    for path in paths_to_try:
        if os.path.exists(path):
            with open(path, "r") as f:
                return yaml.safe_load(f)
    
    return {}


class SKDRStreamingPipeline:
    """
    Complete SKDR streaming pipeline.
    
    Combines:
    - Claim ingestion from Kafka/files
    - Consensus aggregation with tumbling windows
    - Drift detection
    - Alert generation and storage
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the pipeline.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        spark_config = config.get("spark", {})
        
        self.spark = (
    SparkSession.builder
    .appName(spark_config.get("app_name", "SKDR_StreamingPipeline"))
    .master(spark_config.get("master", "local[*]"))
    .config(
        "spark.jars.packages",
        "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0"
    )
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.sql.streaming.stateStore.stateSchemaCheck", "false")
    .getOrCreate()
)
        
        self.spark.sparkContext.setLogLevel("WARN")
        
        self._queries: List[StreamingQuery] = []
    
    def create_claims_stream(self) -> DataFrame:

     kafka_config = self.config.get("kafka", {})

     from src.streaming.consensus_aggregation import ClaimStreamReader

     reader = ClaimStreamReader(
        self.spark,
        kafka_config.get("bootstrap_servers", "localhost:9092"),
        kafka_config.get("claims_topic", "skdr_claims")
    )

     return reader.read_stream()
    
    def aggregate_consensus(self, claims_df: DataFrame) -> DataFrame:
        """Aggregate claims into consensus snapshots."""
        from src.streaming.consensus_aggregation import ConsensusAggregator
        
        spark_config = self.config.get("spark", {})
        window_hours = spark_config.get("window_duration_hours", 1)
        watermark_hours = spark_config.get("watermark_hours", 2)
        
        aggregator = ConsensusAggregator()
        
        return aggregator.aggregate(claims_df)
    
    def create_drift_detection_batch_fn(self, state_path: str, alerts_path: str):
        """Create foreachBatch function for drift detection."""
        from src.drift.drift_detection import DriftDetectionPipeline
        
        drift_pipeline = DriftDetectionPipeline(self.spark, self.config)
        
        def process_batch(batch_df: DataFrame, batch_id: int):
            if batch_df.count() == 0:
                return
            
            logger.info(f"Processing batch {batch_id} with {batch_df.count()} snapshots")
            
            # Detect drifts
            alerts = drift_pipeline.process_streaming_batch(
                batch_df, batch_id, state_path, alerts_path
            )
            
            # Dispatch alerts
            if alerts:
                from src.output.storage_and_alerts import AlertDispatcher
                dispatcher = AlertDispatcher(self.config.get("alerting", {}))
                
                for alert in alerts:
                    dispatcher.dispatch(alert.to_dict())
                
                logger.info(f"Batch {batch_id}: Generated {len(alerts)} drift alerts")
        
        return process_batch
    
    def start(
        self,
        consensus_output_path: Optional[str] = None,
        alerts_output_path: Optional[str] = None,
        state_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        write_to_console: bool = False
    ) -> List[StreamingQuery]:
        """
        Start the streaming pipeline.
        
        Args:
            consensus_output_path: Path for consensus snapshots
            alerts_output_path: Path for drift alerts
            state_path: Path for state storage
            checkpoint_path: Path for checkpoints
            write_to_console: Whether to also write to console
            
        Returns:
            List of streaming queries
        """
        file_config = self.config.get("file_streaming", {})
        spark_config = self.config.get("spark", {})
        storage_config = self.config.get("storage", {})
        
        # Resolve paths
        base_output = file_config.get("output_path", "/tmp/skdr/output")
        consensus_path = consensus_output_path or os.path.join(base_output, "consensus")
        alerts_path = alerts_output_path or os.path.join(base_output, "alerts")
        state_path = state_path or os.path.join(base_output, "state")
        checkpoint_path = checkpoint_path or file_config.get("checkpoint_path", "/tmp/skdr/checkpoints")
        
        trigger_seconds = spark_config.get("trigger_interval_seconds", 60)
        
        logger.info("Starting SKDR Streaming Pipeline")
        logger.info(f"  Consensus output: {consensus_path}")
        logger.info(f"  Alerts output: {alerts_path}")
        logger.info(f"  State path: {state_path}")
        
        # Create claims stream
        claims_df = self.create_claims_stream()
        
        # Aggregate into consensus snapshots
        consensus_df = self.aggregate_consensus(claims_df)
        
        # Write consensus snapshots to parquet
        consensus_query = consensus_df.writeStream \
            .format("parquet") \
            .outputMode("append") \
            .option("path", consensus_path) \
            .option("checkpointLocation", os.path.join(checkpoint_path, "consensus")) \
            .partitionBy("event_date") \
            .trigger(processingTime=f"{trigger_seconds} seconds") \
            .queryName("consensus_snapshots") \
            .start()
        
        self._queries.append(consensus_query)
        
        # Process for drift detection
        drift_batch_fn = self.create_drift_detection_batch_fn(state_path, alerts_path)
        
        drift_query = consensus_df.writeStream \
            .foreachBatch(drift_batch_fn) \
            .option("checkpointLocation", os.path.join(checkpoint_path, "drift")) \
            .trigger(processingTime=f"{trigger_seconds} seconds") \
            .queryName("drift_detection") \
            .start()
        
        self._queries.append(drift_query)
        
        # Optional console output for debugging
        if write_to_console:
            console_query = consensus_df.writeStream \
                .format("console") \
                .outputMode("append") \
                .option("truncate", False) \
                .trigger(processingTime=f"{trigger_seconds} seconds") \
                .queryName("debug_output") \
                .start()
            
            self._queries.append(console_query)
        
        logger.info(f"Started {len(self._queries)} streaming queries")
        return self._queries
    
    def await_termination(self, timeout: Optional[int] = None):
        """Wait for streaming queries to complete."""
        for query in self._queries:
            query.awaitTermination(timeout)
    
    def stop(self):
        """Stop all streaming queries."""
        for query in self._queries:
            try:
                query.stop()
            except Exception as e:
                logger.warning(f"Error stopping query: {e}")
        
        self._queries.clear()
        self.spark.stop()
        logger.info("Stopped streaming pipeline")
    
    def get_status(self) -> List[Dict]:
        """Get status of all queries."""
        return [
            {
                "name": q.name,
                "id": str(q.id),
                "is_active": q.isActive,
                "status": q.status
            }
            for q in self._queries
        ]


def main():
    """Main entry point for the streaming pipeline job."""
    parser = argparse.ArgumentParser(
        description="SKDR Streaming Pipeline Job"
    )
    parser.add_argument(
        "--config", "-c",
        default="config/settings.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--consensus-output",
        help="Output path for consensus snapshots"
    )
    parser.add_argument(
        "--alerts-output",
        help="Output path for drift alerts"
    )
    parser.add_argument(
        "--console",
        action="store_true",
        help="Also output to console (debugging)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    logger.info("=" * 60)
    logger.info("SKDR Streaming Pipeline Job Starting")
    logger.info("=" * 60)
    
    config = load_config(args.config)
    pipeline = SKDRStreamingPipeline(config)
    
    try:
        pipeline.start(
            consensus_output_path=args.consensus_output,
            alerts_output_path=args.alerts_output,
            write_to_console=args.console
        )
        pipeline.await_termination()
    except KeyboardInterrupt:
        logger.info("Pipeline stopped by user")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
