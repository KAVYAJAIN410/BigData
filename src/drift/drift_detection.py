"""
Drift Detection Module for SKDR
================================

This module implements consensus drift detection to identify when
the majority of sources change their stated version of a claim.

Components:
- ConsensusComparator: Compares current vs previous consensus
- AlertGenerator: Generates drift alert records
- FreshnessComputer: Computes fact freshness metrics

Author: SKDR Team
"""

import hashlib
import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import json
import uuid

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType,
    DoubleType, TimestampType, ArrayType, DateType, BooleanType
)
from pyspark.sql.window import Window
import yaml

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Alert record schema
DRIFT_ALERT_SCHEMA = StructType([
    StructField("alert_id", StringType(), False),
    StructField("timestamp", TimestampType(), False),
    StructField("entity", StringType(), False),
    StructField("attribute", StringType(), False),
    StructField("old_claim", StringType(), True),
    StructField("new_claim", StringType(), False),
    StructField("old_consensus_pct", DoubleType(), True),
    StructField("new_consensus_pct", DoubleType(), False),
    StructField("num_sources_switched", IntegerType(), False),
    StructField("sources_switched", ArrayType(StringType()), True),
    StructField("confidence_score", DoubleType(), False),
    StructField("justification", StringType(), True),
    StructField("resolved", BooleanType(), False),
    StructField("created_at", TimestampType(), False),
    StructField("event_date", DateType(), False)
])


@dataclass
class DriftAlert:
    """
    Represents a consensus drift alert.
    
    Attributes:
        alert_id: Unique alert identifier
        timestamp: When the drift was detected
        entity: Entity that changed
        attribute: Attribute that changed
        old_claim: Previous dominant claim value
        new_claim: New dominant claim value
        old_consensus_pct: Previous consensus percentage
        new_consensus_pct: New consensus percentage
        num_sources_switched: Number of sources that changed
        sources_switched: List of source names that switched
        confidence_score: Confidence in the drift detection
        justification: Human-readable explanation
        resolved: Whether the alert has been addressed
        created_at: Timestamp when alert was created
        event_date: Date partition key
    """
    alert_id: str
    timestamp: datetime
    entity: str
    attribute: str
    old_claim: Optional[str]
    new_claim: str
    old_consensus_pct: Optional[float]
    new_consensus_pct: float
    num_sources_switched: int
    sources_switched: List[str]
    confidence_score: float
    justification: str
    resolved: bool = False
    created_at: datetime = field(default_factory=datetime.utcnow)
    event_date: str = field(default_factory=lambda: datetime.utcnow().strftime("%Y-%m-%d"))
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        d = asdict(self)
        # Convert datetime objects to strings
        for key in ["timestamp", "created_at"]:
            if isinstance(d[key], datetime):
                d[key] = d[key].isoformat()
        return d
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_dict(cls, data: Dict) -> "DriftAlert":
        """Create DriftAlert from dictionary."""
        # Convert string timestamps back to datetime
        for key in ["timestamp", "created_at"]:
            if isinstance(data.get(key), str):
                data[key] = datetime.fromisoformat(data[key])
        return cls(**data)


def load_config(config_path: str = "config/settings.yaml") -> Dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    paths_to_try = [
        config_path,
        os.path.join(os.path.dirname(__file__), "..", "..", "config", "settings.yaml"),
        "settings.yaml"
    ]
    
    for path in paths_to_try:
        if os.path.exists(path):
            with open(path, "r") as f:
                return yaml.safe_load(f)
    
    logger.warning("Config file not found, using defaults")
    return {}


class DriftThresholds:
    """
    Configuration for drift detection thresholds.
    """
    
    def __init__(
        self,
        consensus_threshold: float = 0.7,
        flip_threshold: float = 0.3,
        source_count_threshold: int = 5
    ):
        """
        Initialize drift thresholds.
        
        Args:
            consensus_threshold: Minimum consensus percentage for new claim (0-1)
            flip_threshold: Minimum fraction of sources that must flip (0-1)
            source_count_threshold: Minimum distinct sources for new claim
        """
        self.consensus_threshold = consensus_threshold
        self.flip_threshold = flip_threshold
        self.source_count_threshold = source_count_threshold
    
    @classmethod
    def from_config(cls, config: Dict) -> "DriftThresholds":
        """Create DriftThresholds from config dictionary."""
        drift_config = config.get("drift", {})
        return cls(
            consensus_threshold=drift_config.get("consensus_threshold", 0.7),
            flip_threshold=drift_config.get("flip_threshold", 0.3),
            source_count_threshold=drift_config.get("source_count_threshold", 5)
        )


class ConsensusComparator:
    """
    Compares current vs previous consensus to detect drift.
    
    Checks conditions:
    1. old_claim != new_claim
    2. new_consensus_pct >= consensus_threshold
    3. sources_flipped >= flip_threshold
    4. source_count >= source_count_threshold
    """
    
    def __init__(self, thresholds: Optional[DriftThresholds] = None):
        """
        Initialize the consensus comparator.
        
        Args:
            thresholds: DriftThresholds configuration
        """
        self.thresholds = thresholds or DriftThresholds()
    
    def get_dominant_claim(
        self,
        consensus_df: DataFrame,
        entity: str,
        attribute: str
    ) -> Optional[Dict]:
        """
        Get the dominant claim for an entity-attribute pair.
        
        Args:
            consensus_df: Consensus snapshot DataFrame
            entity: Entity name
            attribute: Attribute name
            
        Returns:
            Dictionary with dominant claim info or None
        """
        filtered = consensus_df.filter(
            (F.col("entity") == entity) &
            (F.col("attribute") == attribute)
        ).orderBy(F.col("consensus_pct").desc())
        
        row = filtered.first()
        if row:
            return row.asDict()
        return None
    
    def compare_snapshots(
        self,
        current_df: DataFrame,
        previous_df: DataFrame
    ) -> DataFrame:
        """
        Compare current and previous consensus snapshots.
        
        Args:
            current_df: Current window's consensus DataFrame
            previous_df: Previous window's consensus DataFrame
            
        Returns:
            DataFrame with drift comparison results
        """
        # Get dominant claims for current window
        current_dominant = self._get_dominant_claims(current_df)
        
        # Get dominant claims for previous window
        previous_dominant = self._get_dominant_claims(previous_df)
        
        # Join to compare
        comparison = current_dominant.alias("curr").join(
            previous_dominant.alias("prev"),
            (F.col("curr.entity") == F.col("prev.entity")) &
            (F.col("curr.attribute") == F.col("prev.attribute")),
            "left"
        ).select(
            F.col("curr.entity").alias("entity"),
            F.col("curr.attribute").alias("attribute"),
            F.col("prev.claim_value").alias("old_claim"),
            F.col("curr.claim_value").alias("new_claim"),
            F.col("prev.consensus_pct").alias("old_consensus_pct"),
            F.col("curr.consensus_pct").alias("new_consensus_pct"),
            F.col("prev.num_sources").alias("old_num_sources"),
            F.col("curr.num_sources").alias("new_num_sources"),
            F.col("prev.sources").alias("old_sources"),
            F.col("curr.sources").alias("new_sources"),
            F.col("curr.window_start").alias("window_start"),
            F.col("curr.window_end").alias("window_end")
        )
        
        return comparison
    
    def _get_dominant_claims(self, consensus_df: DataFrame) -> DataFrame:
        """
        Extract dominant claim for each (entity, attribute) pair.
        
        Args:
            consensus_df: Consensus snapshot DataFrame
            
        Returns:
            DataFrame with one dominant claim per entity-attribute
        """
        # Window for ranking claims by consensus percentage
        window_spec = Window.partitionBy(
            "entity", "attribute"
        ).orderBy(F.col("consensus_pct").desc())
        
        dominant = consensus_df.withColumn(
            "rank",
            F.row_number().over(window_spec)
        ).filter(F.col("rank") == 1).drop("rank")
        
        return dominant
    
    def detect_drifts(
        self,
        comparison_df: DataFrame
    ) -> DataFrame:
        """
        Detect drifts based on comparison and thresholds.
        
        Args:
            comparison_df: DataFrame from compare_snapshots
            
        Returns:
            DataFrame containing only rows where drift is detected
        """
        # Apply drift detection conditions
        drifts = comparison_df.filter(
            # Condition 1: Claims are different
            (F.col("old_claim").isNull() | (F.col("old_claim") != F.col("new_claim"))) &
            # Condition 2: New consensus meets threshold
            (F.col("new_consensus_pct") >= self.thresholds.consensus_threshold) &
            # Condition 3: Source count meets threshold
            (F.col("new_num_sources") >= self.thresholds.source_count_threshold)
        )
        
        # Calculate sources switched and flip percentage
        drifts = drifts.withColumn(
            "sources_switched",
            F.when(
                F.col("old_sources").isNotNull(),
                F.array_except(F.col("new_sources"), F.col("old_sources"))
            ).otherwise(F.col("new_sources"))
        ).withColumn(
            "num_sources_switched",
            F.size(F.col("sources_switched"))
        ).withColumn(
            "flip_pct",
            F.when(
                F.col("old_num_sources").isNotNull() & (F.col("old_num_sources") > 0),
                F.col("num_sources_switched") / F.col("old_num_sources")
            ).otherwise(1.0)  # New entity-attribute, treat as 100% flip
        )
        
        # Filter by flip threshold (only for existing claims)
        drifts = drifts.filter(
            F.col("old_claim").isNull() |  # New claim
            (F.col("flip_pct") >= self.thresholds.flip_threshold)  # Sufficient flip
        )
        
        return drifts
    
    def detect_drifts_stateful(
        self,
        current_snapshot: DataFrame,
        state_path: str,
        spark: SparkSession
    ) -> DataFrame:
        """
        Detect drifts using stored state.
        
        Args:
            current_snapshot: Current consensus snapshot
            state_path: Path to state storage
            spark: SparkSession instance
            
        Returns:
            DataFrame with detected drifts
        """
        # Try to load previous state
        try:
            previous_df = spark.read.parquet(state_path)
            # Get the most recent snapshot for each entity-attribute
            previous_dominant = self._get_dominant_claims(previous_df)
        except Exception as e:
            logger.info(f"No previous state found: {e}")
            previous_dominant = spark.createDataFrame([], current_snapshot.schema)
        
        # Get current dominant claims
        current_dominant = self._get_dominant_claims(current_snapshot)
        
        # Compare
        comparison = current_dominant.alias("curr").join(
            previous_dominant.alias("prev"),
            (F.col("curr.entity") == F.col("prev.entity")) &
            (F.col("curr.attribute") == F.col("prev.attribute")),
            "left"
        ).select(
            F.col("curr.entity"),
            F.col("curr.attribute"),
            F.col("prev.claim_value").alias("old_claim"),
            F.col("curr.claim_value").alias("new_claim"),
            F.col("prev.consensus_pct").alias("old_consensus_pct"),
            F.col("curr.consensus_pct").alias("new_consensus_pct"),
            F.coalesce(F.col("prev.num_sources"), F.lit(0)).alias("old_num_sources"),
            F.col("curr.num_sources").alias("new_num_sources"),
            F.col("prev.sources").alias("old_sources"),
            F.col("curr.sources").alias("new_sources"),
            F.col("curr.window_start"),
            F.col("curr.window_end")
        )
        
        return self.detect_drifts(comparison)


class AlertGenerator:
    """
    Generates drift alert records from detected drifts.
    """
    
    def __init__(self):
        """Initialize the alert generator."""
        pass
    
    def generate_alert(
        self,
        drift_row: Dict[str, Any]
    ) -> DriftAlert:
        """
        Generate a drift alert from a drift detection row.
        
        Args:
            drift_row: Dictionary with drift detection results
            
        Returns:
            DriftAlert instance
        """
        # Generate unique alert ID
        alert_id = str(uuid.uuid4())[:8]
        
        # Calculate confidence score
        confidence = self._calculate_confidence(drift_row)
        
        # Generate justification
        justification = self._generate_justification(drift_row)
        
        timestamp = drift_row.get("window_end", datetime.utcnow())
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)
        
        return DriftAlert(
            alert_id=alert_id,
            timestamp=timestamp,
            entity=drift_row.get("entity", "Unknown"),
            attribute=drift_row.get("attribute", "Unknown"),
            old_claim=drift_row.get("old_claim"),
            new_claim=drift_row.get("new_claim", "Unknown"),
            old_consensus_pct=drift_row.get("old_consensus_pct"),
            new_consensus_pct=drift_row.get("new_consensus_pct", 0.0),
            num_sources_switched=drift_row.get("num_sources_switched", 0),
            sources_switched=drift_row.get("sources_switched", []),
            confidence_score=confidence,
            justification=justification,
            resolved=False,
            created_at=datetime.utcnow(),
            event_date=datetime.utcnow().strftime("%Y-%m-%d")
        )
    
    def _calculate_confidence(self, drift_row: Dict) -> float:
        """
        Calculate confidence score for the drift detection.
        
        Score is based on:
        - Consensus percentage
        - Number of sources
        - Magnitude of change
        
        Args:
            drift_row: Drift detection row
            
        Returns:
            Confidence score (0-1)
        """
        # Base confidence from new consensus percentage
        consensus_score = drift_row.get("new_consensus_pct", 0.5)
        
        # Source count factor (more sources = higher confidence)
        num_sources = drift_row.get("new_num_sources", 1)
        source_factor = min(num_sources / 10, 1.0)  # Cap at 10 sources
        
        # Change magnitude factor
        old_pct = drift_row.get("old_consensus_pct", 0)
        new_pct = drift_row.get("new_consensus_pct", 0)
        change_factor = min(abs(new_pct - (old_pct or 0)) * 2, 1.0)
        
        # Weighted combination
        confidence = (
            0.5 * consensus_score +
            0.3 * source_factor +
            0.2 * change_factor
        )
        
        return round(confidence, 3)
    
    def _generate_justification(self, drift_row: Dict) -> str:
        """
        Generate human-readable justification for the drift.
        
        Args:
            drift_row: Drift detection row
            
        Returns:
            Justification string
        """
        entity = drift_row.get("entity", "Entity")
        attribute = drift_row.get("attribute", "attribute")
        old_claim = drift_row.get("old_claim", "unknown")
        new_claim = drift_row.get("new_claim", "unknown")
        new_pct = drift_row.get("new_consensus_pct", 0)
        num_sources = drift_row.get("new_num_sources", 0)
        
        if old_claim:
            return (
                f"Consensus changed for {entity}'s {attribute}: "
                f"'{old_claim}' -> '{new_claim}'. "
                f"{num_sources} sources now report new claim with "
                f"{new_pct:.1%} consensus."
            )
        else:
            return (
                f"New consensus established for {entity}'s {attribute}: "
                f"'{new_claim}'. "
                f"{num_sources} sources agree with {new_pct:.1%} consensus."
            )
    
    def generate_alerts_from_df(
        self,
        drifts_df: DataFrame
    ) -> List[DriftAlert]:
        """
        Generate alerts from a DataFrame of drifts.
        
        Args:
            drifts_df: DataFrame with detected drifts
            
        Returns:
            List of DriftAlert instances
        """
        alerts = []
        rows = drifts_df.collect()
        
        for row in rows:
            row_dict = row.asDict()
            alert = self.generate_alert(row_dict)
            alerts.append(alert)
        
        return alerts
    
    def alerts_to_df(
        self,
        spark: SparkSession,
        alerts: List[DriftAlert]
    ) -> DataFrame:
        """
        Convert list of alerts to DataFrame.
        
        Args:
            spark: SparkSession instance
            alerts: List of DriftAlert instances
            
        Returns:
            DataFrame with alert records
        """
        if not alerts:
            return spark.createDataFrame([], DRIFT_ALERT_SCHEMA)
        
        rows = []
        for alert in alerts:
            rows.append((
                alert.alert_id,
                alert.timestamp,
                alert.entity,
                alert.attribute,
                alert.old_claim,
                alert.new_claim,
                alert.old_consensus_pct,
                alert.new_consensus_pct,
                alert.num_sources_switched,
                alert.sources_switched,
                alert.confidence_score,
                alert.justification,
                alert.resolved,
                alert.created_at,
                datetime.strptime(alert.event_date, "%Y-%m-%d").date()
            ))
        
        return spark.createDataFrame(rows, DRIFT_ALERT_SCHEMA)


class FreshnessComputer:
    """
    Computes fact freshness metrics.
    
    Freshness = time since last consensus change or update.
    """
    
    def __init__(
        self,
        spark: SparkSession,
        freshness_window_hours: int = 24
    ):
        """
        Initialize the freshness computer.
        
        Args:
            spark: SparkSession instance
            freshness_window_hours: Window size for freshness computation
        """
        self.spark = spark
        self.freshness_window_hours = freshness_window_hours
    
    def compute_freshness(
        self,
        alerts_df: DataFrame,
        consensus_df: DataFrame
    ) -> DataFrame:
        """
        Compute freshness for each entity-attribute pair.
        
        Freshness = hours since last drift alert or consensus update.
        
        Args:
            alerts_df: DataFrame with drift alerts
            consensus_df: DataFrame with consensus snapshots
            
        Returns:
            DataFrame with freshness metrics
        """
        current_time = F.current_timestamp()
        
        # Get last drift time per entity-attribute
        last_drift = alerts_df.groupBy("entity", "attribute").agg(
            F.max("timestamp").alias("last_drift_time")
        )
        
        # Get last consensus update time
        last_consensus = consensus_df.groupBy("entity", "attribute").agg(
            F.max("created_at").alias("last_consensus_time")
        )
        
        # Combine
        freshness = last_drift.join(
            last_consensus,
            ["entity", "attribute"],
            "full_outer"
        ).select(
            "entity",
            "attribute",
            F.coalesce(
                "last_drift_time",
                "last_consensus_time"
            ).alias("last_update_time")
        ).withColumn(
            "freshness_hours",
            (F.unix_timestamp(current_time) - F.unix_timestamp("last_update_time")) / 3600
        ).withColumn(
            "is_stale",
            F.col("freshness_hours") > self.freshness_window_hours
        ).withColumn(
            "computed_at",
            current_time
        )
        
        return freshness
    
    def get_freshness_for_entity(
        self,
        entity: str,
        alerts_df: DataFrame,
        consensus_df: DataFrame
    ) -> Dict[str, Any]:
        """
        Get freshness metrics for a specific entity.
        
        Args:
            entity: Entity name
            alerts_df: DataFrame with drift alerts
            consensus_df: DataFrame with consensus snapshots
            
        Returns:
            Dictionary with freshness info per attribute
        """
        freshness_df = self.compute_freshness(alerts_df, consensus_df)
        
        entity_freshness = freshness_df.filter(
            F.col("entity") == entity
        ).collect()
        
        result = {
            "entity": entity,
            "attributes": {}
        }
        
        for row in entity_freshness:
            result["attributes"][row.attribute] = {
                "last_update_time": row.last_update_time.isoformat() if row.last_update_time else None,
                "freshness_hours": round(row.freshness_hours, 2) if row.freshness_hours else None,
                "is_stale": row.is_stale
            }
        
        return result
    
    def update_freshness_store(
        self,
        freshness_df: DataFrame,
        output_path: str
    ) -> None:
        """
        Update the freshness store with new metrics.
        
        Args:
            freshness_df: DataFrame with freshness metrics
            output_path: Path to store freshness data
        """
        freshness_df.write \
            .mode("overwrite") \
            .parquet(output_path)
        
        logger.info(f"Updated freshness store at {output_path}")


class DriftDetectionPipeline:
    """
    Complete drift detection pipeline.
    
    Combines:
    - Consensus comparison
    - Alert generation
    - Freshness computation
    """
    
    def __init__(
        self,
        spark: SparkSession,
        config: Optional[Dict] = None
    ):
        """
        Initialize the drift detection pipeline.
        
        Args:
            spark: SparkSession instance
            config: Configuration dictionary
        """
        self.spark = spark
        self.config = config or load_config()
        
        drift_config = self.config.get("drift", {})
        
        self.thresholds = DriftThresholds(
            consensus_threshold=drift_config.get("consensus_threshold", 0.7),
            flip_threshold=drift_config.get("flip_threshold", 0.3),
            source_count_threshold=drift_config.get("source_count_threshold", 5)
        )
        
        self.comparator = ConsensusComparator(self.thresholds)
        self.alert_generator = AlertGenerator()
        self.freshness_computer = FreshnessComputer(
            spark,
            freshness_window_hours=drift_config.get("freshness_window_hours", 24)
        )
    
    def process_batch(
        self,
        current_consensus_path: str,
        previous_consensus_path: str,
        output_path: str
    ) -> Tuple[DataFrame, List[DriftAlert]]:
        """
        Process a batch of consensus snapshots for drift detection.
        
        Args:
            current_consensus_path: Path to current consensus data
            previous_consensus_path: Path to previous consensus data
            output_path: Path for output alerts
            
        Returns:
            Tuple of (alerts DataFrame, alerts list)
        """
        # Load consensus data
        current_df = self.spark.read.parquet(current_consensus_path)
        
        try:
            previous_df = self.spark.read.parquet(previous_consensus_path)
        except Exception:
            logger.info("No previous consensus data found")
            previous_df = self.spark.createDataFrame([], current_df.schema)
        
        # Compare and detect drifts
        comparison_df = self.comparator.compare_snapshots(current_df, previous_df)
        drifts_df = self.comparator.detect_drifts(comparison_df)
        
        # Generate alerts
        alerts = self.alert_generator.generate_alerts_from_df(drifts_df)
        alerts_df = self.alert_generator.alerts_to_df(self.spark, alerts)
        
        # Write alerts
        if alerts:
            alerts_df.write \
                .mode("append") \
                .partitionBy("event_date") \
                .parquet(output_path)
            logger.info(f"Wrote {len(alerts)} drift alerts to {output_path}")
        
        return alerts_df, alerts
    
    def process_streaming_batch(
        self,
        batch_df: DataFrame,
        batch_id: int,
        state_path: str,
        output_path: str
    ) -> List[DriftAlert]:
        """
        Process a streaming micro-batch for drift detection.
        
        Called by foreachBatch in Structured Streaming.
        
        Args:
            batch_df: Current batch DataFrame
            batch_id: Batch ID
            state_path: Path to state storage
            output_path: Path for alert output
            
        Returns:
            List of generated alerts
        """
        if batch_df.count() == 0:
            return []
        
        # Detect drifts using stateful comparison
        drifts_df = self.comparator.detect_drifts_stateful(
            batch_df, state_path, self.spark
        )
        
        # Generate alerts
        alerts = self.alert_generator.generate_alerts_from_df(drifts_df)
        
        if alerts:
            alerts_df = self.alert_generator.alerts_to_df(self.spark, alerts)
            alerts_df.write \
                .mode("append") \
                .partitionBy("event_date") \
                .parquet(output_path)
            logger.info(f"Batch {batch_id}: Generated {len(alerts)} drift alerts")
        
        # Update state with current consensus
        batch_df.write \
            .mode("append") \
            .partitionBy("event_date") \
            .parquet(state_path)
        
        return alerts


def create_drift_detection_udf():
    """
    Create a Spark UDF for drift detection.
    
    Returns:
        UDF function
    """
    @F.udf(returnType=BooleanType())
    def is_drift(
        old_claim: str,
        new_claim: str,
        old_consensus_pct: float,
        new_consensus_pct: float,
        num_sources: int,
        consensus_threshold: float = 0.7,
        source_threshold: int = 5
    ) -> bool:
        """Check if a drift occurred."""
        if old_claim == new_claim:
            return False
        if new_consensus_pct < consensus_threshold:
            return False
        if num_sources < source_threshold:
            return False
        return True
    
    return is_drift


def main():
    """Main entry point for the drift detection module."""
    import argparse
    from pyspark.sql import SparkSession
    
    parser = argparse.ArgumentParser(description="SKDR Drift Detection")
    parser.add_argument(
        "--config", "-c",
        default="config/settings.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--current", required=True,
        help="Path to current consensus data"
    )
    parser.add_argument(
        "--previous",
        help="Path to previous consensus data"
    )
    parser.add_argument(
        "--output", "-o", required=True,
        help="Path for output alerts"
    )
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    spark_config = config.get("spark", {})
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("SKDR_DriftDetection") \
        .master(spark_config.get("master", "local[*]")) \
        .getOrCreate()
    
    # Run drift detection
    pipeline = DriftDetectionPipeline(spark, config)
    
    alerts_df, alerts = pipeline.process_batch(
        current_consensus_path=args.current,
        previous_consensus_path=args.previous or args.current,
        output_path=args.output
    )
    
    print(f"\nDetected {len(alerts)} drifts:\n")
    for alert in alerts:
        print(f"Entity: {alert.entity}")
        print(f"Attribute: {alert.attribute}")
        print(f"Change: {alert.old_claim} -> {alert.new_claim}")
        print(f"Confidence: {alert.confidence_score:.2f}")
        print(f"Justification: {alert.justification}")
        print("-" * 50)
    
    spark.stop()


if __name__ == "__main__":
    main()
