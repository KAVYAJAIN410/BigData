"""
Unit Tests for Drift Detection Module
=====================================

Tests for:
- DriftThresholds
- ConsensusComparator
- AlertGenerator
- FreshnessComputer

Author: SKDR Team
"""

import pytest
import sys
import os
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="module")
def spark():
    """Create SparkSession for tests."""
    from pyspark.sql import SparkSession
    
    spark = SparkSession.builder \
        .appName("SKDR_DriftTests") \
        .master("local[2]") \
        .config("spark.sql.shuffle.partitions", "2") \
        .config("spark.ui.enabled", "false") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    yield spark
    spark.stop()


class TestDriftThresholds:
    """Tests for DriftThresholds class."""
    
    def test_default_thresholds(self):
        """Test default threshold values."""
        from src.drift.drift_detection import DriftThresholds
        
        thresholds = DriftThresholds()
        
        assert thresholds.consensus_threshold == 0.7
        assert thresholds.flip_threshold == 0.3
        assert thresholds.source_count_threshold == 5
    
    def test_custom_thresholds(self):
        """Test custom threshold values."""
        from src.drift.drift_detection import DriftThresholds
        
        thresholds = DriftThresholds(
            consensus_threshold=0.8,
            flip_threshold=0.5,
            source_count_threshold=10
        )
        
        assert thresholds.consensus_threshold == 0.8
        assert thresholds.flip_threshold == 0.5
        assert thresholds.source_count_threshold == 10
    
    def test_from_config(self):
        """Test creating thresholds from config dict."""
        from src.drift.drift_detection import DriftThresholds
        
        config = {
            "drift": {
                "consensus_threshold": 0.6,
                "flip_threshold": 0.4,
                "source_count_threshold": 3
            }
        }
        
        thresholds = DriftThresholds.from_config(config)
        
        assert thresholds.consensus_threshold == 0.6
        assert thresholds.flip_threshold == 0.4
        assert thresholds.source_count_threshold == 3


class TestConsensusComparator:
    """Tests for ConsensusComparator class."""
    
    @pytest.fixture
    def comparator(self):
        """Create ConsensusComparator instance."""
        from src.drift.drift_detection import ConsensusComparator, DriftThresholds
        
        thresholds = DriftThresholds(
            consensus_threshold=0.7,
            flip_threshold=0.3,
            source_count_threshold=3
        )
        return ConsensusComparator(thresholds)
    
    @pytest.fixture
    def sample_consensus_dfs(self, spark):
        """Create sample current and previous consensus DataFrames."""
        from pyspark.sql.types import (
            StructType, StructField, StringType, IntegerType,
            DoubleType, TimestampType, ArrayType, DateType
        )
        
        schema = StructType([
            StructField("snapshot_id", StringType()),
            StructField("window_start", TimestampType()),
            StructField("window_end", TimestampType()),
            StructField("entity", StringType()),
            StructField("entity_type", StringType()),
            StructField("attribute", StringType()),
            StructField("claim_value", StringType()),
            StructField("claim_type", StringType()),
            StructField("num_sources", IntegerType()),
            StructField("consensus_pct", DoubleType()),
            StructField("sources", ArrayType(StringType())),
            StructField("created_at", TimestampType()),
            StructField("event_date", DateType())
        ])
        
        now = datetime.utcnow()
        prev_time = now - timedelta(hours=1)
        
        # Previous consensus: Tim Cook is CEO
        previous_data = [(
            "snap-prev",
            prev_time - timedelta(hours=1),
            prev_time,
            "Tim Cook",
            "PERSON",
            "role",
            "CEO of Apple",
            "leadership",
            5,
            0.8,
            ["src1", "src2", "src3", "src4", "src5"],
            prev_time,
            prev_time.date()
        )]
        
        # Current consensus: Tim Cook is Chairman (drift!)
        current_data = [(
            "snap-curr",
            prev_time,
            now,
            "Tim Cook",
            "PERSON",
            "role",
            "Chairman of Apple",
            "leadership",
            6,
            0.75,
            ["src1", "src2", "src3", "src6", "src7", "src8"],
            now,
            now.date()
        )]
        
        previous_df = spark.createDataFrame(previous_data, schema)
        current_df = spark.createDataFrame(current_data, schema)
        
        return current_df, previous_df
    
    def test_detect_drift_when_claim_changes(self, comparator, sample_consensus_dfs, spark):
        """Test that drift is detected when claim changes."""
        from pyspark.sql import functions as F
        
        current_df, previous_df = sample_consensus_dfs
        
        # Compare snapshots
        comparison = comparator.compare_snapshots(current_df, previous_df)
        
        # Should detect the claim changed
        row = comparison.collect()[0]
        assert row.old_claim == "CEO of Apple"
        assert row.new_claim == "Chairman of Apple"
    
    def test_no_drift_when_claim_same(self, comparator, spark):
        """Test that no drift is detected when claim stays same."""
        from pyspark.sql.types import (
            StructType, StructField, StringType, IntegerType,
            DoubleType, TimestampType, ArrayType, DateType
        )
        
        schema = StructType([
            StructField("snapshot_id", StringType()),
            StructField("window_start", TimestampType()),
            StructField("window_end", TimestampType()),
            StructField("entity", StringType()),
            StructField("entity_type", StringType()),
            StructField("attribute", StringType()),
            StructField("claim_value", StringType()),
            StructField("claim_type", StringType()),
            StructField("num_sources", IntegerType()),
            StructField("consensus_pct", DoubleType()),
            StructField("sources", ArrayType(StringType())),
            StructField("created_at", TimestampType()),
            StructField("event_date", DateType())
        ])
        
        now = datetime.utcnow()
        prev_time = now - timedelta(hours=1)
        
        # Same claim in both windows
        data = [(
            "snap",
            prev_time,
            now,
            "Tim Cook",
            "PERSON",
            "role",
            "CEO of Apple",  # Same claim
            "leadership",
            5,
            0.8,
            ["src1", "src2", "src3", "src4", "src5"],
            now,
            now.date()
        )]
        
        current_df = spark.createDataFrame(data, schema)
        previous_df = spark.createDataFrame(data, schema)
        
        # Compare and detect
        comparison = comparator.compare_snapshots(current_df, previous_df)
        drifts = comparator.detect_drifts(comparison)
        
        # Should not detect drift (same claim)
        assert drifts.count() == 0
    
    def test_drift_requires_threshold(self, spark):
        """Test that drift detection requires meeting thresholds."""
        from src.drift.drift_detection import ConsensusComparator, DriftThresholds
        from pyspark.sql.types import (
            StructType, StructField, StringType, IntegerType,
            DoubleType, TimestampType, ArrayType, DateType
        )
        
        # High thresholds that won't be met
        thresholds = DriftThresholds(
            consensus_threshold=0.95,  # Very high
            flip_threshold=0.5,
            source_count_threshold=10  # High source requirement
        )
        comparator = ConsensusComparator(thresholds)
        
        schema = StructType([
            StructField("snapshot_id", StringType()),
            StructField("window_start", TimestampType()),
            StructField("window_end", TimestampType()),
            StructField("entity", StringType()),
            StructField("entity_type", StringType()),
            StructField("attribute", StringType()),
            StructField("claim_value", StringType()),
            StructField("claim_type", StringType()),
            StructField("num_sources", IntegerType()),
            StructField("consensus_pct", DoubleType()),
            StructField("sources", ArrayType(StringType())),
            StructField("created_at", TimestampType()),
            StructField("event_date", DateType())
        ])
        
        now = datetime.utcnow()
        
        # Low consensus that doesn't meet threshold
        current_data = [(
            "snap",
            now - timedelta(hours=1),
            now,
            "Tim Cook",
            "PERSON",
            "role",
            "Chairman of Apple",
            "leadership",
            3,  # Only 3 sources
            0.6,  # Below 0.95 threshold
            ["src1", "src2", "src3"],
            now,
            now.date()
        )]
        
        previous_data = [(
            "snap",
            now - timedelta(hours=2),
            now - timedelta(hours=1),
            "Tim Cook",
            "PERSON",
            "role",
            "CEO of Apple",
            "leadership",
            5,
            0.8,
            ["src1", "src2", "src3", "src4", "src5"],
            now - timedelta(hours=1),
            now.date()
        )]
        
        current_df = spark.createDataFrame(current_data, schema)
        previous_df = spark.createDataFrame(previous_data, schema)
        
        comparison = comparator.compare_snapshots(current_df, previous_df)
        drifts = comparator.detect_drifts(comparison)
        
        # Should not detect drift (doesn't meet thresholds)
        assert drifts.count() == 0


class TestAlertGenerator:
    """Tests for AlertGenerator class."""
    
    @pytest.fixture
    def generator(self):
        """Create AlertGenerator instance."""
        from src.drift.drift_detection import AlertGenerator
        return AlertGenerator()
    
    def test_generate_alert(self, generator):
        """Test alert generation from drift row."""
        drift_row = {
            "entity": "Tim Cook",
            "attribute": "role",
            "old_claim": "CEO of Apple",
            "new_claim": "Chairman of Apple",
            "old_consensus_pct": 0.8,
            "new_consensus_pct": 0.75,
            "old_num_sources": 5,
            "new_num_sources": 6,
            "old_sources": ["src1", "src2", "src3", "src4", "src5"],
            "new_sources": ["src1", "src2", "src3", "src6", "src7", "src8"],
            "sources_switched": ["src6", "src7", "src8"],
            "num_sources_switched": 3,
            "window_start": datetime.utcnow() - timedelta(hours=1),
            "window_end": datetime.utcnow()
        }
        
        alert = generator.generate_alert(drift_row)
        
        assert alert.entity == "Tim Cook"
        assert alert.attribute == "role"
        assert alert.old_claim == "CEO of Apple"
        assert alert.new_claim == "Chairman of Apple"
        assert alert.num_sources_switched == 3
        assert 0 < alert.confidence_score <= 1
        assert alert.justification is not None
    
    def test_alert_has_required_fields(self, generator):
        """Test that alert has all required fields."""
        drift_row = {
            "entity": "Test Entity",
            "attribute": "role",
            "old_claim": "Old Value",
            "new_claim": "New Value",
            "old_consensus_pct": 0.8,
            "new_consensus_pct": 0.9,
            "old_num_sources": 5,
            "new_num_sources": 8,
            "sources_switched": ["src1", "src2"],
            "num_sources_switched": 2,
            "window_end": datetime.utcnow()
        }
        
        alert = generator.generate_alert(drift_row)
        
        assert alert.alert_id is not None
        assert alert.timestamp is not None
        assert alert.entity is not None
        assert alert.attribute is not None
        assert alert.new_claim is not None
        assert alert.confidence_score is not None
        assert alert.justification is not None
        assert alert.resolved is False
        assert alert.created_at is not None
        assert alert.event_date is not None
    
    def test_alert_to_dict(self, generator):
        """Test alert serialization to dict."""
        drift_row = {
            "entity": "Test",
            "attribute": "role",
            "old_claim": None,
            "new_claim": "New Value",
            "new_consensus_pct": 0.9,
            "new_num_sources": 5,
            "sources_switched": [],
            "num_sources_switched": 0,
            "window_end": datetime.utcnow()
        }
        
        alert = generator.generate_alert(drift_row)
        alert_dict = alert.to_dict()
        
        assert isinstance(alert_dict, dict)
        assert "entity" in alert_dict
        assert "confidence_score" in alert_dict


class TestDriftAlert:
    """Tests for DriftAlert dataclass."""
    
    def test_drift_alert_creation(self):
        """Test creating DriftAlert."""
        from src.drift.drift_detection import DriftAlert
        
        now = datetime.utcnow()
        
        alert = DriftAlert(
            alert_id="test-001",
            timestamp=now,
            entity="Tim Cook",
            attribute="role",
            old_claim="CEO of Apple",
            new_claim="Chairman of Apple",
            old_consensus_pct=0.8,
            new_consensus_pct=0.75,
            num_sources_switched=3,
            sources_switched=["src1", "src2", "src3"],
            confidence_score=0.85,
            justification="Test justification"
        )
        
        assert alert.entity == "Tim Cook"
        assert alert.old_claim == "CEO of Apple"
        assert alert.new_claim == "Chairman of Apple"
        assert alert.resolved is False
    
    def test_drift_alert_to_json(self):
        """Test alert JSON serialization."""
        from src.drift.drift_detection import DriftAlert
        import json
        
        alert = DriftAlert(
            alert_id="test-001",
            timestamp=datetime.utcnow(),
            entity="Tim Cook",
            attribute="role",
            old_claim="CEO",
            new_claim="Chairman",
            old_consensus_pct=0.8,
            new_consensus_pct=0.75,
            num_sources_switched=3,
            sources_switched=["src1"],
            confidence_score=0.85,
            justification="Test"
        )
        
        json_str = alert.to_json()
        parsed = json.loads(json_str)
        
        assert parsed["entity"] == "Tim Cook"
        assert parsed["confidence_score"] == 0.85


class TestFreshnessComputer:
    """Tests for FreshnessComputer class."""
    
    def test_freshness_computation(self, spark):
        """Test freshness calculation."""
        from src.drift.drift_detection import FreshnessComputer
        from pyspark.sql.types import (
            StructType, StructField, StringType, TimestampType, BooleanType,
            DoubleType, IntegerType, ArrayType, DateType
        )
        from pyspark.sql import functions as F
        
        computer = FreshnessComputer(spark, freshness_window_hours=24)
        
        # Create sample alerts
        alerts_schema = StructType([
            StructField("alert_id", StringType()),
            StructField("timestamp", TimestampType()),
            StructField("entity", StringType()),
            StructField("attribute", StringType()),
            StructField("old_claim", StringType()),
            StructField("new_claim", StringType()),
            StructField("old_consensus_pct", DoubleType()),
            StructField("new_consensus_pct", DoubleType()),
            StructField("num_sources_switched", IntegerType()),
            StructField("sources_switched", ArrayType(StringType())),
            StructField("confidence_score", DoubleType()),
            StructField("justification", StringType()),
            StructField("resolved", BooleanType()),
            StructField("created_at", TimestampType()),
            StructField("event_date", DateType())
        ])
        
        now = datetime.utcnow()
        alerts_data = [(
            "alert-001",
            now - timedelta(hours=5),  # 5 hours ago
            "Tim Cook",
            "role",
            "CEO",
            "Chairman",
            0.8,
            0.9,
            3,
            ["src1", "src2", "src3"],
            0.85,
            "Test",
            False,
            now - timedelta(hours=5),
            now.date()
        )]
        
        alerts_df = spark.createDataFrame(alerts_data, alerts_schema)
        
        # Create sample consensus
        consensus_schema = StructType([
            StructField("snapshot_id", StringType()),
            StructField("window_start", TimestampType()),
            StructField("window_end", TimestampType()),
            StructField("entity", StringType()),
            StructField("entity_type", StringType()),
            StructField("attribute", StringType()),
            StructField("claim_value", StringType()),
            StructField("claim_type", StringType()),
            StructField("num_sources", IntegerType()),
            StructField("consensus_pct", DoubleType()),
            StructField("sources", ArrayType(StringType())),
            StructField("created_at", TimestampType()),
            StructField("event_date", DateType())
        ])
        
        consensus_data = [(
            "snap-001",
            now - timedelta(hours=1),
            now,
            "Tim Cook",
            "PERSON",
            "role",
            "Chairman",
            "leadership",
            5,
            0.9,
            ["src1", "src2", "src3", "src4", "src5"],
            now,
            now.date()
        )]
        
        consensus_df = spark.createDataFrame(consensus_data, consensus_schema)
        
        # Compute freshness
        freshness_df = computer.compute_freshness(alerts_df, consensus_df)
        
        assert freshness_df.count() >= 1
        row = freshness_df.filter(F.col("entity") == "Tim Cook").first()
        assert row is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
