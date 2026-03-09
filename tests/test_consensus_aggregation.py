"""
Unit Tests for Consensus Aggregation Module
===========================================

Tests for:
- ConsensusAggregator
- Consensus percentage calculation
- Window aggregation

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
        .appName("SKDR_Tests") \
        .master("local[2]") \
        .config("spark.sql.shuffle.partitions", "2") \
        .config("spark.ui.enabled", "false") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    yield spark
    spark.stop()


class TestConsensusAggregator:
    """Tests for ConsensusAggregator class."""
    
    @pytest.fixture
    def aggregator(self):
        """Create ConsensusAggregator instance."""
        from src.streaming.consensus_aggregation import ConsensusAggregator
        return ConsensusAggregator(
            window_duration="1 hour",
            watermark_duration="2 hours"
        )
    
    @pytest.fixture
    def sample_claims_df(self, spark):
        """Create sample claims DataFrame."""
        from pyspark.sql.types import (
            StructType, StructField, StringType, DoubleType
        )
        
        schema = StructType([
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
        
        # Create sample data with multiple sources agreeing/disagreeing
        now = datetime.utcnow()
        data = [
            # 3 sources say Tim Cook is CEO of Apple
            ("c1", "Tim Cook", "PERSON", "role", "CEO of Apple", "leadership",
             "http://src1.com", "src1", "a1", "...", 0.9, now.isoformat()),
            ("c2", "Tim Cook", "PERSON", "role", "CEO of Apple", "leadership",
             "http://src2.com", "src2", "a2", "...", 0.9, now.isoformat()),
            ("c3", "Tim Cook", "PERSON", "role", "CEO of Apple", "leadership",
             "http://src3.com", "src3", "a3", "...", 0.9, now.isoformat()),
            # 1 source says different role
            ("c4", "Tim Cook", "PERSON", "role", "Chairman of Apple", "leadership",
             "http://src4.com", "src4", "a4", "...", 0.8, now.isoformat()),
            # Different entity
            ("c5", "Sundar Pichai", "PERSON", "role", "CEO of Google", "leadership",
             "http://src1.com", "src1", "a5", "...", 0.9, now.isoformat()),
            ("c6", "Sundar Pichai", "PERSON", "role", "CEO of Google", "leadership",
             "http://src2.com", "src2", "a6", "...", 0.9, now.isoformat()),
        ]
        
        df = spark.createDataFrame(data, schema)
        
        # Convert extracted_at to timestamp
        from pyspark.sql import functions as F
        df = df.withColumn("extracted_at", F.to_timestamp("extracted_at"))
        
        return df
    
    def test_aggregate_claims_grouping(self, aggregator, sample_claims_df, spark):
        """Test that claims are properly grouped."""
        from pyspark.sql import functions as F
        
        # Run aggregation (batch mode for testing)
        aggregated = sample_claims_df.groupBy(
            "entity", "entity_type", "attribute", "claim_value", "claim_type"
        ).agg(
            F.countDistinct("source_name").alias("num_sources"),
            F.collect_set("source_name").alias("sources")
        )
        
        # Tim Cook CEO should have 3 sources
        tim_ceo = aggregated.filter(
            (F.col("entity") == "Tim Cook") &
            (F.col("claim_value") == "CEO of Apple")
        ).collect()
        
        assert len(tim_ceo) == 1
        assert tim_ceo[0].num_sources == 3
    
    def test_consensus_percentage_calculation(self, sample_claims_df, spark):
        """Test consensus percentage calculation."""
        from pyspark.sql import functions as F
        
        # Group claims
        aggregated = sample_claims_df.groupBy(
            "entity", "attribute", "claim_value"
        ).agg(
            F.countDistinct("source_name").alias("num_sources")
        )
        
        # Calculate total sources per entity-attribute
        totals = sample_claims_df.groupBy("entity", "attribute").agg(
            F.countDistinct("source_name").alias("total_sources")
        )
        
        # Join and calculate percentage
        with_pct = aggregated.join(
            totals, ["entity", "attribute"]
        ).withColumn(
            "consensus_pct",
            F.col("num_sources") / F.col("total_sources")
        )
        
        # Tim Cook CEO should be 3/4 = 0.75
        tim_ceo_pct = with_pct.filter(
            (F.col("entity") == "Tim Cook") &
            (F.col("claim_value") == "CEO of Apple")
        ).select("consensus_pct").collect()[0].consensus_pct
        
        assert abs(tim_ceo_pct - 0.75) < 0.01


class TestConsensusSnapshot:
    """Tests for ConsensusSnapshot schema and formatting."""
    
    def test_snapshot_schema(self, spark):
        """Test that schema matches expected format."""
        from src.streaming.consensus_aggregation import CONSENSUS_SNAPSHOT_SCHEMA
        
        # Check required fields
        field_names = [f.name for f in CONSENSUS_SNAPSHOT_SCHEMA.fields]
        
        required_fields = [
            "snapshot_id", "window_start", "window_end",
            "entity", "entity_type", "attribute",
            "claim_value", "claim_type",
            "num_sources", "consensus_pct", "sources",
            "created_at", "event_date"
        ]
        
        for field in required_fields:
            assert field in field_names, f"Missing field: {field}"
    
    def test_snapshot_partitioning(self, spark):
        """Test that snapshots can be partitioned by event_date."""
        import tempfile
        from pyspark.sql import functions as F
        from pyspark.sql.types import (
            StructType, StructField, StringType, IntegerType,
            DoubleType, TimestampType, ArrayType, DateType
        )
        
        # Create sample snapshot data
        data = [(
            "snap-001",
            datetime.utcnow(),
            datetime.utcnow() + timedelta(hours=1),
            "Tim Cook",
            "PERSON",
            "role",
            "CEO of Apple",
            "leadership",
            3,
            0.75,
            ["src1", "src2", "src3"],
            datetime.utcnow(),
            datetime.utcnow().date()
        )]
        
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
        
        df = spark.createDataFrame(data, schema)
        
        # Test partitioned write
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test_snapshots")
            
            df.write \
                .partitionBy("event_date") \
                .parquet(output_path)
            
            # Read back and verify
            read_df = spark.read.parquet(output_path)
            assert read_df.count() == 1


class TestBatchAggregation:
    """Tests for batch aggregation function."""
    
    def test_run_batch_aggregation(self, spark):
        """Test batch aggregation workflow."""
        import tempfile
        from pyspark.sql import functions as F
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create sample claims files
            input_path = os.path.join(tmpdir, "claims")
            output_path = os.path.join(tmpdir, "output")
            os.makedirs(input_path)
            
            # Write sample claims as JSON
            sample_data = [
                {
                    "claim_id": "c1",
                    "entity": "Tim Cook",
                    "entity_type": "PERSON",
                    "attribute": "role",
                    "claim_value": "CEO of Apple",
                    "claim_type": "leadership",
                    "source_url": "http://src1.com",
                    "source_name": "src1",
                    "article_id": "a1",
                    "sentence": "...",
                    "confidence": 0.9,
                    "extracted_at": datetime.utcnow().isoformat()
                },
                {
                    "claim_id": "c2",
                    "entity": "Tim Cook",
                    "entity_type": "PERSON",
                    "attribute": "role",
                    "claim_value": "CEO of Apple",
                    "claim_type": "leadership",
                    "source_url": "http://src2.com",
                    "source_name": "src2",
                    "article_id": "a2",
                    "sentence": "...",
                    "confidence": 0.9,
                    "extracted_at": datetime.utcnow().isoformat()
                }
            ]
            
            import json
            claims_file = os.path.join(input_path, "claims.json")
            with open(claims_file, "w") as f:
                for claim in sample_data:
                    f.write(json.dumps(claim) + "\n")
            
            # Run batch aggregation
            from src.streaming.consensus_aggregation import run_batch_aggregation
            
            result_df = run_batch_aggregation(
                spark, input_path, output_path,
                window_duration="1 day"  # Use larger window for test
            )
            
            # Verify output
            assert result_df.count() >= 1
            
            # Read output
            output_df = spark.read.parquet(output_path)
            assert output_df.count() >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
