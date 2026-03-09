"""
Flask Freshness API for SKDR
=============================

This module exposes REST endpoints for querying:
- Fact freshness metrics
- Drift alerts
- Current consensus state

Endpoints:
- GET /freshness/<entity> - Get freshness for an entity
- GET /alerts/<entity> - Get recent alerts for an entity
- GET /consensus/<entity>/<attribute> - Get current consensus

Author: SKDR Team
"""

import json
import logging
import os
from datetime import datetime, timedelta
from functools import wraps
from typing import Dict, List, Optional, Any

from flask import Flask, request, jsonify, Response
from pyspark.sql import SparkSession
import yaml

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Flask app
app = Flask(__name__)

# Global references (initialized on startup)
_spark: Optional[SparkSession] = None
_config: Optional[Dict] = None
_data_paths: Dict[str, str] = {}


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


def get_spark() -> SparkSession:
    """Get or create Spark session."""
    global _spark
    if _spark is None:
        config = get_config()
        spark_config = config.get("spark", {})
        
        _spark = SparkSession.builder \
            .appName("SKDR_API") \
            .master(spark_config.get("master", "local[*]")) \
            .config("spark.sql.shuffle.partitions", "4") \
            .getOrCreate()
        
        _spark.sparkContext.setLogLevel("WARN")
        logger.info("Created Spark session for API")
    
    return _spark


def get_config() -> Dict:
    """Get configuration."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def get_data_paths() -> Dict[str, str]:
    """Get data storage paths."""
    global _data_paths
    if not _data_paths:
        config = get_config()
        storage_config = config.get("storage", {})
        file_config = config.get("file_streaming", {})
        
        base_path = storage_config.get("hdfs_base_path", "/tmp/skdr/hive")
        
        _data_paths = {
            "consensus": os.path.join(base_path, "consensus_snapshots"),
            "alerts": os.path.join(base_path, "drift_alerts"),
            "freshness": os.path.join(file_config.get("output_path", "/tmp/skdr/output"), "freshness")
        }
    
    return _data_paths


def api_response(data: Any, status: int = 200) -> Response:
    """
    Create a standard API response.
    
    Args:
        data: Response data
        status: HTTP status code
        
    Returns:
        Flask Response object
    """
    response = {
        "status": "success" if status < 400 else "error",
        "timestamp": datetime.utcnow().isoformat(),
        "data": data
    }
    return Response(
        json.dumps(response, default=str),
        status=status,
        mimetype="application/json"
    )


def api_error(message: str, status: int = 400) -> Response:
    """
    Create an error response.
    
    Args:
        message: Error message
        status: HTTP status code
        
    Returns:
        Flask Response object
    """
    response = {
        "status": "error",
        "timestamp": datetime.utcnow().isoformat(),
        "error": message
    }
    return Response(
        json.dumps(response),
        status=status,
        mimetype="application/json"
    )


def require_spark(f):
    """Decorator to ensure Spark is available."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        try:
            spark = get_spark()
            return f(spark, *args, **kwargs)
        except Exception as e:
            logger.error(f"Spark error: {e}")
            return api_error(f"Service unavailable: {str(e)}", 503)
    return decorated_function


class DataReader:
    """
    Helper class for reading data from storage.
    """
    
    def __init__(self, spark: SparkSession):
        """
        Initialize the data reader.
        
        Args:
            spark: SparkSession instance
        """
        self.spark = spark
        self.paths = get_data_paths()
    
    def get_consensus_for_entity(
        self,
        entity: str,
        attribute: Optional[str] = None
    ) -> List[Dict]:
        """
        Get consensus data for an entity.
        
        Args:
            entity: Entity name
            attribute: Optional attribute filter
            
        Returns:
            List of consensus records
        """
        try:
            df = self.spark.read.parquet(self.paths["consensus"])
            
            # Filter by entity
            df = df.filter(df.entity == entity)
            
            if attribute:
                df = df.filter(df.attribute == attribute)
            
            # Get latest window per entity-attribute
            df = df.orderBy(df.window_end.desc())
            
            # Take top records per attribute
            from pyspark.sql.window import Window
            from pyspark.sql import functions as F
            
            w = Window.partitionBy("entity", "attribute").orderBy(F.col("window_end").desc())
            df = df.withColumn("rank", F.row_number().over(w))
            df = df.filter(F.col("rank") == 1).drop("rank")
            
            return [row.asDict() for row in df.collect()]
        except Exception as e:
            logger.error(f"Error reading consensus data: {e}")
            return []
    
    def get_alerts_for_entity(
        self,
        entity: str,
        hours: int = 24,
        limit: int = 50
    ) -> List[Dict]:
        """
        Get recent alerts for an entity.
        
        Args:
            entity: Entity name
            hours: Hours to look back
            limit: Maximum alerts to return
            
        Returns:
            List of alert records
        """
        try:
            df = self.spark.read.parquet(self.paths["alerts"])
            
            # Filter by entity
            df = df.filter(df.entity == entity)
            
            # Filter by time
            from pyspark.sql import functions as F
            cutoff = datetime.utcnow() - timedelta(hours=hours)
            df = df.filter(df.timestamp >= cutoff)
            
            # Order by timestamp
            df = df.orderBy(F.col("timestamp").desc()).limit(limit)
            
            return [row.asDict() for row in df.collect()]
        except Exception as e:
            logger.error(f"Error reading alerts data: {e}")
            return []
    
    def get_freshness_for_entity(
        self,
        entity: str,
        attribute: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get freshness metrics for an entity.
        
        Freshness = time since last consensus change.
        
        Args:
            entity: Entity name
            attribute: Optional attribute filter
            
        Returns:
            Dictionary with freshness metrics
        """
        try:
            # Get alerts for freshness calculation
            alerts_df = self.spark.read.parquet(self.paths["alerts"])
            alerts_df = alerts_df.filter(alerts_df.entity == entity)
            
            if attribute:
                alerts_df = alerts_df.filter(alerts_df.attribute == attribute)
            
            # Get consensus for last update time
            consensus_df = self.spark.read.parquet(self.paths["consensus"])
            consensus_df = consensus_df.filter(consensus_df.entity == entity)
            
            if attribute:
                consensus_df = consensus_df.filter(consensus_df.attribute == attribute)
            
            from pyspark.sql import functions as F
            
            # Calculate freshness per attribute
            result = {
                "entity": entity,
                "computed_at": datetime.utcnow().isoformat(),
                "attributes": {}
            }
            
            # Get last drift time per attribute
            last_drifts = alerts_df.groupBy("attribute").agg(
                F.max("timestamp").alias("last_drift_time")
            ).collect()
            
            drift_times = {row.attribute: row.last_drift_time for row in last_drifts}
            
            # Get last consensus update time per attribute
            last_consensus = consensus_df.groupBy("attribute").agg(
                F.max("created_at").alias("last_consensus_time"),
                F.first("claim_value").alias("current_claim"),
                F.first("consensus_pct").alias("current_consensus_pct")
            ).collect()
            
            now = datetime.utcnow()
            config = get_config()
            freshness_window = config.get("drift", {}).get("freshness_window_hours", 24)
            
            for row in last_consensus:
                attr = row.attribute
                last_drift = drift_times.get(attr)
                last_update = last_drift or row.last_consensus_time
                
                if last_update:
                    hours_since = (now - last_update).total_seconds() / 3600
                else:
                    hours_since = None
                
                result["attributes"][attr] = {
                    "last_drift_time": last_drift.isoformat() if last_drift else None,
                    "last_consensus_time": row.last_consensus_time.isoformat() if row.last_consensus_time else None,
                    "current_claim": row.current_claim,
                    "current_consensus_pct": row.current_consensus_pct,
                    "freshness_hours": round(hours_since, 2) if hours_since else None,
                    "is_stale": hours_since > freshness_window if hours_since else False
                }
            
            return result
        except Exception as e:
            logger.error(f"Error computing freshness: {e}")
            return {
                "entity": entity,
                "computed_at": datetime.utcnow().isoformat(),
                "error": str(e),
                "attributes": {}
            }


# ============= API Endpoints =============

@app.route("/")
def index():
    """API root endpoint."""
    return api_response({
        "name": "SKDR - Streaming Knowledge Drift Radar API",
        "version": "1.0.0",
        "endpoints": {
            "/freshness/<entity>": "Get freshness metrics for an entity",
            "/alerts/<entity>": "Get recent drift alerts for an entity",
            "/consensus/<entity>/<attribute>": "Get current consensus for entity-attribute"
        }
    })


@app.route("/health")
def health():
    """Health check endpoint."""
    return api_response({"status": "healthy"})


@app.route("/freshness/<entity>")
@require_spark
def get_freshness(spark: SparkSession, entity: str):
    """
    Get freshness metrics for an entity.
    
    Query params:
    - attribute: Optional attribute filter
    
    Returns freshness (time since last consensus change) for the entity.
    """
    attribute = request.args.get("attribute")
    
    reader = DataReader(spark)
    freshness = reader.get_freshness_for_entity(entity, attribute)
    
    if not freshness.get("attributes"):
        return api_error(f"No data found for entity: {entity}", 404)
    
    return api_response(freshness)


@app.route("/alerts/<entity>")
@require_spark
def get_alerts(spark: SparkSession, entity: str):
    """
    Get recent drift alerts for an entity.
    
    Query params:
    - hours: Number of hours to look back (default: 24)
    - limit: Maximum alerts to return (default: 50)
    
    Returns list of drift alerts.
    """
    hours = int(request.args.get("hours", 24))
    limit = int(request.args.get("limit", 50))
    
    reader = DataReader(spark)
    alerts = reader.get_alerts_for_entity(entity, hours, limit)
    
    return api_response({
        "entity": entity,
        "hours_lookback": hours,
        "count": len(alerts),
        "alerts": alerts
    })


@app.route("/consensus/<entity>/<attribute>")
@require_spark
def get_consensus(spark: SparkSession, entity: str, attribute: str):
    """
    Get current consensus state for an entity-attribute pair.
    
    Returns the current dominant claim and consensus percentage.
    """
    reader = DataReader(spark)
    consensus = reader.get_consensus_for_entity(entity, attribute)
    
    if not consensus:
        return api_error(
            f"No consensus data found for entity={entity}, attribute={attribute}",
            404
        )
    
    # Return the most recent consensus
    latest = consensus[0] if consensus else None
    
    return api_response({
        "entity": entity,
        "attribute": attribute,
        "current_claim": latest.get("claim_value") if latest else None,
        "consensus_pct": latest.get("consensus_pct") if latest else None,
        "num_sources": latest.get("num_sources") if latest else None,
        "sources": latest.get("sources") if latest else [],
        "window_start": latest.get("window_start") if latest else None,
        "window_end": latest.get("window_end") if latest else None,
        "full_record": latest
    })


@app.route("/entities")
@require_spark
def list_entities(spark: SparkSession):
    """
    List all tracked entities.
    
    Query params:
    - limit: Maximum entities to return (default: 100)
    
    Returns list of entities with their attributes.
    """
    limit = int(request.args.get("limit", 100))
    paths = get_data_paths()
    
    try:
        from pyspark.sql import functions as F
        
        df = spark.read.parquet(paths["consensus"])
        
        entities = df.groupBy("entity").agg(
            F.collect_set("attribute").alias("attributes"),
            F.count("*").alias("record_count")
        ).orderBy(F.col("record_count").desc()).limit(limit)
        
        result = [row.asDict() for row in entities.collect()]
        
        return api_response({
            "count": len(result),
            "entities": result
        })
    except Exception as e:
        logger.error(f"Error listing entities: {e}")
        return api_error(f"Failed to list entities: {str(e)}", 500)


@app.route("/stats")
@require_spark
def get_stats(spark: SparkSession):
    """
    Get overall system statistics.
    
    Returns counts and metrics about the data.
    """
    paths = get_data_paths()
    
    try:
        from pyspark.sql import functions as F
        
        stats = {}
        
        # Consensus stats
        try:
            consensus_df = spark.read.parquet(paths["consensus"])
            stats["consensus"] = {
                "total_snapshots": consensus_df.count(),
                "unique_entities": consensus_df.select("entity").distinct().count(),
                "unique_attributes": consensus_df.select("attribute").distinct().count()
            }
        except Exception:
            stats["consensus"] = {"error": "No consensus data available"}
        
        # Alert stats
        try:
            alerts_df = spark.read.parquet(paths["alerts"])
            
            last_24h = datetime.utcnow() - timedelta(hours=24)
            recent_alerts = alerts_df.filter(alerts_df.timestamp >= last_24h)
            
            stats["alerts"] = {
                "total_alerts": alerts_df.count(),
                "alerts_last_24h": recent_alerts.count(),
                "unique_entities_with_alerts": alerts_df.select("entity").distinct().count()
            }
        except Exception:
            stats["alerts"] = {"error": "No alerts data available"}
        
        return api_response(stats)
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        return api_error(f"Failed to get stats: {str(e)}", 500)


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return api_error("Endpoint not found", 404)


@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors."""
    return api_error("Internal server error", 500)


def create_app(config: Optional[Dict] = None) -> Flask:
    """
    Create and configure the Flask application.
    
    Args:
        config: Optional configuration dictionary
        
    Returns:
        Configured Flask app
    """
    global _config
    
    if config:
        _config = config
    else:
        _config = load_config()
    
    api_config = _config.get("api", {})
    
    app.config["JSON_SORT_KEYS"] = False
    app.config["DEBUG"] = api_config.get("debug", False)
    
    return app


def main():
    """Main entry point for the API server."""
    import argparse
    
    parser = argparse.ArgumentParser(description="SKDR Freshness API")
    parser.add_argument(
        "--config", "-c",
        default="config/settings.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind to"
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=5000,
        help="Port to listen on"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode"
    )
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    api_config = config.get("api", {})
    
    host = args.host or api_config.get("host", "0.0.0.0")
    port = args.port or api_config.get("port", 5000)
    debug = args.debug or api_config.get("debug", False)
    
    create_app(config)
    
    logger.info(f"Starting SKDR API on {host}:{port}")
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
