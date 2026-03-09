#!/usr/bin/env python3
"""
SKDR Ingestion Job
==================

Spark-submit entrypoint for the RSS ingestion pipeline.
This job continuously fetches news articles from GDELT RSS feeds,
processes them, and writes to Kafka or filesystem.

Usage:
    python jobs/ingestion_job.py --config config/settings.yaml
    
Or via spark-submit:
    spark-submit --py-files src.zip jobs/ingestion_job.py --config config/settings.yaml

Author: SKDR Team
"""

import argparse
import asyncio
import logging
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestion.rss_ingestion import (
    IngestionPipeline,
    load_config
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point for the ingestion job."""
    parser = argparse.ArgumentParser(
        description="SKDR Ingestion Job - Fetch news from GDELT RSS feeds"
    )
    parser.add_argument(
        "--config", "-c",
        default="config/settings.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run only one ingestion cycle"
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
    logger.info("SKDR Ingestion Job Starting")
    logger.info("=" * 60)
    
    try:
        config = load_config(args.config)
        pipeline = IngestionPipeline(config)
        
        if args.once:
            logger.info("Running single ingestion cycle")
            count = asyncio.run(pipeline.run_once())
            logger.info(f"Ingested {count} articles")
        else:
            logger.info("Running continuous ingestion")
            asyncio.run(pipeline.run_continuously())
            
    except KeyboardInterrupt:
        logger.info("Ingestion stopped by user")
    except Exception as e:
        logger.error(f"Ingestion job failed: {e}")
        raise


if __name__ == "__main__":
    main()
