#!/usr/bin/env python3
"""
SKDR Full Pipeline Runner
=========================

Orchestrates running all components of the SKDR pipeline:
1. RSS Ingestion
2. Claim Extraction
3. Streaming Aggregation & Drift Detection
4. API Server

Usage:
    python jobs/run_all.py --config config/settings.yaml --components all
    python jobs/run_all.py --components ingestion,extraction

Author: SKDR Team
"""

import argparse
import logging
import multiprocessing
import os
import signal
import sys
import time
from typing import List, Dict
import subprocess

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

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


def run_ingestion(config_path: str):
    """Run the ingestion component."""
    import asyncio
    from src.ingestion.rss_ingestion import IngestionPipeline, load_config
    
    logger.info("Starting Ingestion Component")
    config = load_config(config_path)
    pipeline = IngestionPipeline(config)
    asyncio.run(pipeline.run_continuously())


def run_extraction(config_path: str):
    """Run the extraction component using spark-submit."""
    logger.info("Starting Extraction Component")

    cmd = [
        "spark-submit",
        "--packages",
        "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0",
        "jobs/extraction_job.py",
        "--config",
        config_path
    ]

    subprocess.run(cmd)



def run_streaming(config_path: str):
    """Run the streaming pipeline using spark-submit."""
    logger.info("Starting Streaming Pipeline Component")

    cmd = [
        "spark-submit",
        "--packages",
        "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0",
        "jobs/streaming_pipeline_job.py",
        "--config",
        config_path
    ]

    subprocess.run(cmd)


def run_api(config_path: str):
    """Run the API server component."""
    from src.api.freshness_api import create_app, load_config as load_api_config
    
    logger.info("Starting API Server Component")
    config = load_api_config(config_path)
    api_config = config.get("api", {})
    
    app = create_app(config)
    app.run(
        host=api_config.get("host", "0.0.0.0"),
        port=api_config.get("port", 5000),
        debug=api_config.get("debug", False)
    )


COMPONENTS = {
    "ingestion": run_ingestion,
    "extraction": run_extraction,
    "streaming": run_streaming,
    "api": run_api
}


class ComponentRunner:
    """Manages running multiple components as processes."""
    
    def __init__(self, config_path: str):
        self.config_path = config_path
        self.processes: Dict[str, multiprocessing.Process] = {}
        self._shutdown = False
    
    def start_component(self, name: str) -> bool:
        """Start a component as a subprocess."""
        if name not in COMPONENTS:
            logger.error(f"Unknown component: {name}")
            return False
        
        if name in self.processes and self.processes[name].is_alive():
            logger.warning(f"Component {name} is already running")
            return False
        
        func = COMPONENTS[name]
        process = multiprocessing.Process(
            target=func,
            args=(self.config_path,),
            name=f"skdr_{name}"
        )
        process.start()
        self.processes[name] = process
        logger.info(f"Started component: {name} (PID: {process.pid})")
        return True
    
    def stop_component(self, name: str) -> bool:
        """Stop a running component."""
        if name not in self.processes:
            return False
        
        process = self.processes[name]
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
        
        del self.processes[name]
        logger.info(f"Stopped component: {name}")
        return True
    
    def stop_all(self):
        """Stop all running components."""
        self._shutdown = True
        for name in list(self.processes.keys()):
            self.stop_component(name)
    
    def wait_for_all(self):
        """Wait for all components to finish."""
        try:
            while not self._shutdown and self.processes:
                for name, process in list(self.processes.items()):
                    if not process.is_alive():
                        logger.warning(f"Component {name} terminated unexpectedly")
                        del self.processes[name]
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Received shutdown signal")
            self.stop_all()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="SKDR Full Pipeline Runner"
    )
    parser.add_argument(
        "--config", "-c",
        default="config/settings.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--components",
        default="all",
        help="Comma-separated list of components to run (ingestion,extraction,streaming,api) or 'all'"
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
    logger.info("SKDR Full Pipeline Starting")
    logger.info("=" * 60)
    
    # Parse components
    if args.components.lower() == "all":
        components_to_run = list(COMPONENTS.keys())
    else:
        components_to_run = [c.strip() for c in args.components.split(",")]
    
    logger.info(f"Components to run: {components_to_run}")
    
    # Create runner
    runner = ComponentRunner(args.config)
    
    # Handle signals
    def signal_handler(signum, frame):
        logger.info("Received termination signal")
        runner.stop_all()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Start components
    for component in components_to_run:
        if component in COMPONENTS:
            runner.start_component(component)
            time.sleep(2)  # Stagger starts
    
    # Wait for completion
    runner.wait_for_all()
    
    logger.info("All components stopped")


if __name__ == "__main__":
    main()
