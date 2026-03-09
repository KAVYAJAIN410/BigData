"""
Streaming Knowledge Drift Radar (SKDR)
======================================

An end-to-end unsupervised streaming system for detecting knowledge drift
from news article streams.

Modules:
- ingestion: RSS feed ingestion from GDELT
- nlp: Entity and claim extraction using spaCy
- streaming: Spark Structured Streaming for consensus aggregation
- drift: Consensus drift detection
- output: Storage and alerting
- api: Flask REST API for freshness tracking
"""

__version__ = "0.1.0"
__author__ = "SKDR Team"
