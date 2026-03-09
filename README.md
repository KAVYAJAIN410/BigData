# Streaming Knowledge Drift Radar (SKDR)

A Big Data Analytics pipeline that detects knowledge drift in real-time news streams using Apache Spark Structured Streaming.

## Overview

SKDR continuously:

1. **Ingests** news articles from GDELT RSS feeds
2. **Extracts** entity-linked factual claims using spaCy NLP
3. **Aggregates** claims across sources in 1-hour tumbling windows
4. **Detects** consensus flips when dominant claims change
5. **Alerts** on detected knowledge drift

## Architecture

```
┌──────────────┐     ┌─────────────┐     ┌──────────────────┐
│  GDELT RSS   │────▶│  Ingestion  │────▶│  Kafka/Files     │
│  Feeds       │     │  Pipeline   │     │  Stream          │
└──────────────┘     └─────────────┘     └────────┬─────────┘
                                                   │
                                                   ▼
┌──────────────┐     ┌─────────────┐     ┌──────────────────┐
│  Parquet/    │◀────│  Consensus  │◀────│  Claim           │
│  Hive Tables │     │  Aggregator │     │  Extraction (NLP)│
└──────────────┘     └─────────────┘     └──────────────────┘
        │
        ▼
┌──────────────┐     ┌─────────────┐     ┌──────────────────┐
│  Drift       │────▶│   Alert     │────▶│  Flask REST API  │
│  Detection   │     │   System    │     │  + Dashboards    │
└──────────────┘     └─────────────┘     └──────────────────┘
```

## Project Structure

```
courseProject/
├── config/
│   └── settings.yaml          # Central configuration
├── src/
│   ├── ingestion/
│   │   └── rss_ingestion.py   # GDELT RSS fetcher
│   ├── nlp/
│   │   └── claim_extraction.py # Entity & claim extraction
│   ├── streaming/
│   │   └── consensus_aggregation.py # Spark Streaming
│   ├── drift/
│   │   └── drift_detection.py # Drift detection logic
│   ├── output/
│   │   └── storage_and_alerts.py # Storage & alerting
│   └── api/
│       └── freshness_api.py   # Flask REST API
├── jobs/
│   ├── run_all.py             # Main orchestrator
│   ├── ingestion_job.py       # Ingestion spark-submit
│   ├── extraction_job.py      # Extraction spark-submit
│   └── streaming_pipeline_job.py # Full pipeline
├── tests/
│   ├── test_claim_extraction.py
│   ├── test_consensus_aggregation.py
│   └── test_drift_detection.py
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites

- Python 3.8+
- Apache Spark 3.3+
- Java 8 or 11

### Setup

```bash
# Clone repository
cd courseProject

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

brew install kafka

# Download spaCy model
python -m spacy download en_core_web_sm
```

## Configuration

Edit `config/settings.yaml` to customize:

```yaml
gdelt:
  rss_url: "http://feeds.gdeltproject.org/..."
  poll_interval_seconds: 300

spark:
  app_name: "SKDR"
  master: "local[*]"
  checkpoint_location: "./checkpoints"

drift:
  consensus_threshold: 0.7
  flip_threshold: 0.3
  source_count_threshold: 5

alerting:
  handlers: ["console", "file"]
```

## Running the Pipeline

### Full Pipeline (Recommended)

```bash
# Start all components
python jobs/run_all.py
```

### Individual Components

```bash
# Ingestion only
spark-submit jobs/ingestion_job.py

# Extraction only
spark-submit jobs/extraction_job.py

# Full streaming pipeline
spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.3.0 \
    jobs/streaming_pipeline_job.py
```

### Flask API

```bash
# Start API server
python -m src.api.freshness_api
```

## API Endpoints

| Endpoint                          | Method | Description                      |
| --------------------------------- | ------ | -------------------------------- |
| `/health`                         | GET    | Health check                     |
| `/freshness/<entity>`             | GET    | Get freshness metrics for entity |
| `/alerts/<entity>`                | GET    | Get drift alerts for entity      |
| `/consensus/<entity>/<attribute>` | GET    | Get current consensus            |

### Example Requests

```bash
# Get freshness for Tim Cook
curl http://localhost:5000/freshness/Tim%20Cook

# Get alerts for Apple
curl http://localhost:5000/alerts/Apple

# Get consensus on leadership
curl http://localhost:5000/consensus/Tim%20Cook/role
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_drift_detection.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Key Concepts

### Claim Extraction

SKDR extracts four types of claims:

- **Leadership**: "X is CEO of Y"
- **Acquisitions**: "X acquired Y"
- **Status**: "X announced/launched/reported Z"
- **Partnerships**: "X partnered with Y"

### Consensus Aggregation

Claims are aggregated in 1-hour tumbling windows:

- Multiple sources reporting same claim increase consensus
- Consensus percentage = sources_agreeing / total_sources

### Drift Detection

Drift is detected when:

1. Previous consensus had claim A with ≥ 70% agreement
2. New consensus has claim B with ≥ 70% agreement
3. Consensus drop for A is ≥ 30%
4. Both A and B have ≥ 5 supporting sources

## Functional Requirements

| ID  | Requirement                     | Implementation             |
| --- | ------------------------------- | -------------------------- |
| FR1 | Ingest GDELT RSS every 5 min    | `rss_ingestion.py`         |
| FR2 | Extract entities with spaCy     | `claim_extraction.py`      |
| FR3 | Build entity-linked claims      | `ClaimTemplateEngine`      |
| FR4 | Aggregate with Spark Streaming  | `consensus_aggregation.py` |
| FR5 | Detect consensus flips          | `drift_detection.py`       |
| FR6 | Generate drift alerts           | `AlertGenerator`           |
| FR7 | Store in Hive + dispatch alerts | `storage_and_alerts.py`    |
| FR8 | Expose via REST API             | `freshness_api.py`         |

## Non-Functional Requirements

- **Latency**: < 30 seconds from article to drift detection
- **Scalability**: Handles multiple RSS feeds concurrently
- **Reliability**: Checkpointing for fault tolerance
- **Extensibility**: Modular design for adding new claim types

## License

This project is for educational purposes as part of the Big Data course.

## Authors

Big Data Course Project Team
