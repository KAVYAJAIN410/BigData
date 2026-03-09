"""
SKDR Demo Script
================

Demonstrates the core functionality of the Streaming Knowledge Drift Radar
without requiring external services (Kafka, GDELT, Hive).

Run with: python demo.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from datetime import datetime, timedelta
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *

# Sample news articles (simulating GDELT feed)
SAMPLE_ARTICLES = [
    {
        "article_id": "art-001",
        "url": "https://news1.example.com/tech/apple-ceo",
        "title": "Tim Cook remains CEO of Apple",
        "text": "Tim Cook continues to lead Apple Inc. as Chief Executive Officer. The company reported strong quarterly earnings under his leadership.",
        "source_name": "TechNews Daily",
        "published_at": datetime.utcnow() - timedelta(hours=2)
    },
    {
        "article_id": "art-002", 
        "url": "https://news2.example.com/business/apple",
        "title": "Apple CEO Tim Cook announces new products",
        "text": "Tim Cook, the CEO of Apple, unveiled new iPhone models at today's event. Apple continues to innovate under Cook's leadership.",
        "source_name": "Business Wire",
        "published_at": datetime.utcnow() - timedelta(hours=1)
    },
    {
        "article_id": "art-003",
        "url": "https://news3.example.com/tech/microsoft",
        "title": "Satya Nadella leads Microsoft transformation",
        "text": "Microsoft CEO Satya Nadella discussed the company's AI strategy. Under Nadella's leadership, Microsoft has embraced cloud computing.",
        "source_name": "Tech Chronicle",
        "published_at": datetime.utcnow() - timedelta(minutes=30)
    },
    {
        "article_id": "art-004",
        "url": "https://news4.example.com/acquisitions",
        "title": "Google acquires AI startup",
        "text": "Alphabet's Google has acquired DeepMind. The acquisition strengthens Google's artificial intelligence capabilities.",
        "source_name": "Merger Weekly",
        "published_at": datetime.utcnow() - timedelta(minutes=45)
    },
    {
        "article_id": "art-005",
        "url": "https://news5.example.com/tech/apple-ceo",
        "title": "Tim Cook speaks at conference",
        "text": "Apple CEO Tim Cook addressed privacy concerns at the tech summit. Cook emphasized Apple's commitment to user privacy.",
        "source_name": "Privacy Today",
        "published_at": datetime.utcnow() - timedelta(minutes=20)
    }
]

def run_demo():
    """Run the SKDR demonstration."""
    print("=" * 70)
    print("STREAMING KNOWLEDGE DRIFT RADAR (SKDR) - DEMO")
    print("=" * 70)
    print()
    
    # =========================================================================
    # STEP 1: Initialize NLP Components
    # =========================================================================
    print("[STEP 1] Initializing NLP components...")
    from src.nlp.claim_extraction import EntityExtractor, ClaimTemplateEngine, ClaimNormalizer
    
    entity_extractor = EntityExtractor()
    claim_engine = ClaimTemplateEngine(entity_extractor=entity_extractor)
    claim_normalizer = ClaimNormalizer()
    
    print("  ✓ spaCy model loaded (en_core_web_sm)")
    print("  ✓ Claim templates initialized")
    print()
    
    # =========================================================================
    # STEP 2: Extract Entities from Sample Articles
    # =========================================================================
    print("[STEP 2] Extracting entities from sample articles...")
    print("-" * 70)
    
    all_claims = []
    
    for article in SAMPLE_ARTICLES:
        print(f"\n  Article: {article['title'][:50]}...")
        print(f"  Source: {article['source_name']}")
        
        # Extract entities
        entities = entity_extractor.extract_entities(article['text'])
        print(f"  Entities found: {len(entities)}")
        
        for entity in entities[:3]:  # Show first 3
            print(f"    - {entity.text} ({entity.entity_type})")
        
        # Extract claims using templates
        source_info = {
            "source_url": article['url'],
            "source_name": article['source_name'],
            "article_id": article['article_id']
        }
        claims = claim_engine.extract_claims_from_text(
            text=article['text'],
            source_info=source_info
        )
        
        print(f"  Claims extracted: {len(claims)}")
        for claim in claims:
            normalized = claim_normalizer.normalize_claim(claim)
            all_claims.append(normalized)
            print(f"    → {claim.entity}: {claim.claim_value}")
    
    print("-" * 70)
    print(f"\nTotal claims extracted: {len(all_claims)}")
    print()
    
    # =========================================================================
    # STEP 3: Aggregate Claims with Spark
    # =========================================================================
    print("[STEP 3] Aggregating claims with Spark...")
    
    spark = SparkSession.builder \
        .appName("SKDR_Demo") \
        .master("local[2]") \
        .config("spark.ui.enabled", "false") \
        .config("spark.sql.shuffle.partitions", "2") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    
    # Convert claims to DataFrame
    claims_data = []
    for claim in all_claims:
        # Handle extracted_at which might be string or datetime
        if hasattr(claim.extracted_at, 'isoformat'):
            extracted_at = claim.extracted_at.isoformat()
        elif claim.extracted_at:
            extracted_at = str(claim.extracted_at)
        else:
            extracted_at = datetime.utcnow().isoformat()
            
        claims_data.append({
            "claim_id": claim.claim_id,
            "entity": claim.entity,
            "entity_type": claim.entity_type,
            "attribute": claim.attribute,
            "claim_value": claim.claim_value,
            "claim_type": claim.claim_type,
            "source_name": claim.source_name,
            "source_url": claim.source_url,
            "confidence": claim.confidence,
            "extracted_at": extracted_at
        })
    
    if claims_data:
        claims_df = spark.createDataFrame(claims_data)
        
        # Aggregate by entity + attribute + claim_value
        aggregated = claims_df.groupBy(
            "entity", 
            "entity_type",
            "attribute",
            "claim_value",
            "claim_type"
        ).agg(
            F.count("*").alias("num_sources"),
            F.collect_list("source_name").alias("sources"),
            F.avg("confidence").alias("avg_confidence")
        ).orderBy(F.desc("num_sources"))
        
        print("\n  Consensus by Entity/Attribute:")
        print("-" * 70)
        aggregated.show(truncate=False)
    
    # =========================================================================
    # STEP 4: Simulate Drift Detection
    # =========================================================================
    print("[STEP 4] Simulating drift detection...")
    print("-" * 70)
    
    from src.drift.drift_detection import DriftThresholds, AlertGenerator, DriftAlert
    
    thresholds = DriftThresholds(
        consensus_threshold=0.5,  # Lower for demo
        flip_threshold=0.3,
        source_count_threshold=2
    )
    
    alert_generator = AlertGenerator()
    
    # Simulate a drift scenario
    print("\n  Simulated Scenario: What if Tim Cook became Chairman?")
    print()
    
    simulated_drift = {
        "entity": "Tim Cook",
        "attribute": "role",
        "old_claim": "CEO of Apple",
        "new_claim": "Chairman of Apple",
        "old_consensus_pct": 0.85,
        "new_consensus_pct": 0.70,
        "old_num_sources": 5,
        "new_num_sources": 4,
        "sources_switched": ["TechNews Daily", "Business Wire"],
        "num_sources_switched": 2,
        "window_end": datetime.utcnow()
    }
    
    alert = alert_generator.generate_alert(simulated_drift)
    
    print(f"  🚨 DRIFT ALERT GENERATED")
    print(f"     Alert ID: {alert.alert_id}")
    print(f"     Entity: {alert.entity}")
    print(f"     Attribute: {alert.attribute}")
    print(f"     Old Claim: {alert.old_claim}")
    print(f"     New Claim: {alert.new_claim}")
    print(f"     Confidence: {alert.confidence_score:.2%}")
    print(f"     Sources Switched: {alert.num_sources_switched}")
    print(f"     Justification: {alert.justification}")
    
    print()
    print("-" * 70)
    
    # =========================================================================
    # STEP 5: Summary
    # =========================================================================
    print("\n[STEP 5] Demo Summary")
    print("=" * 70)
    print(f"""
    ✓ Processed {len(SAMPLE_ARTICLES)} sample articles
    ✓ Extracted {len(all_claims)} factual claims using spaCy NLP
    ✓ Aggregated claims across sources with Spark
    ✓ Detected consensus patterns (e.g., "Tim Cook is CEO of Apple")
    ✓ Demonstrated drift detection alert generation
    
    In production, this pipeline would:
    • Continuously poll GDELT RSS feeds (every 5 minutes)
    • Stream claims through Kafka
    • Use Spark Structured Streaming with 1-hour tumbling windows
    • Detect when consensus shifts (e.g., CEO → Chairman)
    • Send alerts via email, webhook, or other channels
    • Store data in Hive/Parquet for historical analysis
    """)
    
    spark.stop()
    print("Demo complete!")


if __name__ == "__main__":
    run_demo()
