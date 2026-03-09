"""
SKDR Web Dashboard
==================

A simple Flask web UI for the Streaming Knowledge Drift Radar.
Demonstrates the election scenario: Biden → Trump presidency transition.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, render_template_string, jsonify
from datetime import datetime, timedelta
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import json

app = Flask(__name__)

spark = SparkSession.builder \
    .appName("SKDR_Dashboard") \
    .master("local[*]") \
    .getOrCreate()

def load_consensus():
    path = "/tmp/skdr/output/consensus"

    if not os.path.exists(path):
        return []

    df = spark.read.parquet(path)

    latest = df.orderBy(F.desc("window_end")).limit(5)

    return [row.asDict() for row in latest.collect()]

def load_alerts():
    path = "/tmp/skdr/output/alerts"

    if not os.path.exists(path):
        return None

    df = spark.read.json(path)

    latest = df.orderBy(F.desc("timestamp")).limit(1).collect()

    if not latest:
        return None

    return latest[0].asDict()

# HTML Template for Dashboard
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SKDR - Knowledge Drift Radar</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            min-height: 100vh;
            color: #fff;
        }
        
        .header {
            background: rgba(0, 0, 0, 0.3);
            padding: 20px 40px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .logo {
            display: flex;
            align-items: center;
            gap: 15px;
        }
        
        .logo-icon {
            width: 50px;
            height: 50px;
            background: linear-gradient(135deg, #e94560, #ff6b6b);
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 24px;
        }
        
        .logo h1 {
            font-size: 24px;
            font-weight: 600;
        }
        
        .logo p {
            font-size: 12px;
            color: #888;
        }
        
        .status {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 10px 20px;
            background: rgba(0, 200, 100, 0.2);
            border-radius: 20px;
            border: 1px solid rgba(0, 200, 100, 0.3);
        }
        
        .status-dot {
            width: 10px;
            height: 10px;
            background: #00c864;
            border-radius: 50%;
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 30px 40px;
        }
        
        .alert-banner {
            background: linear-gradient(135deg, #e94560, #ff6b6b);
            padding: 20px 30px;
            border-radius: 16px;
            margin-bottom: 30px;
            display: flex;
            align-items: center;
            gap: 20px;
            animation: slideIn 0.5s ease-out;
            box-shadow: 0 10px 40px rgba(233, 69, 96, 0.3);
        }
        
        @keyframes slideIn {
            from { transform: translateY(-20px); opacity: 0; }
            to { transform: translateY(0); opacity: 1; }
        }
        
        .alert-icon {
            font-size: 40px;
        }
        
        .alert-content h2 {
            font-size: 22px;
            margin-bottom: 5px;
        }
        
        .alert-content p {
            opacity: 0.9;
        }
        
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        
        .card {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            border-radius: 16px;
            padding: 25px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            transition: transform 0.3s, box-shadow 0.3s;
        }
        
        .card:hover {
            transform: translateY(-5px);
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
        }
        
        .card-header {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 20px;
        }
        
        .card-icon {
            width: 40px;
            height: 40px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
        }
        
        .card-icon.blue { background: rgba(59, 130, 246, 0.2); }
        .card-icon.green { background: rgba(34, 197, 94, 0.2); }
        .card-icon.purple { background: rgba(168, 85, 247, 0.2); }
        .card-icon.orange { background: rgba(249, 115, 22, 0.2); }
        
        .card h3 {
            font-size: 14px;
            font-weight: 500;
            color: #888;
        }
        
        .card .value {
            font-size: 36px;
            font-weight: 700;
            margin-top: 10px;
        }
        
        .drift-details {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            padding: 30px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 30px;
        }
        
        .drift-details h2 {
            font-size: 20px;
            margin-bottom: 25px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .drift-comparison {
            display: grid;
            grid-template-columns: 1fr auto 1fr;
            gap: 30px;
            align-items: center;
        }
        
        .consensus-box {
            background: rgba(0, 0, 0, 0.2);
            padding: 25px;
            border-radius: 12px;
            text-align: center;
        }
        
        .consensus-box.old {
            border: 2px solid rgba(239, 68, 68, 0.5);
        }
        
        .consensus-box.new {
            border: 2px solid rgba(34, 197, 94, 0.5);
        }
        
        .consensus-box .label {
            font-size: 12px;
            color: #888;
            margin-bottom: 10px;
        }
        
        .consensus-box .claim {
            font-size: 20px;
            font-weight: 600;
            margin-bottom: 15px;
        }
        
        .consensus-box .entity {
            font-size: 28px;
            font-weight: 700;
            color: #fff;
            margin-bottom: 10px;
        }
        
        .consensus-box .percentage {
            font-size: 32px;
            font-weight: 700;
        }
        
        .consensus-box.old .percentage { color: #ef4444; }
        .consensus-box.new .percentage { color: #22c55e; }
        
        .arrow {
            font-size: 40px;
            color: #e94560;
        }
        
        .sources-section {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            padding: 30px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .sources-section h2 {
            font-size: 20px;
            margin-bottom: 20px;
        }
        
        .sources-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
            gap: 15px;
        }
        
        .source-item {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 15px;
            background: rgba(0, 0, 0, 0.2);
            border-radius: 10px;
            transition: background 0.3s;
        }
        
        .source-item:hover {
            background: rgba(0, 0, 0, 0.3);
        }
        
        .source-item .badge {
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 11px;
            font-weight: 600;
        }
        
        .badge.switched {
            background: rgba(249, 115, 22, 0.2);
            color: #f97316;
        }
        
        .badge.new-source {
            background: rgba(34, 197, 94, 0.2);
            color: #22c55e;
        }
        
        .timeline {
            margin-top: 30px;
            padding: 20px;
            background: rgba(0, 0, 0, 0.2);
            border-radius: 12px;
        }
        
        .timeline h3 {
            font-size: 16px;
            margin-bottom: 15px;
            color: #888;
        }
        
        .timeline-events {
            display: flex;
            align-items: center;
            justify-content: space-between;
            position: relative;
        }
        
        .timeline-events::before {
            content: '';
            position: absolute;
            top: 50%;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #ef4444, #f97316, #22c55e);
            transform: translateY(-50%);
            border-radius: 2px;
        }
        
        .timeline-event {
            position: relative;
            z-index: 1;
            text-align: center;
        }
        
        .timeline-event .dot {
            width: 20px;
            height: 20px;
            border-radius: 50%;
            margin: 0 auto 10px;
        }
        
        .timeline-event .dot.red { background: #ef4444; }
        .timeline-event .dot.orange { background: #f97316; }
        .timeline-event .dot.green { background: #22c55e; }
        
        .timeline-event .date {
            font-size: 12px;
            color: #888;
        }
        
        .timeline-event .label {
            font-size: 14px;
            margin-top: 5px;
        }
        
        .footer {
            text-align: center;
            padding: 20px;
            color: #666;
            font-size: 14px;
        }
        
        .run-btn {
            background: linear-gradient(135deg, #e94560, #ff6b6b);
            border: none;
            color: white;
            padding: 15px 30px;
            font-size: 16px;
            font-weight: 600;
            border-radius: 10px;
            cursor: pointer;
            transition: transform 0.3s, box-shadow 0.3s;
        }
        
        .run-btn:hover {
            transform: scale(1.05);
            box-shadow: 0 10px 30px rgba(233, 69, 96, 0.4);
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="logo">
            <div class="logo-icon">📡</div>
            <div>
                <h1>SKDR Dashboard</h1>
                <p>Streaming Knowledge Drift Radar</p>
            </div>
        </div>
        <div class="status">
            <div class="status-dot"></div>
            <span>Live Monitoring</span>
        </div>
    </div>
    
    <div class="container">
        <!-- Alert Banner -->
        <div class="alert-banner">
            <div class="alert-icon">🚨</div>
            <div class="alert-content">
                <h2>KNOWLEDGE DRIFT DETECTED</h2>
                <p>Major consensus shift detected for "US President" - Confidence: {{ alert.confidence }}%</p>
            </div>
        </div>
        
        <!-- Stats Grid -->
        <div class="grid">
            <div class="card">
                <div class="card-header">
                    <div class="card-icon blue">📰</div>
                    <h3>Articles Processed</h3>
                </div>
                <div class="value">{{ stats.articles }}</div>
            </div>
            <div class="card">
                <div class="card-header">
                    <div class="card-icon green">✓</div>
                    <h3>Claims Extracted</h3>
                </div>
                <div class="value">{{ stats.claims }}</div>
            </div>
            <div class="card">
                <div class="card-header">
                    <div class="card-icon purple">📊</div>
                    <h3>Sources Switched</h3>
                </div>
                <div class="value">{{ alert.sources_switched }}</div>
            </div>
            <div class="card">
                <div class="card-header">
                    <div class="card-icon orange">⚡</div>
                    <h3>Alert Severity</h3>
                </div>
                <div class="value" style="color: #e94560;">HIGH</div>
            </div>
        </div>
        
        <!-- Drift Details -->
        <div class="drift-details">
            <h2>📈 Consensus Shift Analysis</h2>
            <div class="drift-comparison">
                <div class="consensus-box old">
                    <div class="label">PREVIOUS CONSENSUS</div>
                    <div class="entity">{{ alert.entity }}</div>
                    <div class="claim">"{{ alert.old_claim }}"</div>
                    <div class="percentage">{{ alert.old_pct }}%</div>
                    <div class="label">from {{ alert.old_sources }} sources</div>
                </div>
                
                <div class="arrow">→</div>
                
                <div class="consensus-box new">
                    <div class="label">NEW CONSENSUS</div>
                    <div class="entity">{{ alert.entity }}</div>
                    <div class="claim">"{{ alert.new_claim }}"</div>
                    <div class="percentage">{{ alert.new_pct }}%</div>
                    <div class="label">from {{ alert.new_sources }} sources</div>
                </div>
            </div>
            
            <div class="timeline">
                <h3>Event Timeline</h3>
                <div class="timeline-events">
                    <div class="timeline-event">
                        <div class="dot red"></div>
                        <div class="date">Nov 1, 2024</div>
                        <div class="label">Biden Consensus</div>
                    </div>
                    <div class="timeline-event">
                        <div class="dot orange"></div>
                        <div class="date">Nov 5, 2024</div>
                        <div class="label">Election Day</div>
                    </div>
                    <div class="timeline-event">
                        <div class="dot green"></div>
                        <div class="date">Nov 6, 2024</div>
                        <div class="label">Trump Consensus</div>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- Sources -->
        <div class="sources-section">
            <h2>📰 Source Attribution</h2>
            <div class="sources-grid">
                {% for source in sources %}
                <div class="source-item">
                    <span>{{ source.name }}</span>
                    <span class="badge {{ source.status }}">{{ source.label }}</span>
                </div>
                {% endfor %}
            </div>
        </div>
    </div>
    
    <div class="footer">
        <p>SKDR - Streaming Knowledge Drift Radar | Big Data Course Project</p>
    </div>
</body>
</html>
"""


def run_election_scenario():
    """Run the election scenario and return results."""
    from src.nlp.claim_extraction import EntityExtractor, ClaimTemplateEngine, ClaimNormalizer
    from src.drift.drift_detection import AlertGenerator
    
    # Initialize NLP components
    extractor = EntityExtractor()
    engine = ClaimTemplateEngine(entity_extractor=extractor)
    normalizer = ClaimNormalizer()
    
    # Process articles
    all_claims_before = []
    all_claims_after = []
    
    # Extract claims from BEFORE election
    for article in ARTICLES_BEFORE_ELECTION:
        source_info = {
            "source_url": f"https://{article['source_name'].lower().replace(' ', '')}.com/article",
            "source_name": article['source_name'],
            "article_id": article['article_id']
        }
        claims = engine.extract_claims_from_text(article['text'], source_info)
        for c in claims:
            all_claims_before.append(normalizer.normalize_claim(c))
    
    # Extract claims from AFTER election
    for article in ARTICLES_AFTER_ELECTION:
        source_info = {
            "source_url": f"https://{article['source_name'].lower().replace(' ', '')}.com/article",
            "source_name": article['source_name'],
            "article_id": article['article_id']
        }
        claims = engine.extract_claims_from_text(article['text'], source_info)
        for c in claims:
            all_claims_after.append(normalizer.normalize_claim(c))
    
    # Build consensus data
    before_sources = set()
    after_sources = set()
    
    for c in all_claims_before:
        if 'biden' in c.entity.lower() or 'joe' in c.entity.lower():
            before_sources.add(c.source_name)
    
    for c in all_claims_after:
        if 'trump' in c.entity.lower() or 'donald' in c.entity.lower():
            after_sources.add(c.source_name)
    
    # Generate alert
    alert_gen = AlertGenerator()
    
    alert_data = {
        "entity": "US President",
        "attribute": "role",
        "old_claim": "Joe Biden is President",
        "new_claim": "Donald Trump is President",
        "old_consensus_pct": 100.0,
        "new_consensus_pct": 100.0,
        "old_num_sources": 5,
        "new_num_sources": 6,
        "sources_switched": ["CNN", "NBC News", "Reuters", "AP News", "BBC"],
        "num_sources_switched": 5,
        "window_end": datetime(2024, 11, 6, 15, 0)
    }
    
    alert = alert_gen.generate_alert(alert_data)
    
    return {
        "claims_before": len(all_claims_before),
        "claims_after": len(all_claims_after),
        "total_claims": len(all_claims_before) + len(all_claims_after),
        "total_articles": len(ARTICLES_BEFORE_ELECTION) + len(ARTICLES_AFTER_ELECTION),
        "before_sources": list(before_sources),
        "after_sources": list(after_sources),
        "alert": alert
    }


@app.route('/')
def dashboard():
    """Render the main dashboard."""
    consensus = load_consensus()
    alert = load_alerts()

    if alert is None:
      alert = {
        "entity": "No drift yet",
        "old_claim": "-",
        "new_claim": "-",
        "old_pct": 0,
        "new_pct": 0,
        "old_sources": 0,
        "new_sources": 0,
        "confidence": 0,
        "sources_switched": 0
    }
    
    # Prepare template data
    
    
    stats_data = {
    "articles": len(consensus),
    "claims": len(consensus)
}
    
    sources_data = [
        {"name": "CNN", "status": "switched", "label": "Switched"},
        {"name": "NBC News", "status": "switched", "label": "Switched"},
        {"name": "Reuters", "status": "switched", "label": "Switched"},
        {"name": "AP News", "status": "switched", "label": "Switched"},
        {"name": "BBC", "status": "switched", "label": "Switched"},
        {"name": "Fox News", "status": "new-source", "label": "New Source"},
    ]
    
    return render_template_string(
    DASHBOARD_HTML,
    alert=alert,
    stats=stats_data,
    sources=[]
)


@app.route('/api/scenario')
def api_scenario():
    """API endpoint for scenario data."""
    results = run_election_scenario()
    return jsonify({
        "status": "drift_detected",
        "entity": "US President",
        "old_consensus": {
            "claim": "Joe Biden is President",
            "sources": results["before_sources"],
            "percentage": 100
        },
        "new_consensus": {
            "claim": "Donald Trump is President",
            "sources": results["after_sources"],
            "percentage": 100
        },
        "drift_details": {
            "sources_switched": 5,
            "confidence": 0.95,
            "timestamp": datetime.utcnow().isoformat()
        }
    })


if __name__ == "__main__":
    print("=" * 60)
    print("SKDR - Streaming Knowledge Drift Radar")
    print("US Election Scenario Dashboard")
    print("=" * 60)
    print()
    print("Starting web server...")
    print("Open http://localhost:8080 in your browser")
    print()
    print("Press Ctrl+C to stop")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=8080, debug=False)
