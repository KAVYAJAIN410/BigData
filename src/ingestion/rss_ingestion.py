"""
RSS Ingestion Module for SKDR
=============================

This module handles continuous ingestion of news articles from GDELT RSS feeds.

Classes:
- GDELTRSSFetcher: Fetches RSS feeds from GDELT endpoints
- ArticleParser: Parses and extracts article content
- Deduplicator: Removes duplicate articles
- StreamWriter: Writes articles to Kafka or filesystem

Author: SKDR Team
"""

import asyncio
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Set
from pathlib import Path

import aiohttp
import feedparser
from bs4 import BeautifulSoup
import yaml

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class ArticleRecord:
    """
    Represents a news article record.
    
    Attributes:
        id: Unique identifier (SHA-256 hash of URL + content)
        title: Article title
        body: Article body text
        published_at: Publication timestamp (ISO format)
        source_url: Original article URL
        source_name: Name of the news source
        ingested_at: Timestamp when article was ingested (ISO format)
    """
    id: str
    title: str
    body: str
    published_at: str
    source_url: str
    source_name: str
    ingested_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_dict(cls, data: Dict) -> "ArticleRecord":
        """Create ArticleRecord from dictionary."""
        return cls(**data)


class GDELTRSSFetcher:
    """
    Fetches RSS feeds from GDELT endpoints.
    
    Attributes:
        rss_urls: List of GDELT RSS feed URLs
        poll_interval: Polling interval in seconds
        max_articles: Maximum articles to fetch per poll
    """
    
    def __init__(
        self,
        rss_urls: List[str],
        poll_interval: int = 900,  # 15 minutes
        max_articles: int = 100
    ):
        """
        Initialize the RSS fetcher.
        
        Args:
            rss_urls: List of RSS feed URLs to fetch from
            poll_interval: Time between polls in seconds (default: 900 = 15 min)
            max_articles: Maximum articles to return per poll
        """
        self.rss_urls = rss_urls
        self.poll_interval = poll_interval
        self.max_articles = max_articles
        self._session: Optional[aiohttp.ClientSession] = None
        
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create HTTP session."""
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=60)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session
    
    async def fetch_feed(self, url: str) -> List[Dict]:
        """
        Fetch a single RSS feed.
        
        Args:
            url: RSS feed URL
            
        Returns:
            List of raw feed items
        """
        try:
            session = await self._get_session()
            async with session.get(url) as response:
                if response.status == 200:
                    content = await response.text()
                    feed = feedparser.parse(content)
                    logger.info(f"Fetched {len(feed.entries)} items from {url}")
                    return feed.entries[:self.max_articles]
                else:
                    logger.error(f"Failed to fetch {url}: HTTP {response.status}")
                    return []
        except Exception as e:
            logger.error(f"Error fetching {url}: {e}")
            return []
    
    async def fetch_all_feeds(self) -> List[Dict]:
        """
        Fetch all configured RSS feeds.
        
        Returns:
            Combined list of feed items from all sources
        """
        tasks = [self.fetch_feed(url) for url in self.rss_urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        all_items = []
        for result in results:
            if isinstance(result, list):
                all_items.extend(result)
            elif isinstance(result, Exception):
                logger.error(f"Feed fetch exception: {result}")
        
        logger.info(f"Total items fetched: {len(all_items)}")
        return all_items[:self.max_articles]
    
    async def poll_continuously(self):
        """
        Continuously poll RSS feeds at configured interval.
        
        Yields:
            List of feed items from each poll
        """
        while True:
            items = await self.fetch_all_feeds()
            yield items
            logger.info(f"Sleeping for {self.poll_interval} seconds before next poll")
            await asyncio.sleep(self.poll_interval)
    
    async def close(self):
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()


class ArticleParser:
    """
    Parses RSS items and extracts article content.
    
    Extracts: id, title, body, published_at, source_url, source_name
    """
    
    def __init__(self, fetch_full_content: bool = True):
        """
        Initialize the article parser.
        
        Args:
            fetch_full_content: Whether to fetch full article content from URL
        """
        self.fetch_full_content = fetch_full_content
        self._session: Optional[aiohttp.ClientSession] = None
        
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create HTTP session."""
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=30)
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; SKDR/1.0; +https://github.com/skdr)"
            }
            self._session = aiohttp.ClientSession(timeout=timeout, headers=headers)
        return self._session
    
    @staticmethod
    def _generate_id(url: str, content: str) -> str:
        """Generate unique ID from URL and content using SHA-256."""
        combined = f"{url}:{content}"
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()
    
    @staticmethod
    def _normalize_timestamp(timestamp_str: Optional[str]) -> str:
        """
        Normalize timestamp to ISO format.
        
        Args:
            timestamp_str: Raw timestamp string
            
        Returns:
            ISO format timestamp string
        """
        if not timestamp_str:
            return datetime.utcnow().isoformat()
        
        # Try common formats
        formats = [
            "%a, %d %b %Y %H:%M:%S %z",  # RFC 822
            "%a, %d %b %Y %H:%M:%S GMT",
            "%Y-%m-%dT%H:%M:%S%z",  # ISO 8601
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%d %H:%M:%S",
        ]
        
        for fmt in formats:
            try:
                dt = datetime.strptime(timestamp_str, fmt)
                return dt.isoformat()
            except ValueError:
                continue
        
        return datetime.utcnow().isoformat()
    
    @staticmethod
    def _extract_source_name(url: str) -> str:
        """Extract source name from URL."""
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            domain = parsed.netloc
            # Remove www. prefix
            if domain.startswith("www."):
                domain = domain[4:]
            return domain
        except Exception:
            return "unknown"
    
    async def fetch_article_content(self, url: str) -> Optional[str]:
        """
        Fetch full article content from URL.
        
        Args:
            url: Article URL
            
        Returns:
            Extracted article body text or None
        """
        try:
            session = await self._get_session()
            async with session.get(url) as response:
                if response.status == 200:
                    html = await response.text()
                    soup = BeautifulSoup(html, "html.parser")
                    
                    # Remove script and style elements
                    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                        tag.decompose()
                    
                    # Try to find article content
                    article = soup.find("article") or soup.find(
                        "div", class_=lambda x: x and any(
                            c in str(x).lower() for c in ["article", "content", "story", "body"]
                        )
                    )
                    
                    if article:
                        text = article.get_text(separator=" ", strip=True)
                    else:
                        # Fallback to main content
                        main = soup.find("main") or soup.find("body")
                        text = main.get_text(separator=" ", strip=True) if main else ""
                    
                    # Clean up whitespace
                    text = " ".join(text.split())
                    return text[:10000]  # Limit to 10K chars
                    
        except Exception as e:
            logger.debug(f"Failed to fetch content from {url}: {e}")
        
        return None
    
    async def parse_rss_item(self, item: Dict) -> Optional[ArticleRecord]:
        """
        Parse a single RSS item into an ArticleRecord.
        
        Args:
            item: Raw RSS feed item
            
        Returns:
            ArticleRecord or None if parsing fails
        """
        try:
            url = item.get("link", "")
            title = item.get("title", "")
            
            if not url or not title:
                return None
            
            # Get published date
            published = item.get("published") or item.get("updated") or item.get("pubDate")
            published_at = self._normalize_timestamp(published)
            
            # Get body content
            body = item.get("summary", "") or item.get("description", "")
            
            # Optionally fetch full content
            if self.fetch_full_content:
                full_content = await self.fetch_article_content(url)
                if full_content and len(full_content) > len(body):
                    body = full_content
            
            # Clean body
            if body:
                soup = BeautifulSoup(body, "html.parser")
                body = soup.get_text(separator=" ", strip=True)
            
            if not body:
                body = title  # Fallback to title
            
            source_name = self._extract_source_name(url)
            article_id = self._generate_id(url, body)
            
            return ArticleRecord(
                id=article_id,
                title=title,
                body=body,
                published_at=published_at,
                source_url=url,
                source_name=source_name
            )
            
        except Exception as e:
            logger.error(f"Error parsing RSS item: {e}")
            return None
    
    async def parse_items(self, items: List[Dict]) -> List[ArticleRecord]:
        """
        Parse multiple RSS items.
        
        Args:
            items: List of raw RSS items
            
        Returns:
            List of parsed ArticleRecords
        """
        tasks = [self.parse_rss_item(item) for item in items]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        articles = []
        for result in results:
            if isinstance(result, ArticleRecord):
                articles.append(result)
            elif isinstance(result, Exception):
                logger.error(f"Parse exception: {result}")
        
        return articles
    
    async def close(self):
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()


class Deduplicator:
    """
    Removes duplicate articles based on URL and content hash.
    
    Uses a sliding window to track seen articles.
    """
    
    def __init__(self, max_cache_size: int = 10000):
        """
        Initialize the deduplicator.
        
        Args:
            max_cache_size: Maximum number of article IDs to cache
        """
        self.max_cache_size = max_cache_size
        self._seen_ids: Set[str] = set()
        self._seen_urls: Set[str] = set()
        self._id_list: List[str] = []  # For FIFO eviction
        
    def is_duplicate(self, article: ArticleRecord) -> bool:
        """
        Check if an article is a duplicate.
        
        Args:
            article: Article to check
            
        Returns:
            True if duplicate, False otherwise
        """
        return article.id in self._seen_ids or article.source_url in self._seen_urls
    
    def mark_seen(self, article: ArticleRecord) -> None:
        """
        Mark an article as seen.
        
        Args:
            article: Article to mark
        """
        # Evict old entries if needed
        while len(self._seen_ids) >= self.max_cache_size:
            old_id = self._id_list.pop(0)
            self._seen_ids.discard(old_id)
        
        self._seen_ids.add(article.id)
        self._seen_urls.add(article.source_url)
        self._id_list.append(article.id)
    
    def deduplicate(self, articles: List[ArticleRecord]) -> List[ArticleRecord]:
        """
        Remove duplicates from a list of articles.
        
        Args:
            articles: List of articles to deduplicate
            
        Returns:
            List of unique articles
        """
        unique = []
        for article in articles:
            if not self.is_duplicate(article):
                self.mark_seen(article)
                unique.append(article)
        
        logger.info(f"Deduplicated {len(articles)} -> {len(unique)} articles")
        return unique
    
    def clear(self) -> None:
        """Clear the seen cache."""
        self._seen_ids.clear()
        self._seen_urls.clear()
        self._id_list.clear()


class StreamWriter:
    """
    Writes cleaned article records to Kafka or filesystem.
    
    Supports:
    - Kafka topic output
    - JSON files in a directory (for Spark Structured Streaming)
    """
    
    def __init__(
        self,
        output_type: str = "file",
        kafka_bootstrap_servers: Optional[str] = None,
        kafka_topic: Optional[str] = None,
        output_directory: Optional[str] = None
    ):
        """
        Initialize the stream writer.
        
        Args:
            output_type: "kafka" or "file"
            kafka_bootstrap_servers: Kafka bootstrap servers (for Kafka output)
            kafka_topic: Kafka topic name (for Kafka output)
            output_directory: Directory path for file output
        """
        self.output_type = output_type
        self.kafka_bootstrap_servers = kafka_bootstrap_servers
        self.kafka_topic = kafka_topic
        self.output_directory = output_directory
        self._kafka_producer = None
        
        if output_type == "file" and output_directory:
            Path(output_directory).mkdir(parents=True, exist_ok=True)
    
    def _get_kafka_producer(self):
        """Get or create Kafka producer."""
        if self._kafka_producer is None:
            try:
                from kafka import KafkaProducer
                self._kafka_producer = KafkaProducer(
                    bootstrap_servers=self.kafka_bootstrap_servers,
                    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                    key_serializer=lambda k: k.encode("utf-8") if k else None
                )
            except ImportError:
                logger.error("kafka-python not installed. Install with: pip install kafka-python")
                raise
            except Exception as e:
                logger.error(f"Failed to create Kafka producer: {e}")
                raise
        return self._kafka_producer
    
    def write_to_kafka(self, articles: List[ArticleRecord]) -> int:
        """
        Write articles to Kafka topic.
        
        Args:
            articles: List of articles to write
            
        Returns:
            Number of articles written
        """
        producer = self._get_kafka_producer()
        count = 0
        
        for article in articles:
            try:
                producer.send(
                    self.kafka_topic,
                    key=article.id,
                    value=article.to_dict()
                )
                count += 1
            except Exception as e:
                logger.error(f"Failed to send article to Kafka: {e}")
        
        producer.flush()
        logger.info(f"Wrote {count} articles to Kafka topic {self.kafka_topic}")
        return count
    
    def write_to_file(self, articles: List[ArticleRecord]) -> int:
        """
        Write articles to JSON file in output directory.
        
        Args:
            articles: List of articles to write
            
        Returns:
            Number of articles written
        """
        if not articles:
            return 0
        
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"articles_{timestamp}.json"
        filepath = Path(self.output_directory) / filename
        
        # Write as newline-delimited JSON (NDJSON)
        with open(filepath, "w") as f:
            for article in articles:
                f.write(article.to_json() + "\n")
        
        logger.info(f"Wrote {len(articles)} articles to {filepath}")
        return len(articles)
    
    def write(self, articles: List[ArticleRecord]) -> int:
        """
        Write articles to configured output.
        
        Args:
            articles: List of articles to write
            
        Returns:
            Number of articles written
        """
        if self.output_type == "kafka":
            return self.write_to_kafka(articles)
        else:
            return self.write_to_file(articles)
    
    def close(self) -> None:
        """Close connections."""
        if self._kafka_producer:
            self._kafka_producer.close()


def load_config(config_path: str = "config/settings.yaml") -> Dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    # Try multiple paths
    paths_to_try = [
        config_path,
        os.path.join(os.path.dirname(__file__), "..", "..", "config", "settings.yaml"),
        "settings.yaml"
    ]
    
    for path in paths_to_try:
        if os.path.exists(path):
            with open(path, "r") as f:
                return yaml.safe_load(f)
    
    logger.warning(f"Config file not found, using defaults")
    return {}


class IngestionPipeline:
    """
    Complete ingestion pipeline combining all components.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the ingestion pipeline.
        
        Args:
            config: Configuration dictionary (loads from file if None)
        """
        self.config = config or load_config()
        
        gdelt_config = self.config.get("gdelt", {})
        kafka_config = self.config.get("kafka", {})
        file_config = self.config.get("file_streaming", {})
        
        self.fetcher = GDELTRSSFetcher(
            rss_urls=gdelt_config.get("rss_urls", [
                "https://api.gdeltproject.org/api/v2/doc/rss/rss.ashx?query=sourcelang:english&mode=article"
            ]),
            poll_interval=gdelt_config.get("poll_interval_minutes", 15) * 60,
            max_articles=gdelt_config.get("max_articles_per_poll", 100)
        )
        
        self.parser = ArticleParser(fetch_full_content=True)
        self.deduplicator = Deduplicator()
        
        # Choose output type based on config
        use_kafka = not file_config.get("enabled", True)
        if use_kafka:
            self.writer = StreamWriter(
                output_type="kafka",
                kafka_bootstrap_servers=kafka_config.get("bootstrap_servers"),
                kafka_topic=kafka_config.get("articles_topic")
            )
        else:
            self.writer = StreamWriter(
                output_type="file",
                output_directory=file_config.get("articles_path", "/tmp/skdr/articles")
            )
    
    async def run_once(self) -> int:
        """
        Run one iteration of the ingestion pipeline.
        
        Returns:
            Number of articles ingested
        """
        # Fetch RSS items
        items = await self.fetcher.fetch_all_feeds()
        
        if not items:
            logger.info("No items fetched")
            return 0
        
        # Parse articles
        articles = await self.parser.parse_items(items)
        
        # Deduplicate
        unique_articles = self.deduplicator.deduplicate(articles)
        
        # Write to output
        count = self.writer.write(unique_articles)
        
        return count
    
    async def run_continuously(self) -> None:
        """Run the ingestion pipeline continuously."""
        logger.info("Starting continuous ingestion pipeline")
        
        try:
            while True:
                try:
                    count = await self.run_once()
                    logger.info(f"Ingestion cycle complete: {count} articles")
                except Exception as e:
                    logger.error(f"Error in ingestion cycle: {e}")
                
                # Wait for next poll
                await asyncio.sleep(self.fetcher.poll_interval)
                
        except asyncio.CancelledError:
            logger.info("Ingestion pipeline cancelled")
        finally:
            await self.close()
    
    async def close(self) -> None:
        """Close all resources."""
        await self.fetcher.close()
        await self.parser.close()
        self.writer.close()


async def main_async():
    """Async main entry point."""
    pipeline = IngestionPipeline()
    await pipeline.run_continuously()


def main():
    """Main entry point for the ingestion module."""
    import argparse
    
    parser = argparse.ArgumentParser(description="SKDR RSS Ingestion")
    parser.add_argument(
        "--config", "-c",
        default="config/settings.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--once", "-o",
        action="store_true",
        help="Run only one ingestion cycle"
    )
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    pipeline = IngestionPipeline(config)
    
    if args.once:
        count = asyncio.run(pipeline.run_once())
        print(f"Ingested {count} articles")
    else:
        try:
            asyncio.run(pipeline.run_continuously())
        except KeyboardInterrupt:
            print("\nIngestion stopped by user")


if __name__ == "__main__":
    main()
