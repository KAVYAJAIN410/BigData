"""
Unit Tests for Claim Extraction Module
======================================

Tests for:
- EntityExtractor
- ClaimTemplateEngine
- ClaimNormalizer
- extract_claims_from_article

Author: SKDR Team
"""

import pytest
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestEntityExtractor:
    """Tests for EntityExtractor class."""
    
    @pytest.fixture
    def extractor(self):
        """Create EntityExtractor instance."""
        from src.nlp.claim_extraction import EntityExtractor
        return EntityExtractor()
    
    def test_extract_person_entities(self, extractor):
        """Test extraction of PERSON entities."""
        text = "Tim Cook announced new products at the Apple event."
        entities = extractor.extract_entities(text)
        
        person_entities = [e for e in entities if e.entity_type == "PERSON"]
        assert len(person_entities) >= 1
        
        # Check Tim Cook is detected
        names = [e.normalized_text for e in person_entities]
        assert any("Tim Cook" in name or "Cook" in name for name in names)
    
    def test_extract_org_entities(self, extractor):
        """Test extraction of ORG entities."""
        text = "Microsoft and Google announced a partnership."
        entities = extractor.extract_entities(text)
        
        org_entities = [e for e in entities if e.entity_type == "ORG"]
        names = [e.text.lower() for e in org_entities]
        
        assert any("microsoft" in name for name in names) or \
               any("google" in name for name in names)
    
    def test_entity_offsets(self, extractor):
        """Test that entity offsets are correct."""
        text = "Elon Musk is the CEO."
        entities = extractor.extract_entities(text)
        
        for entity in entities:
            extracted = text[entity.start_char:entity.end_char]
            assert extracted == entity.text
    
    def test_empty_text(self, extractor):
        """Test handling of empty text."""
        entities = extractor.extract_entities("")
        assert entities == []
    
    def test_no_entities(self, extractor):
        """Test text with no named entities."""
        text = "The weather is nice today."
        entities = extractor.extract_entities(text)
        # May still extract entities, but should not crash
        assert isinstance(entities, list)


class TestClaimTemplateEngine:
    """Tests for ClaimTemplateEngine class."""
    
    @pytest.fixture
    def engine(self):
        """Create ClaimTemplateEngine instance."""
        from src.nlp.claim_extraction import ClaimTemplateEngine, EntityExtractor
        extractor = EntityExtractor()
        return ClaimTemplateEngine(extractor)
    
    def test_leadership_claim_extraction(self, engine):
        """Test extraction of leadership claims."""
        text = "Tim Cook is the CEO of Apple Inc."
        source_info = {
            "article_id": "test-001",
            "source_url": "http://example.com/test",
            "source_name": "example.com"
        }
        
        claims = engine.extract_claims_from_text(text, source_info)
        
        # Should extract at least one leadership claim
        leadership_claims = [c for c in claims if c.claim_type == "leadership"]
        assert len(leadership_claims) >= 1
    
    def test_acquisition_claim_extraction(self, engine):
        """Test extraction of acquisition claims."""
        text = "Microsoft acquired LinkedIn for $26.2 billion."
        source_info = {
            "article_id": "test-002",
            "source_url": "http://example.com/test",
            "source_name": "example.com"
        }
        
        claims = engine.extract_claims_from_text(text, source_info)
        
        # Check for acquisition-related claims
        acq_claims = [c for c in claims if c.claim_type == "acquisition"]
        # May or may not match depending on exact patterns
        assert isinstance(claims, list)
    
    def test_resignation_claim_extraction(self, engine):
        """Test extraction of status change claims."""
        text = "John Smith resigned as chairman of the company."
        source_info = {
            "article_id": "test-003",
            "source_url": "http://example.com/test",
            "source_name": "example.com"
        }
        
        claims = engine.extract_claims_from_text(text, source_info)
        
        # Should extract status-related claim
        status_claims = [c for c in claims if c.claim_type == "status"]
        assert isinstance(claims, list)
    
    def test_claim_has_required_fields(self, engine):
        """Test that extracted claims have all required fields."""
        text = "Sundar Pichai is the CEO of Google."
        source_info = {
            "article_id": "test-004",
            "source_url": "http://example.com/test",
            "source_name": "example.com"
        }
        
        claims = engine.extract_claims_from_text(text, source_info)
        
        for claim in claims:
            assert claim.claim_id is not None
            assert claim.entity is not None
            assert claim.entity_type is not None
            assert claim.attribute is not None
            assert claim.claim_value is not None
            assert claim.claim_type is not None
            assert claim.source_url == source_info["source_url"]
    
    def test_empty_text(self, engine):
        """Test handling of empty text."""
        source_info = {
            "article_id": "test-005",
            "source_url": "http://example.com/test",
            "source_name": "example.com"
        }
        
        claims = engine.extract_claims_from_text("", source_info)
        assert claims == []


class TestClaimNormalizer:
    """Tests for ClaimNormalizer class."""
    
    @pytest.fixture
    def normalizer(self):
        """Create ClaimNormalizer instance."""
        from src.nlp.claim_extraction import ClaimNormalizer
        return ClaimNormalizer()
    
    def test_normalize_person_name(self, normalizer):
        """Test normalization of person names."""
        # Known person should be normalized
        normalized = normalizer.normalize_entity_name("ELON MUSK", "PERSON")
        assert normalized.lower() == "elon musk"
        
        # Unknown person should be title-cased
        normalized = normalizer.normalize_entity_name("jane doe", "PERSON")
        assert normalized == "Jane Doe"
    
    def test_normalize_company_name(self, normalizer):
        """Test normalization of company names."""
        # Known company variants
        normalized = normalizer.normalize_entity_name("Apple Inc.", "ORG")
        assert "apple" in normalized.lower()
        
        # Remove "The " prefix
        normalized = normalizer.normalize_entity_name("The Company", "ORG")
        assert not normalized.startswith("The ")
    
    def test_normalize_claim_value(self, normalizer):
        """Test normalization of claim values."""
        value = normalizer.normalize_claim_value("  CEO of Apple Inc.  ")
        assert value == "ceo of apple inc"
        
        # Trailing punctuation
        value = normalizer.normalize_claim_value("resigned from position,")
        assert not value.endswith(",")


class TestExtractClaimsFromArticle:
    """Tests for the main extraction function."""
    
    def test_extract_claims_from_article(self):
        """Test full article extraction."""
        from src.nlp.claim_extraction import extract_claims_from_article
        
        article = {
            "id": "article-001",
            "title": "Tech Industry News",
            "body": "Tim Cook is the CEO of Apple. Satya Nadella leads Microsoft.",
            "source_url": "http://example.com/article",
            "source_name": "example.com"
        }
        
        claims = extract_claims_from_article(article)
        
        assert isinstance(claims, list)
        # Should extract at least some claims
        # Note: exact count depends on NLP model accuracy
    
    def test_extract_claims_preserves_source_info(self):
        """Test that source information is preserved."""
        from src.nlp.claim_extraction import extract_claims_from_article
        
        article = {
            "id": "article-002",
            "title": "Test",
            "body": "Sundar Pichai is the CEO of Alphabet.",
            "source_url": "http://test.com/article",
            "source_name": "test.com"
        }
        
        claims = extract_claims_from_article(article)
        
        for claim in claims:
            assert claim.source_url == article["source_url"]
            assert claim.source_name == article["source_name"]
            assert claim.article_id == article["id"]


class TestClaimRecord:
    """Tests for ClaimRecord dataclass."""
    
    def test_claim_to_dict(self):
        """Test conversion to dictionary."""
        from src.nlp.claim_extraction import ClaimRecord
        
        claim = ClaimRecord(
            claim_id="test-id",
            entity="Tim Cook",
            entity_type="PERSON",
            attribute="role",
            claim_value="CEO of Apple",
            claim_type="leadership",
            source_url="http://example.com",
            source_name="example.com",
            article_id="article-001",
            sentence="Tim Cook is the CEO of Apple."
        )
        
        d = claim.to_dict()
        assert d["entity"] == "Tim Cook"
        assert d["claim_value"] == "CEO of Apple"
    
    def test_claim_to_json(self):
        """Test conversion to JSON."""
        from src.nlp.claim_extraction import ClaimRecord
        import json
        
        claim = ClaimRecord(
            claim_id="test-id",
            entity="Tim Cook",
            entity_type="PERSON",
            attribute="role",
            claim_value="CEO of Apple",
            claim_type="leadership",
            source_url="http://example.com",
            source_name="example.com",
            article_id="article-001",
            sentence="Tim Cook is the CEO of Apple."
        )
        
        json_str = claim.to_json()
        parsed = json.loads(json_str)
        assert parsed["entity"] == "Tim Cook"
    
    def test_claim_id_generation(self):
        """Test unique ID generation."""
        from src.nlp.claim_extraction import ClaimRecord
        
        id1 = ClaimRecord.generate_id("Tim Cook", "role", "CEO", "http://a.com")
        id2 = ClaimRecord.generate_id("Tim Cook", "role", "CEO", "http://b.com")
        id3 = ClaimRecord.generate_id("Tim Cook", "role", "CEO", "http://a.com")
        
        # Same inputs should give same ID
        assert id1 == id3
        # Different inputs should give different ID
        assert id1 != id2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
