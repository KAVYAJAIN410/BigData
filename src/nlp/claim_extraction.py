"""
NLP & Claim Extraction Module for SKDR
=======================================

This module handles entity extraction and claim identification from news articles.

Classes:
- EntityExtractor: Extracts named entities using spaCy
- ClaimTemplateEngine: Rule-based claim extraction using templates
- ClaimNormalizer: Normalizes entity names and claim values

Author: SKDR Team
"""

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum

import spacy
from spacy.tokens import Doc, Span

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class EntityType(str, Enum):
    """Supported entity types."""
    PERSON = "PERSON"
    ORG = "ORG"
    GPE = "GPE"  # Geopolitical entity
    DATE = "DATE"


class ClaimType(str, Enum):
    """Types of claims that can be extracted."""
    LEADERSHIP = "leadership"
    OWNERSHIP = "ownership"
    STATUS = "status"
    ACQUISITION = "acquisition"
    PARTNERSHIP = "partnership"
    LOCATION = "location"
    EMPLOYMENT = "employment"


@dataclass
class ExtractedEntity:
    """
    Represents an extracted named entity.
    
    Attributes:
        text: Original entity text
        normalized_text: Normalized entity text
        entity_type: Type of entity (PERSON, ORG, GPE, DATE)
        start_char: Start character offset in source text
        end_char: End character offset in source text
        confidence: Extraction confidence score (0-1)
    """
    text: str
    normalized_text: str
    entity_type: str
    start_char: int
    end_char: int
    confidence: float = 1.0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class ClaimRecord:
    """
    Represents an extracted factual claim.
    
    Attributes:
        claim_id: Unique identifier for the claim
        entity: Canonical entity name (subject of claim)
        entity_type: Type of entity (PERSON/ORG)
        attribute: Attribute being claimed (e.g., "role", "position")
        claim_value: The claimed value (e.g., "CEO of Apple")
        claim_type: Category of claim (e.g., "leadership", "ownership")
        source_url: URL of source article
        source_name: Name of news source
        article_id: ID of source article
        sentence: Original sentence containing the claim
        confidence: Extraction confidence score (0-1)
        extracted_at: Timestamp of extraction (ISO format)
    """
    claim_id: str
    entity: str
    entity_type: str
    attribute: str
    claim_value: str
    claim_type: str
    source_url: str
    source_name: str
    article_id: str
    sentence: str
    confidence: float = 1.0
    extracted_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_dict(cls, data: Dict) -> "ClaimRecord":
        """Create ClaimRecord from dictionary."""
        return cls(**data)
    
    @staticmethod
    def generate_id(entity: str, attribute: str, claim_value: str, source_url: str) -> str:
        """Generate unique claim ID."""
        combined = f"{entity}:{attribute}:{claim_value}:{source_url}"
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]


class EntityExtractor:
    """
    Extracts named entities from text using spaCy.
    
    Identifies PERSON, ORG, GPE, and DATE entities.
    """
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Initialize the entity extractor.
        
        Args:
            model_name: spaCy model name to load
        """
        self.model_name = model_name
        self._nlp: Optional[spacy.Language] = None
        self._supported_types = {et.value for et in EntityType}
    
    def _get_nlp(self) -> spacy.Language:
        """Get or load the spaCy model."""
        if self._nlp is None:
            try:
                self._nlp = spacy.load(self.model_name)
                logger.info(f"Loaded spaCy model: {self.model_name}")
            except OSError:
                logger.warning(f"Model {self.model_name} not found, downloading...")
                spacy.cli.download(self.model_name)
                self._nlp = spacy.load(self.model_name)
        return self._nlp
    
    @staticmethod
    def _normalize_entity_text(text: str, entity_type: str) -> str:
        """
        Normalize entity text.
        
        Args:
            text: Original entity text
            entity_type: Type of entity
            
        Returns:
            Normalized entity text
        """
        # Basic normalization
        normalized = text.strip()
        
        # Remove common prefixes/suffixes
        prefixes = ["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "The ", "the "]
        for prefix in prefixes:
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix):]
        
        # Normalize whitespace
        normalized = " ".join(normalized.split())
        
        # Title case for PERSON names
        if entity_type == EntityType.PERSON.value:
            normalized = normalized.title()
        
        return normalized
    
    def process_text(self, text: str) -> Doc:
        """
        Process text with spaCy.
        
        Args:
            text: Text to process
            
        Returns:
            spaCy Doc object
        """
        nlp = self._get_nlp()
        return nlp(text)
    
    def extract_entities(self, text: str) -> List[ExtractedEntity]:
        """
        Extract named entities from text.
        
        Args:
            text: Text to extract entities from
            
        Returns:
            List of ExtractedEntity objects
        """
        doc = self.process_text(text)
        entities = []
        
        for ent in doc.ents:
            if ent.label_ in self._supported_types:
                normalized = self._normalize_entity_text(ent.text, ent.label_)
                entity = ExtractedEntity(
                    text=ent.text,
                    normalized_text=normalized,
                    entity_type=ent.label_,
                    start_char=ent.start_char,
                    end_char=ent.end_char,
                    confidence=1.0
                )
                entities.append(entity)
        
        return entities
    
    def extract_entities_by_type(
        self,
        text: str,
        entity_type: EntityType
    ) -> List[ExtractedEntity]:
        """
        Extract entities of a specific type.
        
        Args:
            text: Text to extract entities from
            entity_type: Type of entities to extract
            
        Returns:
            List of ExtractedEntity objects of the specified type
        """
        all_entities = self.extract_entities(text)
        return [e for e in all_entities if e.entity_type == entity_type.value]
    
    def get_doc_with_entities(self, text: str) -> Tuple[Doc, List[ExtractedEntity]]:
        """
        Get both the spaCy Doc and extracted entities.
        
        Args:
            text: Text to process
            
        Returns:
            Tuple of (Doc, List[ExtractedEntity])
        """
        doc = self.process_text(text)
        entities = []
        
        for ent in doc.ents:
            if ent.label_ in self._supported_types:
                normalized = self._normalize_entity_text(ent.text, ent.label_)
                entity = ExtractedEntity(
                    text=ent.text,
                    normalized_text=normalized,
                    entity_type=ent.label_,
                    start_char=ent.start_char,
                    end_char=ent.end_char
                )
                entities.append(entity)
        
        return doc, entities


class ClaimTemplate:
    """
    Represents a claim extraction template.
    
    Templates combine regex patterns with entity type constraints
    to identify and extract structured claims.
    """
    
    def __init__(
        self,
        name: str,
        claim_type: ClaimType,
        attribute: str,
        pattern: str,
        subject_type: EntityType,
        object_type: Optional[EntityType] = None,
        value_extractor: Optional[callable] = None
    ):
        """
        Initialize a claim template.
        
        Args:
            name: Template name (for logging)
            claim_type: Type of claim this template extracts
            attribute: Attribute being claimed
            pattern: Regex pattern with named groups
            subject_type: Expected entity type for subject
            object_type: Expected entity type for object (if any)
            value_extractor: Optional function to extract claim value
        """
        self.name = name
        self.claim_type = claim_type
        self.attribute = attribute
        self.pattern = re.compile(pattern, re.IGNORECASE)
        self.subject_type = subject_type
        self.object_type = object_type
        self.value_extractor = value_extractor


class ClaimTemplateEngine:
    """
    Rule-based claim extraction using templates.
    
    Combines regex patterns with spaCy dependency parsing
    to extract structured factual claims.
    """
    
    # Leadership role keywords
    LEADERSHIP_ROLES = [
        "CEO", "CFO", "CTO", "COO", "CIO", "CMO",
        "president", "chairman", "chairwoman", "chairperson",
        "director", "executive", "manager", "head",
        "founder", "co-founder", "cofounder",
        "chief executive", "chief financial", "chief technology",
        "chief operating", "chief information", "chief marketing"
    ]
    
    # Status change verbs
    STATUS_VERBS = [
        "resigned", "stepped down", "quit", "left", "departed",
        "retired", "fired", "terminated", "dismissed",
        "appointed", "named", "promoted", "elected", "hired"
    ]
    
    # Acquisition verbs
    ACQUISITION_VERBS = [
        "acquired", "bought", "purchased", "took over",
        "merged with", "merged into"
    ]
    
    def __init__(self, entity_extractor: Optional[EntityExtractor] = None):
        """
        Initialize the claim template engine.
        
        Args:
            entity_extractor: EntityExtractor instance (creates new if None)
        """
        self.entity_extractor = entity_extractor or EntityExtractor()
        self.templates = self._build_templates()
    
    def _build_templates(self) -> List[ClaimTemplate]:
        """Build the library of claim templates."""
        templates = []
        
        # Leadership templates: "<PERSON> is the CEO of <ORG>"
        roles_pattern = "|".join(self.LEADERSHIP_ROLES)
        templates.append(ClaimTemplate(
            name="leadership_is",
            claim_type=ClaimType.LEADERSHIP,
            attribute="role",
            pattern=rf"(?P<person>[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s+(?:is|was|has been|serves as|became)\s+(?:the\s+)?(?P<role>{roles_pattern})\s+(?:of|at|for)\s+(?P<org>[A-Z][\w\s&]+?)(?:[,.\s]|$)",
            subject_type=EntityType.PERSON,
            object_type=EntityType.ORG
        ))
        
        # Variant: "<ORG> CEO <PERSON>"
        templates.append(ClaimTemplate(
            name="leadership_title_first",
            claim_type=ClaimType.LEADERSHIP,
            attribute="role",
            pattern=rf"(?P<org>[A-Z][\w\s&]+?)\s+(?P<role>{roles_pattern})\s+(?P<person>[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)",
            subject_type=EntityType.PERSON,
            object_type=EntityType.ORG
        ))
        
        # Resignation templates: "<PERSON> resigned as <ROLE> of <ORG>"
        status_pattern = "|".join(self.STATUS_VERBS)
        templates.append(ClaimTemplate(
            name="status_change",
            claim_type=ClaimType.STATUS,
            attribute="status",
            pattern=rf"(?P<person>[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s+(?P<status>{status_pattern})\s+(?:as\s+)?(?:the\s+)?(?P<role>\w+)?\s*(?:of|at|from)?\s*(?P<org>[A-Z][\w\s&]+?)?(?:[,.\s]|$)",
            subject_type=EntityType.PERSON,
            object_type=EntityType.ORG
        ))
        
        # Acquisition templates: "<ORG> acquired <ORG>"
        acq_pattern = "|".join(self.ACQUISITION_VERBS)
        templates.append(ClaimTemplate(
            name="acquisition",
            claim_type=ClaimType.ACQUISITION,
            attribute="ownership",
            pattern=rf"(?P<acquirer>[A-Z][\w\s&]+?)\s+(?P<action>{acq_pattern})\s+(?P<target>[A-Z][\w\s&]+?)(?:\s+(?:for|in)\s+(?P<amount>[\$€£]?[\d,.]+\s*(?:billion|million|B|M)?))?",
            subject_type=EntityType.ORG,
            object_type=EntityType.ORG
        ))
        
        # Partnership templates: "<ORG> partnered with <ORG>"
        templates.append(ClaimTemplate(
            name="partnership",
            claim_type=ClaimType.PARTNERSHIP,
            attribute="partnership",
            pattern=r"(?P<org1>[A-Z][\w\s&]+?)\s+(?:partnered|teamed up|collaborated|joined forces)\s+with\s+(?P<org2>[A-Z][\w\s&]+?)(?:[,.\s]|$)",
            subject_type=EntityType.ORG,
            object_type=EntityType.ORG
        ))
        
        # Location templates: "<ORG> is headquartered in <GPE>"
        templates.append(ClaimTemplate(
            name="headquarters",
            claim_type=ClaimType.LOCATION,
            attribute="headquarters",
            pattern=r"(?P<org>[A-Z][\w\s&]+?)\s+(?:is|are)?\s*(?:headquartered|based|located)\s+in\s+(?P<location>[A-Z][\w\s,]+?)(?:[,.\s]|$)",
            subject_type=EntityType.ORG,
            object_type=EntityType.GPE
        ))
        
        # Employment: "<PERSON> joined <ORG>"
        templates.append(ClaimTemplate(
            name="employment_join",
            claim_type=ClaimType.EMPLOYMENT,
            attribute="employment",
            pattern=r"(?P<person>[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s+(?:joined|has joined|will join)\s+(?P<org>[A-Z][\w\s&]+?)(?:\s+as\s+(?P<role>\w+(?:\s+\w+)*))?(?:[,.\s]|$)",
            subject_type=EntityType.PERSON,
            object_type=EntityType.ORG
        ))
        
        return templates
    
    def _extract_with_template(
        self,
        sentence: str,
        template: ClaimTemplate,
        entities: List[ExtractedEntity]
    ) -> Optional[Dict]:
        """
        Try to extract a claim using a specific template.
        
        Args:
            sentence: Sentence to extract from
            template: Template to apply
            entities: Pre-extracted entities
            
        Returns:
            Extracted claim dict or None
        """
        match = template.pattern.search(sentence)
        if not match:
            return None
        
        groups = match.groupdict()
        
        # Try to match extracted entities with pattern groups
        claim_data = {
            "template": template.name,
            "claim_type": template.claim_type.value,
            "attribute": template.attribute,
            "groups": groups
        }
        
        return claim_data
    
    def _build_claim_value(
        self,
        template_name: str,
        groups: Dict[str, str],
        claim_type: str
    ) -> str:
        """
        Build the claim value string from template match groups.
        
        Args:
            template_name: Name of matched template
            groups: Regex match groups
            claim_type: Type of claim
            
        Returns:
            Formatted claim value
        """
        if claim_type == ClaimType.LEADERSHIP.value:
            role = groups.get("role", "executive")
            org = groups.get("org", "company")
            return f"{role} of {org}"
        
        elif claim_type == ClaimType.STATUS.value:
            status = groups.get("status", "left")
            role = groups.get("role")
            org = groups.get("org")
            if role and org:
                return f"{status} as {role} of {org}"
            elif org:
                return f"{status} from {org}"
            return status
        
        elif claim_type == ClaimType.ACQUISITION.value:
            action = groups.get("action", "acquired")
            target = groups.get("target", "company")
            amount = groups.get("amount")
            if amount:
                return f"{action} {target} for {amount}"
            return f"{action} {target}"
        
        elif claim_type == ClaimType.PARTNERSHIP.value:
            org2 = groups.get("org2", "company")
            return f"partnered with {org2}"
        
        elif claim_type == ClaimType.LOCATION.value:
            location = groups.get("location", "unknown")
            return f"headquartered in {location}"
        
        elif claim_type == ClaimType.EMPLOYMENT.value:
            org = groups.get("org", "company")
            role = groups.get("role")
            if role:
                return f"joined {org} as {role}"
            return f"joined {org}"
        
        return str(groups)
    
    def _get_subject_entity(
        self,
        template_name: str,
        groups: Dict[str, str],
        claim_type: str
    ) -> Tuple[str, str]:
        """
        Get the subject entity and type from match groups.
        
        Returns:
            Tuple of (entity_name, entity_type)
        """
        if claim_type in [ClaimType.LEADERSHIP.value, ClaimType.STATUS.value, ClaimType.EMPLOYMENT.value]:
            return groups.get("person", "Unknown"), EntityType.PERSON.value
        elif claim_type in [ClaimType.ACQUISITION.value]:
            return groups.get("acquirer", "Unknown"), EntityType.ORG.value
        elif claim_type in [ClaimType.PARTNERSHIP.value, ClaimType.LOCATION.value]:
            return groups.get("org", groups.get("org1", "Unknown")), EntityType.ORG.value
        
        return "Unknown", EntityType.ORG.value
    
    def extract_claims_from_sentence(
        self,
        sentence: str,
        entities: List[ExtractedEntity],
        source_info: Dict[str, str]
    ) -> List[ClaimRecord]:
        """
        Extract claims from a single sentence.
        
        Args:
            sentence: Sentence text
            entities: Pre-extracted entities
            source_info: Dict with source_url, source_name, article_id
            
        Returns:
            List of ClaimRecord objects
        """
        claims = []
        
        for template in self.templates:
            result = self._extract_with_template(sentence, template, entities)
            if result:
                groups = result["groups"]
                claim_type = result["claim_type"]
                
                # Build claim components
                entity, entity_type = self._get_subject_entity(
                    result["template"], groups, claim_type
                )
                claim_value = self._build_claim_value(
                    result["template"], groups, claim_type
                )
                
                # Skip if entity is generic
                if entity in ["Unknown", "company", ""]:
                    continue
                
                claim_id = ClaimRecord.generate_id(
                    entity=entity,
                    attribute=result["attribute"],
                    claim_value=claim_value,
                    source_url=source_info.get("source_url", "")
                )
                
                claim = ClaimRecord(
                    claim_id=claim_id,
                    entity=entity,
                    entity_type=entity_type,
                    attribute=result["attribute"],
                    claim_value=claim_value,
                    claim_type=claim_type,
                    source_url=source_info.get("source_url", ""),
                    source_name=source_info.get("source_name", ""),
                    article_id=source_info.get("article_id", ""),
                    sentence=sentence,
                    confidence=0.8  # Rule-based confidence
                )
                claims.append(claim)
        
        return claims
    
    def extract_claims_from_text(
        self,
        text: str,
        source_info: Dict[str, str]
    ) -> List[ClaimRecord]:
        """
        Extract all claims from a text document.
        
        Args:
            text: Full text to process
            source_info: Dict with source_url, source_name, article_id
            
        Returns:
            List of ClaimRecord objects
        """
        # Process text to get Doc and entities
        doc, entities = self.entity_extractor.get_doc_with_entities(text)
        
        all_claims = []
        
        # Process each sentence
        for sent in doc.sents:
            sentence_text = sent.text.strip()
            if len(sentence_text) < 20:  # Skip very short sentences
                continue
            
            # Get entities in this sentence's span
            sent_entities = [
                e for e in entities
                if e.start_char >= sent.start_char and e.end_char <= sent.end_char
            ]
            
            claims = self.extract_claims_from_sentence(
                sentence_text, sent_entities, source_info
            )
            all_claims.extend(claims)
        
        return all_claims


class ClaimNormalizer:
    """
    Normalizes entity names and claim values.
    
    Handles:
    - Casing normalization
    - Trimming and whitespace
    - Article removal
    - Simple coreference resolution
    """
    
    # Common articles and determiners to remove
    ARTICLES = ["the", "a", "an", "this", "that", "these", "those"]
    
    # Pronoun mappings for simple coreference
    PRONOUNS = {
        "he": "PERSON",
        "she": "PERSON",
        "they": "PERSON",  # Also ORG
        "him": "PERSON",
        "her": "PERSON",
        "his": "PERSON",
        "it": "ORG",
        "its": "ORG"
    }
    
    # Common name variants
    NAME_VARIANTS = {
        "elon musk": ["musk", "elon"],
        "jeff bezos": ["bezos", "jeff"],
        "tim cook": ["cook", "timothy cook"],
        "sundar pichai": ["pichai", "sundar"],
        "satya nadella": ["nadella", "satya"],
        "mark zuckerberg": ["zuckerberg", "mark"],
    }
    
    # Company name variants
    COMPANY_VARIANTS = {
        "apple": ["apple inc", "apple inc.", "apple computer"],
        "google": ["alphabet", "google llc", "google inc"],
        "microsoft": ["microsoft corp", "microsoft corporation"],
        "amazon": ["amazon.com", "amazon inc", "amazon.com inc"],
        "meta": ["facebook", "meta platforms", "facebook inc"],
        "tesla": ["tesla inc", "tesla motors"],
    }
    
    def __init__(self):
        """Initialize the claim normalizer."""
        # Build reverse lookup for variants
        self._person_canonical = {}
        for canonical, variants in self.NAME_VARIANTS.items():
            for variant in variants:
                self._person_canonical[variant.lower()] = canonical
            self._person_canonical[canonical.lower()] = canonical
        
        self._company_canonical = {}
        for canonical, variants in self.COMPANY_VARIANTS.items():
            for variant in variants:
                self._company_canonical[variant.lower()] = canonical
            self._company_canonical[canonical.lower()] = canonical
    
    def normalize_entity_name(
        self,
        name: str,
        entity_type: str
    ) -> str:
        """
        Normalize an entity name.
        
        Args:
            name: Entity name to normalize
            entity_type: Type of entity (PERSON, ORG, etc.)
            
        Returns:
            Normalized entity name
        """
        # Basic cleaning
        normalized = name.strip().lower()
        
        # Remove leading articles
        words = normalized.split()
        if words and words[0] in self.ARTICLES:
            words = words[1:]
        normalized = " ".join(words)
        
        # Try canonical lookup
        if entity_type == EntityType.PERSON.value:
            if normalized in self._person_canonical:
                return self._person_canonical[normalized]
            # Title case for unknown persons
            return name.strip().title()
        
        elif entity_type == EntityType.ORG.value:
            if normalized in self._company_canonical:
                return self._company_canonical[normalized]
            # Title case for unknown orgs
            return name.strip().title()
        
        return name.strip()
    
    def normalize_claim_value(self, claim_value: str) -> str:
        """
        Normalize a claim value.
        
        Args:
            claim_value: Claim value to normalize
            
        Returns:
            Normalized claim value
        """
        # Basic cleaning
        normalized = claim_value.strip().lower()
        
        # Normalize whitespace
        normalized = " ".join(normalized.split())
        
        # Remove trailing punctuation
        normalized = normalized.rstrip(".,;:")
        
        return normalized
    
    def resolve_coreference(
        self,
        text: str,
        pronoun: str,
        entities: List[ExtractedEntity]
    ) -> Optional[str]:
        """
        Simple coreference resolution for pronouns.
        
        Resolves pronouns to the most recent matching entity.
        
        Args:
            text: Source text
            pronoun: Pronoun to resolve
            entities: List of extracted entities
            
        Returns:
            Resolved entity name or None
        """
        pronoun_lower = pronoun.lower()
        if pronoun_lower not in self.PRONOUNS:
            return None
        
        expected_type = self.PRONOUNS[pronoun_lower]
        
        # Find the most recent entity of the expected type
        matching = [
            e for e in entities
            if e.entity_type == expected_type
        ]
        
        if matching:
            # Return the last mentioned entity
            return matching[-1].normalized_text
        
        return None
    
    def normalize_claim(self, claim: ClaimRecord) -> ClaimRecord:
        """
        Normalize all fields of a claim record.
        
        Args:
            claim: ClaimRecord to normalize
            
        Returns:
            Normalized ClaimRecord
        """
        return ClaimRecord(
            claim_id=claim.claim_id,
            entity=self.normalize_entity_name(claim.entity, claim.entity_type),
            entity_type=claim.entity_type,
            attribute=claim.attribute.lower(),
            claim_value=self.normalize_claim_value(claim.claim_value),
            claim_type=claim.claim_type,
            source_url=claim.source_url,
            source_name=claim.source_name,
            article_id=claim.article_id,
            sentence=claim.sentence,
            confidence=claim.confidence,
            extracted_at=claim.extracted_at
        )


def extract_claims_from_article(
    article_record: Dict[str, Any],
    entity_extractor: Optional[EntityExtractor] = None,
    claim_engine: Optional[ClaimTemplateEngine] = None,
    normalizer: Optional[ClaimNormalizer] = None
) -> List[ClaimRecord]:
    """
    Extract claims from an article record.
    
    This is the main entry point for claim extraction.
    
    Args:
        article_record: Article dictionary with keys:
            - id: Article ID
            - title: Article title
            - body: Article body text
            - source_url: Source URL
            - source_name: Source name
        entity_extractor: Optional EntityExtractor instance
        claim_engine: Optional ClaimTemplateEngine instance
        normalizer: Optional ClaimNormalizer instance
        
    Returns:
        List of normalized ClaimRecord objects
    """
    # Initialize components if not provided
    if entity_extractor is None:
        entity_extractor = EntityExtractor()
    
    if claim_engine is None:
        claim_engine = ClaimTemplateEngine(entity_extractor)
    
    if normalizer is None:
        normalizer = ClaimNormalizer()
    
    # Prepare source info
    source_info = {
        "article_id": article_record.get("id", ""),
        "source_url": article_record.get("source_url", ""),
        "source_name": article_record.get("source_name", "")
    }
    
    # Combine title and body for processing
    full_text = f"{article_record.get('title', '')}. {article_record.get('body', '')}"
    
    # Extract claims
    claims = claim_engine.extract_claims_from_text(full_text, source_info)
    
    # Normalize claims
    normalized_claims = [normalizer.normalize_claim(c) for c in claims]
    
    logger.info(f"Extracted {len(normalized_claims)} claims from article {source_info['article_id']}")
    
    return normalized_claims


# Singleton instances for batch processing
_default_extractor: Optional[EntityExtractor] = None
_default_engine: Optional[ClaimTemplateEngine] = None
_default_normalizer: Optional[ClaimNormalizer] = None


def get_default_components() -> Tuple[EntityExtractor, ClaimTemplateEngine, ClaimNormalizer]:
    """
    Get default singleton instances for batch processing.
    
    Returns:
        Tuple of (EntityExtractor, ClaimTemplateEngine, ClaimNormalizer)
    """
    global _default_extractor, _default_engine, _default_normalizer
    
    if _default_extractor is None:
        _default_extractor = EntityExtractor()
    if _default_engine is None:
        _default_engine = ClaimTemplateEngine(_default_extractor)
    if _default_normalizer is None:
        _default_normalizer = ClaimNormalizer()
    
    return _default_extractor, _default_engine, _default_normalizer


def process_articles_batch(
    articles: List[Dict[str, Any]]
) -> List[ClaimRecord]:
    """
    Process a batch of articles and extract claims.
    
    Args:
        articles: List of article dictionaries
        
    Returns:
        List of all extracted claims
    """
    extractor, engine, normalizer = get_default_components()
    
    all_claims = []
    for article in articles:
        try:
            claims = extract_claims_from_article(
                article, extractor, engine, normalizer
            )
            all_claims.extend(claims)
        except Exception as e:
            logger.error(f"Error processing article {article.get('id')}: {e}")
    
    return all_claims


def main():
    """Main entry point for testing claim extraction."""
    import argparse
    
    parser = argparse.ArgumentParser(description="SKDR Claim Extraction")
    parser.add_argument(
        "--text", "-t",
        help="Text to extract claims from"
    )
    parser.add_argument(
        "--file", "-f",
        help="JSON file containing articles"
    )
    
    args = parser.parse_args()
    
    if args.text:
        # Process single text
        article = {
            "id": "test",
            "title": "Test Article",
            "body": args.text,
            "source_url": "http://example.com/test",
            "source_name": "example.com"
        }
        claims = extract_claims_from_article(article)
        
        print(f"\nExtracted {len(claims)} claims:\n")
        for claim in claims:
            print(f"Entity: {claim.entity} ({claim.entity_type})")
            print(f"Attribute: {claim.attribute}")
            print(f"Value: {claim.claim_value}")
            print(f"Type: {claim.claim_type}")
            print(f"Sentence: {claim.sentence[:100]}...")
            print("-" * 50)
    
    elif args.file:
        # Process articles from file
        import json
        with open(args.file, "r") as f:
            articles = [json.loads(line) for line in f if line.strip()]
        
        claims = process_articles_batch(articles)
        
        print(f"\nExtracted {len(claims)} claims from {len(articles)} articles")
        
        # Output claims as JSON
        for claim in claims:
            print(claim.to_json())
    
    else:
        # Demo with sample text
        sample_text = """
        Tim Cook is the CEO of Apple Inc. The company is headquartered in Cupertino.
        Elon Musk resigned as chairman of Tesla following the SEC settlement.
        Microsoft acquired LinkedIn for $26.2 billion in 2016.
        Sundar Pichai has been the CEO of Alphabet since 2019.
        """
        
        article = {
            "id": "demo",
            "title": "Tech Industry News",
            "body": sample_text,
            "source_url": "http://example.com/demo",
            "source_name": "example.com"
        }
        
        claims = extract_claims_from_article(article)
        
        print(f"\nDemo: Extracted {len(claims)} claims:\n")
        for claim in claims:
            print(f"Entity: {claim.entity} ({claim.entity_type})")
            print(f"Attribute: {claim.attribute}")
            print(f"Value: {claim.claim_value}")
            print(f"Type: {claim.claim_type}")
            print("-" * 50)


if __name__ == "__main__":
    main()
