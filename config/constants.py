"""Project-wide constants"""
from enum import Enum

class EntityType(Enum):
    PERSON = "PERSON"
    ORGANIZATION = "ORGANIZATION"
    LOCATION = "LOCATION"
    DATE = "DATE"
    EVENT = "EVENT"
    OBJECT = "OBJECT"
    CONCEPT = "CONCEPT"

class RelationshipType(Enum):
    FAMILY = "family"
    FRIENDSHIP = "friendship"
    ROMANTIC = "romantic"
    PROFESSIONAL = "professional"
    ADVERSARIAL = "adversarial"
    MENTORSHIP = "mentorship"
    ALLIANCE = "alliance"

class ConsistencyLabel(Enum):
    CONSISTENT = 1
    INCONSISTENT = 0
    AMBIGUOUS = -1

class EvidenceType(Enum):
    TEXTUAL = "textual"
    TEMPORAL = "temporal"
    CHARACTER = "character"
    CAUSAL = "causal"
    THEMATIC = "thematic"

class ContradictionType(Enum):
    FACTUAL = "factual"
    TEMPORAL = "temporal"
    CHARACTER = "character"
    CAUSAL = "causal"
    LOGICAL = "logical"

# Model Constants
MAX_SEQUENCE_LENGTH = 512
MAX_CONTEXT_LENGTH = 4096
EMBEDDING_DIM = 768

# Processing Constants
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 100
MAX_PARALLEL_WORKERS = 8

# Cache Constants
CACHE_TTL = 3600  # 1 hour
CACHE_MAX_ENTRIES = 10000

# LLM Constants
LLM_MAX_TOKENS = 4000
LLM_TEMPERATURE = 0.1
LLM_MAX_RETRIES = 3

# Similarity Thresholds
HIGH_SIMILARITY = 0.8
MEDIUM_SIMILARITY = 0.6
LOW_SIMILARITY = 0.4

# Confidence Levels
HIGH_CONFIDENCE = 0.8
MEDIUM_CONFIDENCE = 0.6
LOW_CONFIDENCE = 0.4

# Error Messages
ERROR_MESSAGES = {
    "INVALID_INPUT": "Invalid input provided",
    "MODEL_LOAD_FAILED": "Failed to load model",
    "PROCESSING_TIMEOUT": "Processing timeout",
    "INSUFFICIENT_EVIDENCE": "Insufficient evidence for decision",
    "AMBIGUOUS_CASE": "Case is ambiguous and requires human review"
}

# Feature Names
FEATURE_NAMES = [
    "semantic_similarity",
    "temporal_consistency",
    "character_alignment",
    "causal_coherence",
    "thematic_consistency",
    "plot_integrity",
    "world_rules_compliance"
]