"""Model configuration"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum

class ModelType(Enum):
    TRANSFORMER = "transformer"
    BDH = "bdh"
    ENSEMBLE = "ensemble"
    HYBRID = "hybrid"

class EmbeddingModelType(Enum):
    SENTENCE_TRANSFORMERS = "sentence-transformers"
    HUGGINGFACE = "huggingface"
    OPENAI = "openai"
    COHERE = "cohere"

class RetrievalStrategy(Enum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"
    GRAPH = "graph"

class ReasoningMethod(Enum):
    LLM = "llm"
    CONSTRAINT = "constraint"
    CAUSAL = "causal"
    TEMPORAL = "temporal"
    MULTI_AGENT = "multi_agent"

@dataclass
class ModelConfig:
    """Configuration for all models"""
    
    # Model type
    MODEL_TYPE: ModelType = ModelType.HYBRID
    
    # Embedding Models
    EMBEDDING_MODELS: List[Dict[str, Any]] = field(default_factory=lambda: [
        {
            "name": "all-mpnet-base-v2",
            "type": EmbeddingModelType.SENTENCE_TRANSFORMERS,
            "dimension": 768,
            "max_seq_length": 384
        },
        {
            "name": "e5-large-v2",
            "type": EmbeddingModelType.HUGGINGFACE,
            "dimension": 1024,
            "max_seq_length": 512
        },
        {
            "name": "bge-large-en-v1.5",
            "type": EmbeddingModelType.SENTENCE_TRANSFORMERS,
            "dimension": 1024,
            "max_seq_length": 512
        }
    ])
    
    # LLM Configuration
    LLM_PROVIDER: str = "openai"  # openai, anthropic, local, together
    LLM_MODEL: str = "gpt-4-turbo-preview"
    LOCAL_LLM_PATH: Optional[str] = None
    LOCAL_LLM_TYPE: Optional[str] = None  # llama2, mistral, etc.
    
    # NER Models
    NER_MODELS: List[Dict[str, Any]] = field(default_factory=lambda: [
        {
            "name": "en_core_web_trf",
            "type": "spacy",
            "language": "en"
        },
        {
            "name": "dslim/bert-base-NER",
            "type": "transformers",
            "aggregation_strategy": "simple"
        }
    ])
    
    # BDH Configuration (Track B)
    BDH_MODEL_PATH: str = "pathway/bdh-large"
    BDH_HIDDEN_SIZE: int = 1024
    BDH_NUM_LAYERS: int = 12
    BDH_NUM_HEADS: int = 16
    BDH_NUM_SPARSE_FEATURES: int = 10000
    BDH_SPARSITY_LEVEL: float = 0.1
    BDH_MEMORY_SIZE: int = 1000
    BDH_NUM_SEMANTIC_UNITS: int = 8
    BDH_GRAPH_NODES: int = 64
    BDH_GRAPH_LAYERS: int = 3
    
    # Attention Mechanisms
    USE_CROSS_ATTENTION: bool = True
    USE_HIERARCHICAL_ATTENTION: bool = True
    USE_SPARSE_ATTENTION: bool = True
    ATTENTION_HEADS: int = 8
    ATTENTION_DROPOUT: float = 0.1
    
    # Retrieval Settings
    RETRIEVAL_STRATEGY: RetrievalStrategy = RetrievalStrategy.HYBRID
    TOP_K_DENSE: int = 20
    TOP_K_SPARSE: int = 20
    TOP_K_GRAPH: int = 10
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    SIMILARITY_THRESHOLD: float = 0.7
    
    # Reasoning Settings
    REASONING_METHODS: List[ReasoningMethod] = field(default_factory=lambda: [
        ReasoningMethod.LLM,
        ReasoningMethod.CONSTRAINT,
        ReasoningMethod.CAUSAL,
        ReasoningMethod.TEMPORAL
    ])
    MAX_REASONING_STEPS: int = 10
    REASONING_TIMEOUT: int = 30
    
    # Ensemble Settings
    ENSEMBLE_CLASSIFIERS: List[str] = field(default_factory=lambda: [
        "xgboost", "lightgbm", "catboost", "random_forest", "neural"
    ])
    ENSEMBLE_WEIGHTS: List[float] = field(default_factory=lambda: [
        0.25, 0.25, 0.20, 0.15, 0.15
    ])
    
    # Training Configuration
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 1e-5
    NUM_EPOCHS: int = 10
    WARMUP_STEPS: int = 100
    GRADIENT_ACCUMULATION_STEPS: int = 4
    
    # Optimization
    USE_MIXED_PRECISION: bool = True
    USE_GRADIENT_CHECKPOINTING: bool = False
    USE_TF32: bool = True
    
    # Inference
    INFERENCE_BATCH_SIZE: int = 8
    USE_QUANTIZATION: bool = False
    QUANTIZATION_BITS: int = 8
    
    # Cache
    CACHE_EMBEDDINGS: bool = True
    CACHE_LLM_RESPONSES: bool = True
    CACHE_MAX_SIZE: int = 10000
    
    def get_embedding_model_names(self) -> List[str]:
        """Get list of embedding model names"""
        return [model["name"] for model in self.EMBEDDING_MODELS]
    
    def get_model_by_name(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get model configuration by name"""
        for model in self.EMBEDDING_MODELS:
            if model["name"] == model_name:
                return model
        return None

# Default model configuration
model_config = ModelConfig()