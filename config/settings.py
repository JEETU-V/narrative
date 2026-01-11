"""Application settings and configuration"""
import os
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from enum import Enum
import yaml
from pathlib import Path

class Environment(Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"

@dataclass
class Config:
    """Main configuration class"""
    
    # Environment
    ENVIRONMENT: Environment = Environment.DEVELOPMENT
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"
    
    # Paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    
    # Data settings
    MAX_NOVEL_LENGTH: int = 1_000_000  # characters
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 100
    MIN_CHUNK_SIZE: int = 200
    
    # Processing settings
    MAX_WORKERS: int = 4
    BATCH_SIZE: int = 16
    USE_GPU: bool = True
    GPU_DEVICE: str = "cuda:0"
    
    # Cache settings
    ENABLE_CACHING: bool = True
    CACHE_TTL: int = 3600  # 1 hour
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    
    # LLM settings
    LLM_TIMEOUT: int = 60
    LLM_MAX_RETRIES: int = 3
    LLM_TEMPERATURE: float = 0.1
    
    # Retrieval settings
    RETRIEVAL_TOP_K: int = 20
    RERANK_TOP_K: int = 10
    MIN_RELEVANCE_SCORE: float = 0.3
    
    # Model settings
    EMBEDDING_DIM: int = 768
    HIDDEN_SIZE: int = 1024
    DROPOUT_RATE: float = 0.1
    
    # Training settings
    LEARNING_RATE: float = 1e-5
    WARMUP_STEPS: int = 100
    WEIGHT_DECAY: float = 0.01
    MAX_GRAD_NORM: float = 1.0
    
    # Evaluation settings
    CONFIDENCE_THRESHOLD: float = 0.7
    MIN_EVIDENCE_COUNT: int = 5
    
    # Security
    ENABLE_INPUT_VALIDATION: bool = True
    MAX_INPUT_SIZE_MB: int = 10
    
    # Monitoring
    ENABLE_MONITORING: bool = True
    MONITORING_INTERVAL: int = 60  # seconds
    
    # Visualization
    GENERATE_VISUALIZATIONS: bool = True
    SAVE_VISUALIZATIONS: bool = True
    
    # External APIs
    OPENAI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    COHERE_API_KEY: Optional[str] = None
    
    @classmethod
    def from_yaml(cls, yaml_path: Path):
        """Load configuration from YAML file"""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Convert string environment to Enum
        if 'ENVIRONMENT' in config_dict:
            config_dict['ENVIRONMENT'] = Environment(config_dict['ENVIRONMENT'])
        
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Enum):
                result[key] = value.value
            elif isinstance(value, Path):
                result[key] = str(value)
            else:
                result[key] = value
        return result
    
    def update_from_env(self):
        """Update configuration from environment variables"""
        env_mappings = {
            'ENVIRONMENT': ('ENVIRONMENT', lambda x: Environment(x)),
            'DEBUG': ('DEBUG', lambda x: x.lower() == 'true'),
            'LOG_LEVEL': ('LOG_LEVEL', str),
            'MAX_WORKERS': ('MAX_WORKERS', int),
            'OPENAI_API_KEY': ('OPENAI_API_KEY', str),
            'ANTHROPIC_API_KEY': ('ANTHROPIC_API_KEY', str),
            'REDIS_HOST': ('REDIS_HOST', str),
            'REDIS_PORT': ('REDIS_PORT', int),
        }
        
        for env_var, (config_attr, converter) in env_mappings.items():
            if env_var in os.environ:
                setattr(self, config_attr, converter(os.environ[env_var]))
        
        return self

# Default configuration
config = Config()