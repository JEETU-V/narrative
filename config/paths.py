"""Path configuration for the entire project"""
from pathlib import Path
from dataclasses import dataclass

@dataclass
class Paths:
    """Centralized path management"""
    
    # Project root
    ROOT = Path(__file__).parent.parent
    
    # Data directories
    DATA = ROOT / "data"
    RAW_DATA = DATA / "raw"
    PROCESSED_DATA = DATA / "processed"
    EMBEDDINGS = DATA / "embeddings"
    CACHE = DATA / "cache"
    
    # Model directories
    MODELS = ROOT / "models"
    TRAINED_MODELS = MODELS / "trained"
    BDH_MODELS = MODELS / "bdh"
    LLM_CACHE = MODELS / "llm_cache"
    
    # Source directories
    SRC = ROOT / "src"
    CORE = SRC / "core"
    NER = SRC / "ner"
    RETRIEVAL = SRC / "retrieval"
    REASONING = SRC / "reasoning"
    MODEL_DIR = SRC / "models"
    CONSISTENCY = SRC / "consistency"
    EVALUATION = SRC / "evaluation"
    UTILS = SRC / "utils"
    DEPLOYMENT = SRC / "deployment"
    TRAINING = SRC / "training"
    
    # Notebooks
    NOTEBOOKS = ROOT / "notebooks"
    
    # Scripts
    SCRIPTS = ROOT / "scripts"
    
    # Tests
    TESTS = ROOT / "tests"
    
    # API
    API = ROOT / "api"
    
    # Dashboard
    DASHBOARD = ROOT / "dashboard"
    
    # Docs
    DOCS = ROOT / "docs"
    
    # External models
    EXTERNAL_MODELS = ROOT / "external_models"
    
    @classmethod
    def create_directories(cls):
        """Create all necessary directories"""
        directories = [
            cls.RAW_DATA, cls.PROCESSED_DATA, cls.EMBEDDINGS, cls.CACHE,
            cls.TRAINED_MODELS, cls.BDH_MODELS, cls.LLM_CACHE,
            cls.EXTERNAL_MODELS
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        return cls

# Initialize paths
paths = Paths.create_directories()