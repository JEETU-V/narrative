"""
Configuration management for narrative analysis system.
Supports YAML, JSON, and environment variables.
"""

import yaml
import json
import os
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field, asdict
from pathlib import Path
from enum import Enum

class ModelType(Enum):
    TRANSFORMER = "transformer"
    MULTIMODAL = "multimodal"
    CONTRASTIVE = "contrastive"

class ProcessingMode(Enum):
    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    DISTRIBUTED = "distributed"

@dataclass
class ModelConfig:
    """Model configuration."""
    name: str
    type: ModelType
    version: str = "1.0.0"
    path: str = "models/"
    device: str = "auto"  # auto, cpu, cuda
    batch_size: int = 32
    quantization: bool = False
    half_precision: bool = False
    cache_size: int = 1000

@dataclass
class AnalysisConfig:
    """Analysis configuration."""
    enabled_components: Dict[str, bool] = field(default_factory=lambda: {
        "consistency": True,
        "dialogue": True,
        "timeline": True,
        "world_rules": True,
        "foreshadowing": True,
        "plot_holes": True,
        "entities": True,
        "characters": True,
        "emotions": True
    })
    
    processing_mode: ProcessingMode = ProcessingMode.PARALLEL
    max_workers: int = 4
    cache_results: bool = True
    cache_ttl: int = 3600  # seconds
    
    # Thresholds
    confidence_threshold: float = 0.7
    severity_threshold: str = "medium"  # low, medium, high, critical
    
    # Output
    output_format: str = "json"  # json, html, pdf, markdown
    save_reports: bool = True
    report_dir: str = "reports/"

@dataclass
class APIConfig:
    """API configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    timeout: int = 30
    rate_limit: int = 100  # requests per minute
    enable_auth: bool = False
    api_keys: List[str] = field(default_factory=list)
    
    # CORS
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    cors_methods: List[str] = field(default_factory=lambda: ["*"])
    cors_headers: List[str] = field(default_factory=lambda: ["*"])

@dataclass
class DatabaseConfig:
    """Database configuration."""
    type: str = "sqlite"  # sqlite, postgres, mysql
    host: str = "localhost"
    port: int = 5432
    database: str = "narrative_analysis"
    username: str = ""
    password: str = ""
    
    # Connection pooling
    pool_size: int = 10
    max_overflow: int = 20
    pool_timeout: int = 30

@dataclass
class MonitoringConfig:
    """Monitoring configuration."""
    enable_metrics: bool = True
    enable_tracing: bool = True
    enable_logging: bool = True
    
    # Alert thresholds
    cpu_threshold: float = 80.0
    memory_threshold: float = 85.0
    disk_threshold: float = 90.0
    error_rate_threshold: float = 5.0
    
    # Reporting
    metrics_port: int = 9090
    log_level: str = "INFO"
    log_file: str = "logs/narrative_analysis.log"

@dataclass
class SystemConfig:
    """Complete system configuration."""
    environment: str = "development"  # development, staging, production
    debug: bool = False
    log_level: str = "INFO"
    
    # Paths
    data_dir: str = "data/"
    model_dir: str = "models/"
    cache_dir: str = "cache/"
    log_dir: str = "logs/"
    
    # Components
    models: Dict[str, ModelConfig] = field(default_factory=dict)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    api: APIConfig = field(default_factory=APIConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)

class ConfigManager:
    """Manages configuration loading and validation."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self.config = SystemConfig()
        self._load_config()
    
    def _load_config(self):
        """Load configuration from file or environment."""
        # Try to load from file
        if self.config_path and Path(self.config_path).exists():
            self._load_from_file(self.config_path)
        else:
            # Try default locations
            default_paths = [
                "config.yaml",
                "config.yml", 
                "config.json",
                "config/config.yaml",
                "config/config.json"
            ]
            
            for path in default_paths:
                if Path(path).exists():
                    self._load_from_file(path)
                    break
        
        # Override with environment variables
        self._load_from_env()
        
        # Validate configuration
        self._validate_config()
    
    def _load_from_file(self, path: str):
        """Load configuration from YAML or JSON file."""
        path_obj = Path(path)
        
        if path_obj.suffix in ['.yaml', '.yml']:
            with open(path_obj, 'r') as f:
                data = yaml.safe_load(f)
        elif path_obj.suffix == '.json':
            with open(path_obj, 'r') as f:
                data = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {path_obj.suffix}")
        
        # Update config with file data
        self._update_config(data)
    
    def _load_from_env(self):
        """Load configuration from environment variables."""
        env_mappings = {
            # System
            "NARRATIVE_ENVIRONMENT": ("environment", str),
            "NARRATIVE_DEBUG": ("debug", lambda x: x.lower() == "true"),
            "NARRATIVE_LOG_LEVEL": ("log_level", str),
            
            # Paths
            "NARRATIVE_DATA_DIR": ("data_dir", str),
            "NARRATIVE_MODEL_DIR": ("model_dir", str),
            
            # API
            "NARRATIVE_API_HOST": ("api.host", str),
            "NARRATIVE_API_PORT": ("api.port", int),
            "NARRATIVE_API_WORKERS": ("api.workers", int),
            
            # Database
            "NARRATIVE_DB_TYPE": ("database.type", str),
            "NARRATIVE_DB_HOST": ("database.host", str),
            "NARRATIVE_DB_PORT": ("database.port", int),
            "NARRATIVE_DB_NAME": ("database.database", str),
            "NARRATIVE_DB_USER": ("database.username", str),
            "NARRATIVE_DB_PASSWORD": ("database.password", str),
            
            # Analysis
            "NARRATIVE_CONFIDENCE_THRESHOLD": ("analysis.confidence_threshold", float),
            "NARRATIVE_SEVERITY_THRESHOLD": ("analysis.severity_threshold", str),
        }
        
        for env_var, (config_path, converter) in env_mappings.items():
            if env_var in os.environ:
                value = os.environ[env_var]
                
                try:
                    converted_value = converter(value)
                    
                    # Set nested attribute
                    self._set_nested_attribute(config_path, converted_value)
                    
                except ValueError as e:
                    print(f"Warning: Failed to convert {env_var}={value}: {e}")
    
    def _set_nested_attribute(self, path: str, value: Any):
        """Set nested attribute using dot notation."""
        parts = path.split('.')
        obj = self.config
        
        for part in parts[:-1]:
            if not hasattr(obj, part):
                setattr(obj, part, type(obj)())
            obj = getattr(obj, part)
        
        setattr(obj, parts[-1], value)
    
    def _update_config(self, data: Dict[str, Any]):
        """Update configuration with dictionary data."""
        def update_dataclass(dc_instance, updates: Dict):
            for key, value in updates.items():
                if hasattr(dc_instance, key):
                    current_value = getattr(dc_instance, key)
                    
                    if isinstance(current_value, dict) and isinstance(value, dict):
                        # Merge dictionaries
                        current_value.update(value)
                    elif hasattr(current_value, '__dataclass_fields__') and isinstance(value, dict):
                        # Recursively update dataclass
                        update_dataclass(current_value, value)
                    else:
                        # Direct assignment
                        setattr(dc_instance, key, value)
        
        update_dataclass(self.config, data)
    
    def _validate_config(self):
        """Validate configuration."""
        errors = []
        
        # Validate paths
        for path_attr in ['data_dir', 'model_dir', 'cache_dir', 'log_dir']:
            path = getattr(self.config, path_attr)
            if not Path(path).exists():
                try:
                    Path(path).mkdir(parents=True, exist_ok=True)
                except Exception as e:
                    errors.append(f"Failed to create directory {path}: {e}")
        
        # Validate API config
        if self.config.api.port < 1 or self.config.api.port > 65535:
            errors.append(f"Invalid API port: {self.config.api.port}")
        
        # Validate analysis config
        if self.config.analysis.confidence_threshold < 0 or self.config.analysis.confidence_threshold > 1:
            errors.append(f"Invalid confidence threshold: {self.config.analysis.confidence_threshold}")
        
        # Validate monitoring thresholds
        monitoring = self.config.monitoring
        for threshold_name in ['cpu_threshold', 'memory_threshold', 'disk_threshold', 'error_rate_threshold']:
            threshold = getattr(monitoring, threshold_name)
            if threshold < 0 or threshold > 100:
                errors.append(f"Invalid {threshold_name}: {threshold}")
        
        if errors:
            raise ValueError(f"Configuration validation failed:\n" + "\n".join(errors))
    
    def save(self, path: str = "config.yaml"):
        """Save configuration to file."""
        path_obj = Path(path)
        
        # Convert to dict
        config_dict = asdict(self.config)
        
        if path_obj.suffix in ['.yaml', '.yml']:
            with open(path_obj, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False)
        elif path_obj.suffix == '.json':
            with open(path_obj, 'w') as f:
                json.dump(config_dict, f, indent=2)
        else:
            raise ValueError(f"Unsupported config file format: {path_obj.suffix}")
    
    def get_model_config(self, model_name: str) -> Optional[ModelConfig]:
        """Get configuration for specific model."""
        return self.config.models.get(model_name)
    
    def update_model_config(self, model_name: str, config: ModelConfig):
        """Update model configuration."""
        self.config.models[model_name] = config
    
    def get_for_environment(self) -> Dict[str, Any]:
        """Get environment-specific configuration."""
        env = self.config.environment
        
        # Default config
        config = asdict(self.config)
        
        # Environment-specific overrides
        if env == "production":
            config['debug'] = False
            config['log_level'] = "WARNING"
            config['api']['rate_limit'] = 1000
            config['analysis']['cache_results'] = True
        
        elif env == "staging":
            config['debug'] = False
            config['log_level'] = "INFO"
        
        elif env == "development":
            config['debug'] = True
            config['log_level'] = "DEBUG"
        
        return config
    
    def create_default_config(self) -> Dict[str, Any]:
        """Create default configuration."""
        return {
            "environment": "development",
            "debug": True,
            "log_level": "INFO",
            "data_dir": "data/",
            "model_dir": "models/",
            "cache_dir": "cache/",
            "log_dir": "logs/",
            "models": {
                "narrative_transformer": {
                    "name": "narrative_transformer",
                    "type": "transformer",
                    "version": "1.0.0",
                    "path": "models/narrative_transformer/",
                    "device": "auto",
                    "batch_size": 32,
                    "quantization": False,
                    "half_precision": False,
                    "cache_size": 1000
                }
            },
            "analysis": {
                "enabled_components": {
                    "consistency": True,
                    "dialogue": True,
                    "timeline": True,
                    "world_rules": True,
                    "foreshadowing": True,
                    "plot_holes": True,
                    "entities": True,
                    "characters": True,
                    "emotions": True
                },
                "processing_mode": "parallel",
                "max_workers": 4,
                "cache_results": True,
                "cache_ttl": 3600,
                "confidence_threshold": 0.7,
                "severity_threshold": "medium",
                "output_format": "json",
                "save_reports": True,
                "report_dir": "reports/"
            },
            "api": {
                "host": "0.0.0.0",
                "port": 8000,
                "workers": 4,
                "timeout": 30,
                "rate_limit": 100,
                "enable_auth": False,
                "api_keys": [],
                "cors_origins": ["*"],
                "cors_methods": ["*"],
                "cors_headers": ["*"]
            },
            "database": {
                "type": "sqlite",
                "host": "localhost",
                "port": 5432,
                "database": "narrative_analysis.db",
                "username": "",
                "password": "",
                "pool_size": 10,
                "max_overflow": 20,
                "pool_timeout": 30
            },
            "monitoring": {
                "enable_metrics": True,
                "enable_tracing": True,
                "enable_logging": True,
                "cpu_threshold": 80.0,
                "memory_threshold": 85.0,
                "disk_threshold": 90.0,
                "error_rate_threshold": 5.0,
                "metrics_port": 9090,
                "log_level": "INFO",
                "log_file": "logs/narrative_analysis.log"
            }
        }

# Singleton instance
_config_manager = None

def get_config() -> ConfigManager:
    """Get global configuration manager."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager

def init_config(config_path: Optional[str] = None) -> ConfigManager:
    """Initialize global configuration."""
    global _config_manager
    _config_manager = ConfigManager(config_path)
    return _config_manager

# Example usage
if __name__ == "__main__":
    # Create default config
    config = get_config()
    
    # Save to file
    config.save("config/default.yaml")
    
    print("Default configuration created:")
    print(yaml.dump(asdict(config.config), default_flow_style=False))