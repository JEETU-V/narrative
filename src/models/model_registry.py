"""
Model registry for managing model versions, metadata, and deployment.
"""

import json
import yaml
import pickle
import hashlib
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict, field
from enum import Enum
import torch
import torch.nn as nn
import numpy as np
from version_utils import Version

class ModelStatus(Enum):
    """Model status enumeration."""
    EXPERIMENTAL = "experimental"
    TRAINING = "training"
    VALIDATED = "validated"
    PRODUCTION = "production"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"

class ModelFramework(Enum):
    """Supported model frameworks."""
    PYTORCH = "pytorch"
    TENSORFLOW = "tensorflow"
    ONNX = "onnx"
    HUGGINGFACE = "huggingface"

@dataclass
class ModelMetadata:
    """Metadata for a registered model."""
    name: str
    version: str
    framework: ModelFramework
    task_type: str
    description: str = ""
    author: str = ""
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    status: ModelStatus = ModelStatus.EXPERIMENTAL
    tags: List[str] = field(default_factory=list)
    dependencies: Dict[str, str] = field(default_factory=dict)
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    input_schema: Dict[str, Any] = field(default_factory=dict)
    output_schema: Dict[str, Any] = field(default_factory=dict)
    size_mb: float = 0.0
    checksum: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        data['framework'] = self.framework.value
        data['status'] = self.status.value
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ModelMetadata':
        """Create from dictionary."""
        data['framework'] = ModelFramework(data['framework'])
        data['status'] = ModelStatus(data['status'])
        return cls(**data)

class ModelVersion:
    """Represents a specific version of a model."""
    
    def __init__(self, metadata: ModelMetadata, model_path: Path):
        self.metadata = metadata
        self.model_path = model_path
        self._model = None
    
    def load_model(self, device: str = 'cpu') -> Any:
        """Load the model into memory."""
        if self._model is not None:
            return self._model
        
        model_path = self.model_path / "model.pth"
        
        if self.metadata.framework == ModelFramework.PYTORCH:
            # Load PyTorch model
            model_class = self._get_model_class()
            model = model_class(**self.metadata.hyperparameters)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            model.eval()
            self._model = model
        
        elif self.metadata.framework == ModelFramework.ONNX:
            # Load ONNX model
            import onnxruntime as ort
            self._model = ort.InferenceSession(str(model_path))
        
        else:
            raise ValueError(f"Unsupported framework: {self.metadata.framework}")
        
        return self._model
    
    def _get_model_class(self):
        """Get model class from registry."""
        # This would map model names to actual classes
        # For now, return a placeholder
        from transformer_custom import NarrativeTransformer
        from multimodal_encoder import MultimodalEncoder
        
        model_classes = {
            'NarrativeTransformer': NarrativeTransformer,
            'MultimodalEncoder': MultimodalEncoder,
        }
        
        return model_classes.get(self.metadata.name, nn.Module)
    
    def predict(self, input_data: Any, device: str = 'cpu') -> Any:
        """Make a prediction with the model."""
        model = self.load_model(device)
        
        if self.metadata.framework == ModelFramework.PYTORCH:
            with torch.no_grad():
                if isinstance(input_data, dict):
                    output = model(**input_data)
                else:
                    output = model(input_data)
                return output
        
        elif self.metadata.framework == ModelFramework.ONNX:
            # Prepare ONNX input
            if isinstance(input_data, dict):
                onnx_input = {k: v.numpy() if torch.is_tensor(v) else np.array(v) 
                             for k, v in input_data.items()}
            else:
                onnx_input = {self._model.get_inputs()[0].name: 
                             input_data.numpy() if torch.is_tensor(input_data) 
                             else np.array(input_data)}
            
            return self._model.run(None, onnx_input)
    
    def get_info(self) -> Dict[str, Any]:
        """Get information about this model version."""
        return {
            'name': self.metadata.name,
            'version': self.metadata.version,
            'status': self.metadata.status.value,
            'created_at': self.metadata.created_at,
            'metrics': self.metadata.metrics,
            'size_mb': self.metadata.size_mb
        }

class ModelRegistry:
    """Main model registry class."""
    
    def __init__(self, registry_path: Union[str, Path]):
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)
        
        # Load registry index
        self.index_path = self.registry_path / "index.json"
        self._index = self._load_index()
        
        # Cache for loaded models
        self._model_cache = {}
    
    def _load_index(self) -> Dict[str, Dict[str, Any]]:
        """Load registry index from disk."""
        if self.index_path.exists():
            with open(self.index_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_index(self):
        """Save registry index to disk."""
        with open(self.index_path, 'w') as f:
            json.dump(self._index, f, indent=2)
    
    def register_model(self, model: nn.Module, metadata: ModelMetadata, 
                      overwrite: bool = False) -> str:
        """
        Register a new model version.
        
        Args:
            model: The model to register
            metadata: Model metadata
            overwrite: Whether to overwrite existing version
        
        Returns:
            Version string
        """
        # Create model directory
        model_dir = self.registry_path / metadata.name / metadata.version
        if model_dir.exists() and not overwrite:
            raise ValueError(f"Model version {metadata.version} already exists for {metadata.name}")
        
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        if metadata.framework == ModelFramework.PYTORCH:
            model_path = model_dir / "model.pth"
            torch.save(model.state_dict(), model_path)
        
        # Calculate checksum
        with open(model_path, 'rb') as f:
            checksum = hashlib.sha256(f.read()).hexdigest()
        
        # Update metadata
        metadata.checksum = checksum
        metadata.size_mb = model_path.stat().st_size / (1024 * 1024)
        
        # Save metadata
        metadata_path = model_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata.to_dict(), f, indent=2)
        
        # Update index
        if metadata.name not in self._index:
            self._index[metadata.name] = {}
        
        self._index[metadata.name][metadata.version] = {
            'path': str(model_dir.relative_to(self.registry_path)),
            'status': metadata.status.value,
            'created_at': metadata.created_at
        }
        
        self._save_index()
        
        return metadata.version
    
    def get_model(self, name: str, version: str = None) -> ModelVersion:
        """
        Get a specific model version.
        
        Args:
            name: Model name
            version: Version string (defaults to latest)
        
        Returns:
            ModelVersion object
        """
        if name not in self._index:
            raise ValueError(f"Model {name} not found in registry")
        
        if version is None:
            # Get latest version
            versions = list(self._index[name].keys())
            version = max(versions, key=lambda v: Version(v))
        
        if version not in self._index[name]:
            raise ValueError(f"Version {version} not found for model {name}")
        
        # Load model
        model_dir = self.registry_path / self._index[name][version]['path']
        metadata_path = model_dir / "metadata.json"
        
        with open(metadata_path, 'r') as f:
            metadata_dict = json.load(f)
        
        metadata = ModelMetadata.from_dict(metadata_dict)
        
        return ModelVersion(metadata, model_dir)
    
    def list_models(self, filter_status: ModelStatus = None) -> List[Dict[str, Any]]:
        """
        List all models in registry.
        
        Args:
            filter_status: Filter by status
        
        Returns:
            List of model information
        """
        models = []
        
        for name, versions in self._index.items():
            for version, info in versions.items():
                if filter_status and info['status'] != filter_status.value:
                    continue
                
                model_dir = self.registry_path / info['path']
                metadata_path = model_dir / "metadata.json"
                
                if metadata_path.exists():
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    
                    models.append({
                        'name': name,
                        'version': version,
                        'status': info['status'],
                        'created_at': info['created_at'],
                        'description': metadata.get('description', ''),
                        'metrics': metadata.get('metrics', {})
                    })
        
        return sorted(models, key=lambda x: (x['name'], Version(x['version'])))
    
    def update_model_status(self, name: str, version: str, 
                           new_status: ModelStatus) -> None:
        """Update model status."""
        model_version = self.get_model(name, version)
        
        # Update metadata
        model_version.metadata.status = new_status
        model_version.metadata.updated_at = datetime.utcnow().isoformat()
        
        # Save updated metadata
        metadata_path = model_version.model_path / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(model_version.metadata.to_dict(), f, indent=2)
        
        # Update index
        self._index[name][version]['status'] = new_status.value
        self._save_index()
    
    def delete_model(self, name: str, version: str) -> None:
        """Delete a model version."""
        if name not in self._index or version not in self._index[name]:
            raise ValueError(f"Model {name} version {version} not found")
        
        # Delete model directory
        model_dir = self.registry_path / self._index[name][version]['path']
        if model_dir.exists():
            shutil.rmtree(model_dir)
        
        # Remove from index
        del self._index[name][version]
        
        # Remove model entry if no versions left
        if not self._index[name]:
            del self._index[name]
        
        self._save_index()
    
    def export_model(self, name: str, version: str, 
                    export_path: Path, format: str = 'onnx') -> None:
        """
        Export model to different format.
        
        Args:
            name: Model name
            version: Version string
            export_path: Path to export to
            format: Export format ('onnx', 'torchscript')
        """
        model_version = self.get_model(name, version)
        model = model_version.load_model()
        
        export_path = Path(export_path)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'onnx':
            # Export to ONNX
            dummy_input = torch.randn(1, 512, model_version.metadata.hyperparameters.get('d_model', 512))
            torch.onnx.export(
                model,
                dummy_input,
                export_path,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
            )
        
        elif format == 'torchscript':
            # Export to TorchScript
            dummy_input = torch.randn(1, 512, model_version.metadata.hyperparameters.get('d_model', 512))
            traced_script_module = torch.jit.trace(model, dummy_input)
            traced_script_module.save(str(export_path))
        
        else:
            raise ValueError(f"Unsupported export format: {format}")
    
    def compare_versions(self, name: str, version1: str, version2: str) -> Dict[str, Any]:
        """
        Compare two versions of a model.
        
        Args:
            name: Model name
            version1: First version
            version2: Second version
        
        Returns:
            Comparison results
        """
        model1 = self.get_model(name, version1)
        model2 = self.get_model(name, version2)
        
        comparison = {
            'versions': [version1, version2],
            'metrics_diff': {},
            'hyperparameters_diff': {},
            'status_diff': model1.metadata.status.value != model2.metadata.status.value
        }
        
        # Compare metrics
        all_metrics = set(model1.metadata.metrics.keys()) | set(model2.metadata.metrics.keys())
        for metric in all_metrics:
            val1 = model1.metadata.metrics.get(metric, 0)
            val2 = model2.metadata.metrics.get(metric, 0)
            comparison['metrics_diff'][metric] = {
                'version1': val1,
                'version2': val2,
                'difference': val2 - val1,
                'percent_change': ((val2 - val1) / val1 * 100) if val1 != 0 else float('inf')
            }
        
        # Compare hyperparameters
        all_params = set(model1.metadata.hyperparameters.keys()) | set(model2.metadata.hyperparameters.keys())
        for param in all_params:
            val1 = model1.metadata.hyperparameters.get(param)
            val2 = model2.metadata.hyperparameters.get(param)
            if val1 != val2:
                comparison['hyperparameters_diff'][param] = {
                    'version1': val1,
                    'version2': val2
                }
        
        return comparison
    
    def search_models(self, query: str, field: str = 'all') -> List[Dict[str, Any]]:
        """
        Search for models.
        
        Args:
            query: Search query
            field: Field to search in ('name', 'description', 'tags', 'all')
        
        Returns:
            List of matching models
        """
        results = []
        query_lower = query.lower()
        
        for name, versions in self._index.items():
            for version, info in versions.items():
                model_dir = self.registry_path / info['path']
                metadata_path = model_dir / "metadata.json"
                
                if not metadata_path.exists():
                    continue
                
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                match = False
                
                if field in ['name', 'all']:
                    if query_lower in name.lower():
                        match = True
                
                if not match and field in ['description', 'all']:
                    if query_lower in metadata.get('description', '').lower():
                        match = True
                
                if not match and field in ['tags', 'all']:
                    tags = [tag.lower() for tag in metadata.get('tags', [])]
                    if any(query_lower in tag for tag in tags):
                        match = True
                
                if match:
                    results.append({
                        'name': name,
                        'version': version,
                        'status': info['status'],
                        'description': metadata.get('description', ''),
                        'tags': metadata.get('tags', []),
                        'metrics': metadata.get('metrics', {})
                    })
        
        return results

class ModelDeployment:
    """Manages model deployment and serving."""
    
    def __init__(self, registry: ModelRegistry, deployment_dir: Path):
        self.registry = registry
        self.deployment_dir = Path(deployment_dir)
        self.deployment_dir.mkdir(parents=True, exist_ok=True)
        
        # Load deployment config
        self.config_path = self.deployment_dir / "deployment_config.yaml"
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load deployment configuration."""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        return {'deployments': {}}
    
    def _save_config(self):
        """Save deployment configuration."""
        with open(self.config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
    
    def deploy_model(self, name: str, version: str, 
                    endpoint_name: str = None) -> str:
        """
        Deploy a model version.
        
        Args:
            name: Model name
            version: Version string
            endpoint_name: Custom endpoint name
        
        Returns:
            Endpoint URL
        """
        model_version = self.registry.get_model(name, version)
        
        # Create endpoint name
        if endpoint_name is None:
            endpoint_name = f"{name.replace('_', '-')}-{version.replace('.', '-')}"
        
        # Create deployment directory
        deployment_path = self.deployment_dir / endpoint_name
        deployment_path.mkdir(exist_ok=True)
        
        # Copy model files
        model_files = list(model_version.model_path.glob("*"))
        for file in model_files:
            shutil.copy2(file, deployment_path / file.name)
        
        # Create deployment metadata
        deployment_metadata = {
            'model_name': name,
            'model_version': version,
            'endpoint_name': endpoint_name,
            'deployed_at': datetime.utcnow().isoformat(),
            'status': 'active',
            'metadata': model_version.metadata.to_dict()
        }
        
        metadata_path = deployment_path / "deployment_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(deployment_metadata, f, indent=2)
        
        # Update config
        if 'deployments' not in self.config:
            self.config['deployments'] = {}
        
        self.config['deployments'][endpoint_name] = {
            'model': name,
            'version': version,
            'path': str(deployment_path),
            'deployed_at': deployment_metadata['deployed_at'],
            'status': 'active'
        }
        
        self._save_config()
        
        # Return endpoint URL (in production, this would be a real URL)
        return f"/api/v1/models/{endpoint_name}"
    
    def list_deployments(self) -> List[Dict[str, Any]]:
        """List all active deployments."""
        deployments = []
        
        for endpoint_name, info in self.config.get('deployments', {}).items():
            deployment_path = Path(info['path'])
            metadata_path = deployment_path / "deployment_metadata.json"
            
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                deployments.append({
                    'endpoint_name': endpoint_name,
                    'model': info['model'],
                    'version': info['version'],
                    'deployed_at': info['deployed_at'],
                    'status': info['status'],
                    'metadata': metadata.get('metadata', {})
                })
        
        return deployments
    
    def undeploy_model(self, endpoint_name: str) -> None:
        """Undeploy a model."""
        if endpoint_name not in self.config.get('deployments', {}):
            raise ValueError(f"Deployment {endpoint_name} not found")
        
        # Remove deployment directory
        deployment_path = Path(self.config['deployments'][endpoint_name]['path'])
        if deployment_path.exists():
            shutil.rmtree(deployment_path)
        
        # Remove from config
        del self.config['deployments'][endpoint_name]
        self._save_config()
    
    def get_deployment_stats(self) -> Dict[str, Any]:
        """Get deployment statistics."""
        deployments = self.list_deployments()
        
        stats = {
            'total_deployments': len(deployments),
            'by_status': {},
            'by_model': {},
            'recent_deployments': []
        }
        
        # Count by status and model
        for dep in deployments:
            status = dep['status']
            model_name = dep['model']
            
            stats['by_status'][status] = stats['by_status'].get(status, 0) + 1
            stats['by_model'][model_name] = stats['by_model'].get(model_name, 0) + 1
        
        # Get recent deployments (last 7 days)
        week_ago = datetime.utcnow().timestamp() - 7 * 24 * 60 * 60
        
        for dep in deployments:
            deployed_at = datetime.fromisoformat(dep['deployed_at']).timestamp()
            if deployed_at > week_ago:
                stats['recent_deployments'].append(dep)
        
        return stats