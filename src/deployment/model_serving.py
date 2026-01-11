"""
Model serving and inference endpoints for production deployment.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Union
import numpy as np
import json
from datetime import datetime
from pathlib import Path
import pickle
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
import asyncio
from contextlib import contextmanager
import logging
from dataclasses import dataclass
from enum import Enum

# Import model components
from transformer_custom import NarrativeTransformer
from multimodal_encoder import MultimodalEncoder
from contrastive_learner import ContrastiveLearner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelStatus(Enum):
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"
    UNLOADING = "unloading"

@dataclass
class ModelConfig:
    """Model configuration for serving."""
    model_name: str
    model_version: str
    model_path: Path
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 32
    max_sequence_length: int = 512
    quantization: bool = False
    half_precision: bool = False
    cache_size: int = 1000

class InferenceRequest:
    """Inference request container."""
    
    def __init__(self, request_id: str, inputs: Any, metadata: Optional[Dict] = None):
        self.request_id = request_id
        self.inputs = inputs
        self.metadata = metadata or {}
        self.timestamp = datetime.now()
        self.priority = self.metadata.get('priority', 1)  # 1-10, higher is more urgent
    
    def __lt__(self, other):
        # For priority queue
        return self.priority < other.priority

class InferenceResult:
    """Inference result container."""
    
    def __init__(self, request_id: str, outputs: Any, 
                 processing_time: float, metadata: Optional[Dict] = None):
        self.request_id = request_id
        self.outputs = outputs
        self.processing_time = processing_time
        self.metadata = metadata or {}
        self.timestamp = datetime.now()

class ModelCache:
    """LRU cache for model outputs."""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache = {}
        self.access_order = []
    
    def get(self, key: str) -> Optional[Any]:
        """Get item from cache."""
        if key in self.cache:
            # Update access order
            self.access_order.remove(key)
            self.access_order.append(key)
            return self.cache[key]
        return None
    
    def put(self, key: str, value: Any):
        """Put item in cache."""
        if len(self.cache) >= self.max_size:
            # Remove least recently used
            lru_key = self.access_order.pop(0)
            del self.cache[lru_key]
        
        self.cache[key] = value
        self.access_order.append(key)
    
    def clear(self):
        """Clear cache."""
        self.cache.clear()
        self.access_order.clear()
    
    def size(self) -> int:
        """Get cache size."""
        return len(self.cache)

class ModelServer:
    """Main model server for handling inference requests."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None
        self.status = ModelStatus.LOADING
        self.cache = ModelCache(config.cache_size)
        self.request_queue = []
        self.processing = False
        self.stats = {
            'total_requests': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'total_processing_time': 0,
            'errors': 0
        }
        
        # Thread pool for parallel processing
        self.thread_pool = ThreadPoolExecutor(max_workers=4)
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load model from disk."""
        try:
            logger.info(f"Loading model {self.config.model_name} v{self.config.model_version}")
            
            # Determine model type and load accordingly
            model_path = self.config.model_path
            
            if (model_path / "config.json").exists():
                # Load transformer model
                with open(model_path / "config.json", 'r') as f:
                    model_config = json.load(f)
                
                model_type = model_config.get('model_type', 'transformer')
                
                if model_type == 'narrative_transformer':
                    self.model = NarrativeTransformer(
                        d_model=model_config.get('d_model', 512),
                        nhead=model_config.get('nhead', 8),
                        num_layers=model_config.get('num_layers', 6)
                    )
                elif model_type == 'multimodal_encoder':
                    self.model = MultimodalEncoder(
                        text_model_name=model_config.get('text_model', 'bert-base-uncased'),
                        image_model_name=model_config.get('image_model', 'vit-base-patch16-224')
                    )
                else:
                    raise ValueError(f"Unknown model type: {model_type}")
                
                # Load weights
                weights_path = model_path / "model.pth"
                self.model.load_state_dict(torch.load(weights_path, map_location=self.config.device))
            
            else:
                # Try to load as pickle
                with open(model_path / "model.pkl", 'rb') as f:
                    self.model = pickle.load(f)
            
            # Move to device
            self.model.to(self.config.device)
            
            # Set to eval mode
            self.model.eval()
            
            # Apply optimizations
            if self.config.half_precision:
                self.model.half()
            
            if self.config.quantization:
                try:
                    self.model = torch.quantization.quantize_dynamic(
                        self.model, {torch.nn.Linear}, dtype=torch.qint8
                    )
                except:
                    logger.warning("Quantization not supported for this model")
            
            self.status = ModelStatus.READY
            logger.info(f"Model loaded successfully on {self.config.device}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.status = ModelStatus.ERROR
            raise
    
    async def predict(self, inputs: Any, metadata: Optional[Dict] = None) -> InferenceResult:
        """Make prediction with the model."""
        request_id = hashlib.md5(str(inputs).encode()).hexdigest()
        request = InferenceRequest(request_id, inputs, metadata)
        
        # Check cache first
        cache_key = self._generate_cache_key(inputs)
        cached_result = self.cache.get(cache_key)
        
        if cached_result:
            self.stats['cache_hits'] += 1
            return InferenceResult(
                request_id=request_id,
                outputs=cached_result,
                processing_time=0.0,
                metadata={'cached': True}
            )
        
        self.stats['cache_misses'] += 1
        self.stats['total_requests'] += 1
        
        # Process request
        start_time = time.time()
        
        try:
            # Preprocess inputs
            processed_inputs = self._preprocess(inputs)
            
            # Make prediction
            with torch.no_grad():
                outputs = self._forward(processed_inputs)
            
            # Postprocess outputs
            processed_outputs = self._postprocess(outputs)
            
            processing_time = time.time() - start_time
            self.stats['total_processing_time'] += processing_time
            
            # Cache result
            self.cache.put(cache_key, processed_outputs)
            
            return InferenceResult(
                request_id=request_id,
                outputs=processed_outputs,
                processing_time=processing_time,
                metadata={'cached': False}
            )
            
        except Exception as e:
            self.stats['errors'] += 1
            logger.error(f"Inference failed: {e}")
            raise
    
    def _generate_cache_key(self, inputs: Any) -> str:
        """Generate cache key from inputs."""
        if isinstance(inputs, dict):
            key_parts = []
            for k, v in sorted(inputs.items()):
                if isinstance(v, (str, int, float, bool)):
                    key_parts.append(f"{k}:{v}")
                elif isinstance(v, np.ndarray):
                    key_parts.append(f"{k}:{hashlib.md5(v.tobytes()).hexdigest()}")
                elif isinstance(v, torch.Tensor):
                    key_parts.append(f"{k}:{hashlib.md5(v.cpu().numpy().tobytes()).hexdigest()}")
            return hashlib.md5('|'.join(key_parts).encode()).hexdigest()
        else:
            return hashlib.md5(str(inputs).encode()).hexdigest()
    
    def _preprocess(self, inputs: Any) -> Any:
        """Preprocess inputs for model."""
        # This should be customized per model type
        if isinstance(self.model, NarrativeTransformer):
            # Preprocess for narrative transformer
            if isinstance(inputs, str):
                # Tokenize text
                # In production, use proper tokenizer
                tokenized = self._tokenize_text(inputs)
                return {'input_ids': tokenized}
            elif isinstance(inputs, dict):
                return inputs
        
        elif isinstance(self.model, MultimodalEncoder):
            # Preprocess for multimodal encoder
            if 'text' in inputs and 'image' in inputs:
                return {
                    'text': inputs['text'],
                    'image': self._preprocess_image(inputs['image'])
                }
        
        return inputs
    
    def _tokenize_text(self, text: str, max_length: int = None) -> torch.Tensor:
        """Simple tokenization for text."""
        if max_length is None:
            max_length = self.config.max_sequence_length
        
        # Simple word-based tokenization (replace with proper tokenizer in production)
        words = text.split()
        word_to_id = {}  # Would be loaded from vocabulary
        token_ids = []
        
        for word in words[:max_length]:
            if word not in word_to_id:
                word_to_id[word] = len(word_to_id) + 1  # 0 for padding
            token_ids.append(word_to_id[word])
        
        # Pad to max length
        if len(token_ids) < max_length:
            token_ids.extend([0] * (max_length - len(token_ids)))
        
        return torch.tensor([token_ids])
    
    def _preprocess_image(self, image_data: Any) -> Any:
        """Preprocess image data."""
        # This should be customized based on image format
        # For now, return as-is
        return image_data
    
    def _forward(self, inputs: Any) -> Any:
        """Forward pass through model."""
        if isinstance(inputs, dict):
            return self.model(**inputs)
        else:
            return self.model(inputs)
    
    def _postprocess(self, outputs: Any) -> Any:
        """Postprocess model outputs."""
        # Convert tensors to Python types
        if isinstance(outputs, torch.Tensor):
            outputs = outputs.cpu().numpy().tolist()
        elif isinstance(outputs, dict):
            outputs = {k: self._convert_tensor(v) for k, v in outputs.items()}
        elif isinstance(outputs, (list, tuple)):
            outputs = [self._convert_tensor(v) for v in outputs]
        
        return outputs
    
    def _convert_tensor(self, value: Any) -> Any:
        """Convert tensor to Python type."""
        if isinstance(value, torch.Tensor):
            return value.cpu().numpy().tolist()
        elif isinstance(value, np.ndarray):
            return value.tolist()
        else:
            return value
    
    def get_stats(self) -> Dict[str, Any]:
        """Get server statistics."""
        avg_processing_time = 0
        if self.stats['total_requests'] > 0:
            avg_processing_time = self.stats['total_processing_time'] / self.stats['total_requests']
        
        cache_hit_rate = 0
        total_cache_access = self.stats['cache_hits'] + self.stats['cache_misses']
        if total_cache_access > 0:
            cache_hit_rate = self.stats['cache_hits'] / total_cache_access
        
        return {
            'status': self.status.value,
            'total_requests': self.stats['total_requests'],
            'cache_hits': self.stats['cache_hits'],
            'cache_misses': self.stats['cache_misses'],
            'cache_hit_rate': cache_hit_rate,
            'avg_processing_time': avg_processing_time,
            'errors': self.stats['errors'],
            'cache_size': self.cache.size(),
            'device': self.config.device
        }
    
    def clear_cache(self):
        """Clear the inference cache."""
        self.cache.clear()
        logger.info("Cache cleared")
    
    def unload(self):
        """Unload model from memory."""
        self.status = ModelStatus.UNLOADING
        
        # Clear cache
        self.cache.clear()
        
        # Delete model
        del self.model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        self.status = ModelStatus.READY
        logger.info("Model unloaded")

class ModelServerManager:
    """Manages multiple model servers."""
    
    def __init__(self):
        self.servers: Dict[str, ModelServer] = {}
        self.server_configs: Dict[str, ModelConfig] = {}
        
    def register_server(self, config: ModelConfig) -> str:
        """Register a new model server."""
        server_id = f"{config.model_name}_{config.model_version}"
        
        if server_id in self.servers:
            logger.warning(f"Server {server_id} already registered")
            return server_id
        
        try:
            server = ModelServer(config)
            self.servers[server_id] = server
            self.server_configs[server_id] = config
            
            logger.info(f"Registered server {server_id}")
            return server_id
            
        except Exception as e:
            logger.error(f"Failed to register server {server_id}: {e}")
            raise
    
    async def predict(self, server_id: str, inputs: Any, 
                     metadata: Optional[Dict] = None) -> InferenceResult:
        """Make prediction using specific server."""
        if server_id not in self.servers:
            raise ValueError(f"Server {server_id} not found")
        
        server = self.servers[server_id]
        
        if server.status != ModelStatus.READY:
            raise RuntimeError(f"Server {server_id} is not ready (status: {server.status})")
        
        return await server.predict(inputs, metadata)
    
    def get_server_stats(self, server_id: str) -> Optional[Dict[str, Any]]:
        """Get statistics for a server."""
        if server_id in self.servers:
            return self.servers[server_id].get_stats()
        return None
    
    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all servers."""
        return {server_id: server.get_stats() for server_id, server in self.servers.items()}
    
    def clear_server_cache(self, server_id: str):
        """Clear cache for specific server."""
        if server_id in self.servers:
            self.servers[server_id].clear_cache()
    
    def unload_server(self, server_id: str):
        """Unload specific server."""
        if server_id in self.servers:
            self.servers[server_id].unload()
            del self.servers[server_id]
            del self.server_configs[server_id]
    
    def list_servers(self) -> List[Dict[str, Any]]:
        """List all registered servers."""
        servers_list = []
        
        for server_id, server in self.servers.items():
            config = self.server_configs[server_id]
            stats = server.get_stats()
            
            servers_list.append({
                'server_id': server_id,
                'model_name': config.model_name,
                'model_version': config.model_version,
                'status': stats['status'],
                'device': config.device,
                'total_requests': stats['total_requests'],
                'cache_hit_rate': stats['cache_hit_rate']
            })
        
        return servers_list

class InferenceEndpoint:
    """HTTP endpoint for model inference."""
    
    def __init__(self, server_manager: ModelServerManager, host: str = "0.0.0.0", port: int = 8080):
        self.server_manager = server_manager
        self.host = host
        self.port = port
        
        # Initialize FastAPI app
        self._init_fastapi()
    
    def _init_fastapi(self):
        """Initialize FastAPI application."""
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import JSONResponse
        import uvicorn
        
        self.app = FastAPI(title="Model Inference API", version="1.0.0")
        
        # Add middleware
        @self.app.middleware("http")
        async def add_process_time_header(request: Request, call_next):
            start_time = time.time()
            response = await call_next(request)
            process_time = time.time() - start_time
            response.headers["X-Process-Time"] = str(process_time)
            return response
        
        # Define routes
        @self.app.get("/")
        async def root():
            return {"message": "Model Inference API", "status": "active"}
        
        @self.app.get("/health")
        async def health():
            return {"status": "healthy", "timestamp": datetime.now().isoformat()}
        
        @self.app.get("/servers")
        async def list_servers():
            servers = self.server_manager.list_servers()
            return {"servers": servers}
        
        @self.app.get("/servers/{server_id}/stats")
        async def get_server_stats(server_id: str):
            stats = self.server_manager.get_server_stats(server_id)
            if not stats:
                raise HTTPException(status_code=404, detail="Server not found")
            return stats
        
        @self.app.post("/servers/{server_id}/predict")
        async def predict(server_id: str, request: Request):
            try:
                data = await request.json()
                inputs = data.get("inputs")
                metadata = data.get("metadata", {})
                
                if inputs is None:
                    raise HTTPException(status_code=400, detail="No inputs provided")
                
                result = await self.server_manager.predict(server_id, inputs, metadata)
                
                return {
                    "request_id": result.request_id,
                    "outputs": result.outputs,
                    "processing_time": result.processing_time,
                    "metadata": result.metadata,
                    "timestamp": result.timestamp.isoformat()
                }
                
            except Exception as e:
                logger.error(f"Prediction error: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/batch/predict")
        async def batch_predict(request: Request):
            try:
                data = await request.json()
                predictions = data.get("predictions", [])
                
                if not predictions:
                    raise HTTPException(status_code=400, detail="No predictions requested")
                
                results = []
                for pred_request in predictions:
                    server_id = pred_request.get("server_id")
                    inputs = pred_request.get("inputs")
                    metadata = pred_request.get("metadata", {})
                    
                    if not server_id or inputs is None:
                        results.append({"error": "Missing server_id or inputs"})
                        continue
                    
                    try:
                        result = await self.server_manager.predict(server_id, inputs, metadata)
                        results.append({
                            "server_id": server_id,
                            "request_id": result.request_id,
                            "outputs": result.outputs,
                            "processing_time": result.processing_time,
                            "success": True
                        })
                    except Exception as e:
                        results.append({
                            "server_id": server_id,
                            "error": str(e),
                            "success": False
                        })
                
                return {"results": results}
                
            except Exception as e:
                logger.error(f"Batch prediction error: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/servers/{server_id}/clear_cache")
        async def clear_cache(server_id: str):
            self.server_manager.clear_server_cache(server_id)
            return {"message": "Cache cleared", "server_id": server_id}
        
        @self.app.delete("/servers/{server_id}")
        async def unload_server(server_id: str):
            self.server_manager.unload_server(server_id)
            return {"message": "Server unloaded", "server_id": server_id}
        
        # Error handlers
        @self.app.exception_handler(HTTPException)
        async def http_exception_handler(request, exc):
            return JSONResponse(
                status_code=exc.status_code,
                content={"error": exc.detail}
            )
        
        @self.app.exception_handler(Exception)
        async def general_exception_handler(request, exc):
            logger.error(f"Unhandled exception: {exc}")
            return JSONResponse(
                status_code=500,
                content={"error": "Internal server error"}
            )
    
    def run(self, **uvicorn_kwargs):
        """Run the inference endpoint."""
        import uvicorn
        
        uvicorn.run(
            self.app,
            host=self.host,
            port=self.port,
            **uvicorn_kwargs
        )

class GRPCInferenceService:
    """gRPC service for model inference."""
    
    def __init__(self, server_manager: ModelServerManager):
        self.server_manager = server_manager
        
        # Note: gRPC implementation would go here
        # This is a placeholder for the gRPC service structure
    
    def serve(self, host: str = "[::]", port: int = 50051):
        """Start gRPC server."""
        # gRPC server implementation
        pass

# Example usage and deployment
def deploy_production_servers():
    """Deploy production model servers."""
    manager = ModelServerManager()
    
    # Deploy narrative transformer
    transformer_config = ModelConfig(
        model_name="narrative_transformer",
        model_version="1.0.0",
        model_path=Path("models/narrative_transformer_v1"),
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=32,
        max_sequence_length=512,
        half_precision=True
    )
    
    transformer_id = manager.register_server(transformer_config)
    
    # Deploy multimodal encoder
    multimodal_config = ModelConfig(
        model_name="multimodal_encoder",
        model_version="1.0.0",
        model_path=Path("models/multimodal_encoder_v1"),
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=16,
        half_precision=True
    )
    
    multimodal_id = manager.register_server(multimodal_config)
    
    # Start HTTP endpoint
    endpoint = InferenceEndpoint(manager, port=8080)
    
    # Start monitoring thread
    def monitor_servers():
        while True:
            stats = manager.get_all_stats()
            logger.info(f"Server stats: {stats}")
            time.sleep(60)  # Log every minute
    
    import threading
    monitor_thread = threading.Thread(target=monitor_servers, daemon=True)
    monitor_thread.start()
    
    return endpoint, manager

if __name__ == "__main__":
    # Deploy and run servers
    endpoint, manager = deploy_production_servers()
    
    # Run the HTTP endpoint
    endpoint.run(
        reload=False,
        log_level="info",
        workers=4  # Number of worker processes
    )