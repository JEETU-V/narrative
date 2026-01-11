"""Advanced embedding manager with multiple models and caching"""
import numpy as np
from typing import Dict, List, Optional, Union, Any, Tuple
import logging
from dataclasses import dataclass, field
import hashlib
import pickle
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import openai
import cohere

from config.paths import paths
from config.settings import config
from config.models import model_config, EmbeddingModelType

logger = logging.getLogger(__name__)

@dataclass
class EmbeddingResult:
    """Result container for embeddings"""
    embeddings: np.ndarray
    model_name: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def save(self, file_path: Path):
        """Save embeddings to file"""
        with open(file_path, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, file_path: Path) -> 'EmbeddingResult':
        """Load embeddings from file"""
        with open(file_path, 'rb') as f:
            return pickle.load(f)

class AdvancedEmbeddingManager:
    """Manages multiple embedding models with intelligent selection and caching"""
    
    def __init__(self, config, model_config):
        self.config = config
        self.model_config = model_config
        self.models: Dict[str, Any] = {}
        self.tokenizers: Dict[str, Any] = {}
        self.cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        
        # Initialize models
        self._initialize_models()
        logger.info(f"EmbeddingManager initialized with {len(self.models)} models")
    
    def _initialize_models(self):
        """Initialize all embedding models"""
        for model_info in self.model_config.EMBEDDING_MODELS:
            try:
                model_name = model_info["name"]
                model_type = model_info["type"]
                
                logger.info(f"Loading embedding model: {model_name} ({model_type})")
                
                if model_type == EmbeddingModelType.SENTENCE_TRANSFORMERS:
                    model = SentenceTransformer(model_name)
                    if self.config.USE_GPU and torch.cuda.is_available():
                        model = model.to(self.config.GPU_DEVICE)
                    self.models[model_name] = model
                
                elif model_type == EmbeddingModelType.HUGGINGFACE:
                    tokenizer = AutoTokenizer.from_pretrained(model_name)
                    model = AutoModel.from_pretrained(model_name)
                    if self.config.USE_GPU and torch.cuda.is_available():
                        model = model.to(self.config.GPU_DEVICE)
                    self.models[model_name] = model
                    self.tokenizers[model_name] = tokenizer
                
                elif model_type == EmbeddingModelType.OPENAI:
                    if not self.config.OPENAI_API_KEY:
                        logger.warning(f"OpenAI API key not set, skipping {model_name}")
                        continue
                    # OpenAI models are handled via API calls
                    self.models[model_name] = {"type": "openai"}
                
                elif model_type == EmbeddingModelType.COHERE:
                    if not self.config.COHERE_API_KEY:
                        logger.warning(f"Cohere API key not set, skipping {model_name}")
                        continue
                    # Cohere models are handled via API calls
                    self.models[model_name] = {"type": "cohere"}
                
                logger.info(f"Successfully loaded model: {model_name}")
                
            except Exception as e:
                logger.error(f"Failed to load model {model_name}: {e}")
                continue
    
    def _get_cache_key(self, texts: List[str], model_name: str) -> str:
        """Generate cache key for embeddings"""
        text_hash = hashlib.md5(''.join(texts).encode()).hexdigest()
        return f"{model_name}_{text_hash}"
    
    def encode(self, 
              texts: Union[str, List[str]], 
              model_name: Optional[str] = None,
              batch_size: int = 32,
              normalize: bool = True,
              show_progress: bool = False) -> Dict[str, EmbeddingResult]:
        """
        Encode texts with multiple models
        
        Args:
            texts: Text or list of texts to encode
            model_name: Specific model to use, or None for all models
            batch_size: Batch size for encoding
            normalize: Whether to normalize embeddings
            show_progress: Whether to show progress bar
            
        Returns:
            Dictionary mapping model names to EmbeddingResult objects
        """
        if isinstance(texts, str):
            texts = [texts]
        
        results = {}
        
        # Determine which models to use
        if model_name:
            model_names = [model_name] if model_name in self.models else []
        else:
            model_names = list(self.models.keys())
        
        for model_name in model_names:
            try:
                # Check cache first
                cache_key = self._get_cache_key(texts, model_name)
                if self.config.ENABLE_CACHING and cache_key in self.cache:
                    self.cache_hits += 1
                    results[model_name] = self.cache[cache_key]
                    continue
                
                self.cache_misses += 1
                
                # Encode with appropriate model
                model_info = self.models[model_name]
                
                if isinstance(model_info, dict) and model_info.get("type") == "openai":
                    embeddings = self._encode_openai(texts, model_name)
                elif isinstance(model_info, dict) and model_info.get("type") == "cohere":
                    embeddings = self._encode_cohere(texts, model_name)
                elif isinstance(model_info, SentenceTransformer):
                    embeddings = self._encode_sentence_transformer(
                        texts, model_info, batch_size, show_progress, normalize
                    )
                else:  # HuggingFace model
                    embeddings = self._encode_huggingface(
                        texts, model_info, model_name, batch_size, normalize
                    )
                
                # Create result
                result = EmbeddingResult(
                    embeddings=embeddings,
                    model_name=model_name,
                    metadata={
                        "text_count": len(texts),
                        "embedding_dim": embeddings.shape[1] if len(embeddings.shape) > 1 else embeddings.shape[0],
                        "normalized": normalize
                    }
                )
                
                # Cache result
                if self.config.ENABLE_CACHING:
                    self.cache[cache_key] = result
                
                results[model_name] = result
                
            except Exception as e:
                logger.error(f"Failed to encode with model {model_name}: {e}")
                continue
        
        return results
    
    def _encode_sentence_transformer(self, 
                                   texts: List[str], 
                                   model: SentenceTransformer,
                                   batch_size: int,
                                   show_progress: bool,
                                   normalize: bool) -> np.ndarray:
        """Encode using SentenceTransformer"""
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True
        )
        return embeddings
    
    def _encode_huggingface(self, 
                          texts: List[str], 
                          model: Any,
                          model_name: str,
                          batch_size: int,
                          normalize: bool) -> np.ndarray:
        """Encode using HuggingFace model"""
        tokenizer = self.tokenizers[model_name]
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize
            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )
            
            if self.config.USE_GPU and torch.cuda.is_available():
                inputs = {k: v.to(self.config.GPU_DEVICE) for k, v in inputs.items()}
            
            # Get embeddings
            with torch.no_grad():
                outputs = model(**inputs)
                # Use mean pooling
                attention_mask = inputs['attention_mask']
                token_embeddings = outputs.last_hidden_state
                
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                batch_embeddings = sum_embeddings / sum_mask
            
            if normalize:
                batch_embeddings = torch.nn.functional.normalize(batch_embeddings, p=2, dim=1)
            
            all_embeddings.append(batch_embeddings.cpu().numpy())
        
        embeddings = np.vstack(all_embeddings)
        return embeddings
    
    def _encode_openai(self, texts: List[str], model_name: str) -> np.ndarray:
        """Encode using OpenAI API"""
        if not self.config.OPENAI_API_KEY:
            raise ValueError("OpenAI API key not configured")
        
        openai.api_key = self.config.OPENAI_API_KEY
        
        embeddings = []
        for text in texts:
            response = openai.Embedding.create(
                model=model_name,
                input=text
            )
            embedding = np.array(response['data'][0]['embedding'])
            embeddings.append(embedding)
        
        embeddings = np.array(embeddings)
        return embeddings
    
    def _encode_cohere(self, texts: List[str], model_name: str) -> np.ndarray:
        """Encode using Cohere API"""
        if not self.config.COHERE_API_KEY:
            raise ValueError("Cohere API key not configured")
        
        co = cohere.Client(self.config.COHERE_API_KEY)
        
        embeddings = []
        for i in range(0, len(texts), 96):  # Cohere batch limit
            batch_texts = texts[i:i + 96]
            response = co.embed(
                texts=batch_texts,
                model=model_name
            )
            embeddings.extend(response.embeddings)
        
        embeddings = np.array(embeddings)
        return embeddings
    
    def get_similarity(self, 
                      embeddings1: np.ndarray, 
                      embeddings2: np.ndarray,
                      similarity_metric: str = "cosine") -> np.ndarray:
        """
        Calculate similarity between embeddings
        
        Args:
            embeddings1: First set of embeddings
            embeddings2: Second set of embeddings
            similarity_metric: "cosine", "dot", or "euclidean"
            
        Returns:
            Similarity matrix or array
        """
        if similarity_metric == "cosine":
            # Cosine similarity
            norm1 = np.linalg.norm(embeddings1, axis=1, keepdims=True)
            norm2 = np.linalg.norm(embeddings2, axis=1, keepdims=True)
            normalized1 = embeddings1 / np.clip(norm1, 1e-8, None)
            normalized2 = embeddings2 / np.clip(norm2, 1e-8, None)
            similarity = np.dot(normalized1, normalized2.T)
        
        elif similarity_metric == "dot":
            # Dot product similarity
            similarity = np.dot(embeddings1, embeddings2.T)
        
        elif similarity_metric == "euclidean":
            # Euclidean distance (converted to similarity)
            distances = np.linalg.norm(embeddings1[:, np.newaxis] - embeddings2, axis=2)
            similarity = 1 / (1 + distances)
        
        else:
            raise ValueError(f"Unknown similarity metric: {similarity_metric}")
        
        return similarity
    
    def find_similar(self, 
                    query_embedding: np.ndarray, 
                    corpus_embeddings: np.ndarray,
                    top_k: int = 10,
                    threshold: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find most similar embeddings in corpus
        
        Args:
            query_embedding: Query embedding(s)
            corpus_embeddings: Corpus embeddings
            top_k: Number of results to return
            threshold: Minimum similarity threshold
            
        Returns:
            Tuple of (indices, scores)
        """
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Calculate similarities
        similarities = self.get_similarity(query_embedding, corpus_embeddings)
        
        # Get top_k results for each query
        results = []
        scores = []
        
        for i in range(len(query_embedding)):
            query_similarities = similarities[i]
            
            # Apply threshold
            mask = query_similarities >= threshold
            thresholded_indices = np.where(mask)[0]
            thresholded_scores = query_similarities[mask]
            
            # Get top_k
            if len(thresholded_indices) > top_k:
                top_indices = np.argsort(thresholded_scores)[-top_k:][::-1]
                top_scores = thresholded_scores[top_indices]
                top_indices = thresholded_indices[top_indices]
            else:
                top_indices = thresholded_indices[np.argsort(thresholded_scores)[::-1]]
                top_scores = thresholded_scores[np.argsort(thresholded_scores)[::-1]]
            
            results.append(top_indices)
            scores.append(top_scores)
        
        if len(query_embedding) == 1:
            return results[0], scores[0]
        else:
            return np.array(results), np.array(scores)
    
    def ensemble_similarity(self, 
                          query_embeddings: Dict[str, np.ndarray],
                          corpus_embeddings: Dict[str, np.ndarray],
                          weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """
        Calculate ensemble similarity using multiple embedding models
        
        Args:
            query_embeddings: Dict of query embeddings from different models
            corpus_embeddings: Dict of corpus embeddings from different models
            weights: Weights for each model (default: equal weights)
            
        Returns:
            Ensemble similarity matrix
        """
        if weights is None:
            weights = {model: 1.0 / len(query_embeddings) 
                      for model in query_embeddings.keys()}
        
        ensemble_similarity = None
        
        for model_name in query_embeddings.keys():
            if model_name not in corpus_embeddings:
                logger.warning(f"Model {model_name} not in corpus embeddings")
                continue
            
            # Calculate similarity for this model
            similarity = self.get_similarity(
                query_embeddings[model_name],
                corpus_embeddings[model_name]
            )
            
            # Weight the similarity
            weighted_similarity = similarity * weights[model_name]
            
            # Accumulate
            if ensemble_similarity is None:
                ensemble_similarity = weighted_similarity
            else:
                ensemble_similarity += weighted_similarity
        
        return ensemble_similarity
    
    def save_embeddings(self, 
                       embeddings: Dict[str, EmbeddingResult],
                       file_path: Path):
        """Save embeddings to disk"""
        with open(file_path, 'wb') as f:
            pickle.dump(embeddings, f)
        logger.info(f"Saved embeddings to {file_path}")
    
    def load_embeddings(self, file_path: Path) -> Dict[str, EmbeddingResult]:
        """Load embeddings from disk"""
        with open(file_path, 'rb') as f:
            embeddings = pickle.load(f)
        logger.info(f"Loaded embeddings from {file_path}")
        return embeddings
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            "cache_size": len(self.cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": self.cache_hits / max(1, self.cache_hits + self.cache_misses)
        }
    
    def clear_cache(self):
        """Clear embedding cache"""
        self.cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        logger.info("Embedding cache cleared")
    
    async def encode_async(self, 
                         texts: List[str], 
                         model_name: Optional[str] = None,
                         **kwargs) -> Dict[str, EmbeddingResult]:
        """Asynchronously encode texts"""
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        
        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor(max_workers=self.config.MAX_WORKERS) as executor:
            result = await loop.run_in_executor(
                executor, self.encode, texts, model_name, **kwargs
            )
        
        return result