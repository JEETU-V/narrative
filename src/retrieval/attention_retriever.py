"""Attention-based retriever using hierarchical attention mechanisms"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any, Optional, Tuple
import logging
from dataclasses import dataclass
import math

from config.paths import paths
from config.settings import config
from config.models import model_config
from src.models.attention_network import HierarchicalAttention

logger = logging.getLogger(__name__)

@dataclass
class AttentionRetrievalResult:
    """Result from attention-based retrieval"""
    text: str
    chunk_id: str
    relevance_score: float
    attention_weights: Dict[str, np.ndarray]
    position: Tuple[int, int]
    metadata: Dict[str, Any]

class AttentionRetriever:
    """Retriever using attention mechanisms for relevance scoring"""
    
    def __init__(self, config, attention_network: Optional[HierarchicalAttention] = None):
        self.config = config
        self.attention_network = attention_network or self._create_attention_network()
        
        # Initialize embedding projection if needed
        self.embedding_projection = nn.Linear(
            model_config.EMBEDDING_DIM,
            model_config.HIDDEN_SIZE
        ) if model_config.EMBEDDING_DIM != model_config.HIDDEN_SIZE else None
        
        # Move to GPU if available
        if config.USE_GPU and torch.cuda.is_available():
            self.attention_network = self.attention_network.cuda()
            if self.embedding_projection:
                self.embedding_projection = self.embedding_projection.cuda()
        
        self.attention_network.eval()
        logger.info("AttentionRetriever initialized")
    
    def _create_attention_network(self) -> HierarchicalAttention:
        """Create hierarchical attention network"""
        from src.models.attention_network import HierarchicalAttention
        
        class Config:
            hidden_size = model_config.HIDDEN_SIZE
            attention_heads = model_config.ATTENTION_HEADS
            dropout = model_config.ATTENTION_DROPOUT
        
        return HierarchicalAttention(Config())
    
    def retrieve_with_attention(self,
                               query: str,
                               query_embedding: np.ndarray,
                               chunks: List[Dict[str, Any]],
                               chunk_embeddings: np.ndarray,
                               top_k: int = 10) -> List[AttentionRetrievalResult]:
        """
        Retrieve using attention mechanism
        
        Args:
            query: Query text
            query_embedding: Query embedding vector
            chunks: List of text chunks
            chunk_embeddings: Chunk embeddings
            top_k: Number of results to return
            
        Returns:
            List of retrieval results with attention weights
        """
        logger.debug(f"Attention retrieval for query: {query[:50]}...")
        
        if len(chunks) == 0:
            return []
        
        # Prepare inputs for attention network
        inputs = self._prepare_attention_inputs(
            query_embedding, 
            chunk_embeddings, 
            chunks
        )
        
        # Apply attention
        with torch.no_grad():
            if self.config.USE_GPU and torch.cuda.is_available():
                inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v 
                         for k, v in inputs.items()}
            
            attention_output, attention_weights = self.attention_network(**inputs)
            
            # Calculate relevance scores
            relevance_scores = self._calculate_relevance_scores(
                attention_output, 
                attention_weights
            )
        
        # Convert to numpy and CPU
        relevance_scores = relevance_scores.cpu().numpy()
        
        # Get top_k chunks
        top_indices = np.argsort(relevance_scores)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            chunk = chunks[idx]
            
            # Extract attention weights for this chunk
            chunk_attention_weights = {}
            for level, weights in attention_weights.items():
                if isinstance(weights, torch.Tensor):
                    if len(weights.shape) >= 3:
                        # Get weights for this chunk
                        chunk_weights = weights[0, :, idx].cpu().numpy()
                        chunk_attention_weights[level] = chunk_weights
                    else:
                        chunk_attention_weights[level] = weights.cpu().numpy()
                else:
                    chunk_attention_weights[level] = weights
            
            results.append(AttentionRetrievalResult(
                text=chunk.get('text', ''),
                chunk_id=chunk.get('chunk_id', f'chunk_{idx}'),
                relevance_score=float(relevance_scores[idx]),
                attention_weights=chunk_attention_weights,
                position=(chunk.get('start_pos', 0), chunk.get('end_pos', 0)),
                metadata={
                    "chunk_index": idx,
                    "attention_score": float(relevance_scores[idx])
                }
            ))
        
        return results
    
    def _prepare_attention_inputs(self,
                                 query_embedding: np.ndarray,
                                 chunk_embeddings: np.ndarray,
                                 chunks: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Prepare inputs for attention network"""
        
        # Convert to tensors
        query_tensor = torch.FloatTensor(query_embedding).unsqueeze(0)  # [1, embedding_dim]
        chunk_tensors = torch.FloatTensor(chunk_embeddings)  # [n_chunks, embedding_dim]
        
        # Project embeddings if dimensions don't match
        if self.embedding_projection:
            query_tensor = self.embedding_projection(query_tensor)
            chunk_tensors = self.embedding_projection(chunk_tensors)
        
        # Create hierarchical inputs (simplified)
        # In a real implementation, you'd create word, sentence, and chunk level embeddings
        word_embeddings = chunk_tensors.unsqueeze(1)  # [n_chunks, 1, hidden_size]
        sentence_embeddings = chunk_tensors.unsqueeze(1)  # Same for simplicity
        chunk_embeddings_tensor = chunk_tensors.unsqueeze(1)
        
        # Backstory embedding (query)
        backstory_embedding = query_tensor.unsqueeze(1)  # [1, 1, hidden_size]
        
        # Create mask (all ones for now)
        batch_size = 1
        seq_len = len(chunks)
        mask = torch.ones(batch_size, seq_len)
        
        inputs = {
            'word_embeddings': word_embeddings.unsqueeze(0),  # Add batch dimension
            'sentence_embeddings': sentence_embeddings.unsqueeze(0),
            'chunk_embeddings': chunk_embeddings_tensor.unsqueeze(0),
            'backstory_embeddings': backstory_embedding,
            'mask': mask
        }
        
        return inputs
    
    def _calculate_relevance_scores(self,
                                  attention_output: torch.Tensor,
                                  attention_weights: Dict[str, Any]) -> torch.Tensor:
        """Calculate relevance scores from attention output"""
        
        # Method 1: Use final output embeddings
        # output shape: [batch_size, seq_len, hidden_size]
        output_embeddings = attention_output.squeeze(0)  # [seq_len, hidden_size]
        
        # Use query representation (first position) to calculate relevance
        query_representation = output_embeddings[0:1]  # [1, hidden_size]
        chunk_representations = output_embeddings[1:] if output_embeddings.shape[0] > 1 else output_embeddings
        
        # Calculate cosine similarity
        query_norm = F.normalize(query_representation, p=2, dim=1)
        chunk_norms = F.normalize(chunk_representations, p=2, dim=1)
        similarities = torch.matmul(query_norm, chunk_norms.T).squeeze(0)
        
        # Method 2: Use attention weights
        if 'cross' in attention_weights:
            cross_attention = attention_weights['cross']
            if isinstance(cross_attention, torch.Tensor) and len(cross_attention.shape) >= 2:
                # cross_attention shape: [batch_size, num_heads, query_len, key_len]
                # Take mean across heads and query positions
                if len(cross_attention.shape) == 4:
                    cross_scores = cross_attention.mean(dim=[1, 2])  # [batch_size, key_len]
                    cross_scores = cross_scores.squeeze(0)  # [key_len]
                    
                    # Combine with similarity scores
                    combined_scores = 0.7 * similarities + 0.3 * cross_scores
                    return combined_scores
        
        return similarities
    
    def visualize_attention(self,
                          result: AttentionRetrievalResult,
                          output_path: Optional[Path] = None):
        """Visualize attention weights for a retrieval result"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        attention_weights = result.attention_weights
        
        for idx, (level, weights) in enumerate(list(attention_weights.items())[:4]):
            ax = axes[idx]
            
            if isinstance(weights, np.ndarray):
                if weights.ndim == 1:
                    # 1D weights (e.g., gate weights)
                    ax.bar(range(len(weights)), weights)
                    ax.set_xticks(range(len(weights)))
                    ax.set_xticklabels([f'Dim{i}' for i in range(len(weights))])
                elif weights.ndim == 2:
                    # 2D attention matrix
                    im = ax.imshow(weights, cmap='viridis', aspect='auto')
                    plt.colorbar(im, ax=ax)
                else:
                    # Higher dimensional - take mean
                    mean_weights = weights.mean(axis=tuple(range(weights.ndim - 1)))
                    ax.bar(range(len(mean_weights)), mean_weights)
            
            ax.set_title(f'{level.capitalize()} Attention')
            ax.set_xlabel('Position/Dimension')
            ax.set_ylabel('Attention Weight')
        
        plt.suptitle(f'Attention Visualization for Chunk: {result.chunk_id}')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved attention visualization to {output_path}")
        else:
            plt.show()
    
    def analyze_attention_patterns(self,
                                 results: List[AttentionRetrievalResult]) -> Dict[str, Any]:
        """Analyze patterns in attention weights across results"""
        
        if not results:
            return {}
        
        # Collect all attention weights
        all_weights = defaultdict(list)
        
        for result in results:
            for level, weights in result.attention_weights.items():
                if isinstance(weights, np.ndarray):
                    all_weights[level].append(weights)
        
        # Analyze patterns
        patterns = {}
        
        for level, weight_list in all_weights.items():
            if not weight_list:
                continue
            
            # Convert to numpy array
            weight_array = np.array(weight_list)
            
            # Calculate statistics
            patterns[level] = {
                'mean': float(weight_array.mean()),
                'std': float(weight_array.std()),
                'max': float(weight_array.max()),
                'min': float(weight_array.min()),
                'shape': weight_array.shape,
                'entropy': self._calculate_entropy(weight_array)
            }
            
            # Analyze distribution
            if weight_array.ndim >= 2:
                # Calculate attention focus (how concentrated attention is)
                flat_weights = weight_array.flatten()
                sorted_weights = np.sort(flat_weights)[::-1]
                cumulative = np.cumsum(sorted_weights)
                
                # Find how many dimensions contain 80% of attention mass
                total_mass = cumulative[-1]
                if total_mass > 0:
                    idx_80 = np.where(cumulative >= 0.8 * total_mass)[0]
                    if len(idx_80) > 0:
                        focus_ratio = idx_80[0] / len(sorted_weights)
                        patterns[level]['focus_ratio'] = float(focus_ratio)
        
        return patterns
    
    def _calculate_entropy(self, weights: np.ndarray) -> float:
        """Calculate entropy of attention distribution"""
        if weights.size == 0:
            return 0.0
        
        # Flatten and normalize
        flat_weights = weights.flatten()
        flat_weights = np.abs(flat_weights)
        
        if flat_weights.sum() == 0:
            return 0.0
        
        # Normalize to probability distribution
        probs = flat_weights / flat_weights.sum()
        
        # Calculate entropy
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        
        # Normalize by maximum entropy
        max_entropy = np.log(len(probs))
        if max_entropy > 0:
            entropy /= max_entropy
        
        return float(entropy)