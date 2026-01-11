"""Hybrid retrieval system combining multiple retrieval strategies"""
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
import logging
from dataclasses import dataclass, field
from collections import defaultdict
import hashlib
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import torch

from config.paths import paths
from config.settings import config
from config.models import model_config, RetrievalStrategy
from src.core.embedding_manager import AdvancedEmbeddingManager

logger = logging.getLogger(__name__)

@dataclass
class RetrievedEvidence:
    """Evidence retrieved from narrative"""
    text: str
    chunk_id: str
    relevance_score: float
    retrieval_method: str
    position: Tuple[int, int]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "text": self.text,
            "chunk_id": self.chunk_id,
            "relevance_score": self.relevance_score,
            "retrieval_method": self.retrieval_method,
            "position": self.position,
            "metadata": self.metadata
        }

class HybridEvidenceRetriever:
    """Hybrid retriever combining dense, sparse, semantic, and temporal retrieval"""
    
    def __init__(self, config, embedding_manager: Optional[AdvancedEmbeddingManager] = None):
        self.config = config
        self.embedding_manager = embedding_manager or AdvancedEmbeddingManager(config, model_config)
        
        # Initialize retrieval components
        self._initialize_components()
        
        # Cache for expensive operations
        self.cache = {}
        
        # Statistics
        self.stats = {
            "dense_retrievals": 0,
            "sparse_retrievals": 0,
            "semantic_retrievals": 0,
            "temporal_retrievals": 0,
            "hybrid_retrievals": 0,
            "cache_hits": 0
        }
        
        logger.info("HybridEvidenceRetriever initialized")
    
    def _initialize_components(self):
        """Initialize retrieval components"""
        # Cross-encoder for reranking
        try:
            self.reranker = CrossEncoder(model_config.RERANKER_MODEL)
            logger.info(f"Loaded reranker model: {model_config.RERANKER_MODEL}")
        except Exception as e:
            logger.error(f"Failed to load reranker: {e}")
            self.reranker = None
        
        # BM25 for sparse retrieval
        self.bm25 = None
        self.tokenized_chunks = None
        
        # Temporal index
        self.temporal_index = defaultdict(list)
        
        # Graph-based retrieval (if needed)
        self.graph_retriever = None
        
        logger.info("Retrieval components initialized")
    
    def dense_retrieval(self,
                       query: str,
                       chunks: List[Dict[str, Any]],
                       embeddings: Optional[Dict[str, np.ndarray]] = None,
                       top_k: Optional[int] = None) -> List[RetrievedEvidence]:
        """
        Dense retrieval using embeddings
        
        Args:
            query: Query text
            chunks: List of text chunks
            embeddings: Precomputed embeddings
            top_k: Number of results to return
            
        Returns:
            List of retrieved evidence
        """
        if top_k is None:
            top_k = model_config.TOP_K_DENSE
        
        logger.debug(f"Dense retrieval for query: {query[:50]}...")
        
        # Check cache
        cache_key = f"dense_{hashlib.md5(query.encode()).hexdigest()}_{hashlib.md5(str(chunks).encode()).hexdigest()}"
        if cache_key in self.cache:
            self.stats["cache_hits"] += 1
            return self.cache[cache_key]
        
        # Get embeddings if not provided
        if embeddings is None:
            chunk_texts = [chunk.get('text', '') for chunk in chunks]
            embedding_results = self.embedding_manager.encode(chunk_texts)
            # Use first available embedding model
            model_name = list(embedding_results.keys())[0]
            chunk_embeddings = embedding_results[model_name].embeddings
        else:
            chunk_embeddings = embeddings
        
        # Encode query
        query_embedding_result = self.embedding_manager.encode([query])
        model_name = list(query_embedding_result.keys())[0]
        query_embedding = query_embedding_result[model_name].embeddings[0]
        
        # Calculate similarities
        similarities = self.embedding_manager.get_similarity(
            query_embedding.reshape(1, -1),
            chunk_embeddings,
            similarity_metric="cosine"
        )[0]
        
        # Get top_k chunks
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        evidence = []
        for idx in top_indices:
            chunk = chunks[idx]
            evidence.append(RetrievedEvidence(
                text=chunk.get('text', ''),
                chunk_id=chunk.get('chunk_id', f'chunk_{idx}'),
                relevance_score=float(similarities[idx]),
                retrieval_method="dense",
                position=(chunk.get('start_pos', 0), chunk.get('end_pos', 0)),
                metadata={
                    "chunk_index": idx,
                    "similarity": float(similarities[idx])
                }
            ))
        
        # Cache results
        self.cache[cache_key] = evidence
        self.stats["dense_retrievals"] += 1
        
        return evidence
    
    def sparse_retrieval(self,
                        query: str,
                        chunks: List[Dict[str, Any]],
                        top_k: Optional[int] = None) -> List[RetrievedEvidence]:
        """
        Sparse retrieval using BM25
        
        Args:
            query: Query text
            chunks: List of text chunks
            top_k: Number of results to return
            
        Returns:
            List of retrieved evidence
        """
        if top_k is None:
            top_k = model_config.TOP_K_SPARSE
        
        logger.debug(f"Sparse retrieval for query: {query[:50]}...")
        
        # Check cache
        cache_key = f"sparse_{hashlib.md5(query.encode()).hexdigest()}_{hashlib.md5(str(chunks).encode()).hexdigest()}"
        if cache_key in self.cache:
            self.stats["cache_hits"] += 1
            return self.cache[cache_key]
        
        # Tokenize chunks if not already done
        if self.tokenized_chunks is None or len(self.tokenized_chunks) != len(chunks):
            chunk_texts = [chunk.get('text', '') for chunk in chunks]
            self.tokenized_chunks = [self._tokenize(text) for text in chunk_texts]
            self.bm25 = BM25Okapi(self.tokenized_chunks)
        
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top_k chunks
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        evidence = []
        for idx in top_indices:
            chunk = chunks[idx]
            evidence.append(RetrievedEvidence(
                text=chunk.get('text', ''),
                chunk_id=chunk.get('chunk_id', f'chunk_{idx}'),
                relevance_score=float(scores[idx]),
                retrieval_method="sparse",
                position=(chunk.get('start_pos', 0), chunk.get('end_pos', 0)),
                metadata={
                    "chunk_index": idx,
                    "bm25_score": float(scores[idx])
                }
            ))
        
        # Cache results
        self.cache[cache_key] = evidence
        self.stats["sparse_retrievals"] += 1
        
        return evidence
    
    def semantic_retrieval(self,
                          query: str,
                          chunks: List[Dict[str, Any]],
                          character_analysis: Optional[Dict[str, Any]] = None,
                          top_k: Optional[int] = None) -> List[RetrievedEvidence]:
        """
        Semantic retrieval focusing on character and relationship information
        
        Args:
            query: Query text
            chunks: List of text chunks
            character_analysis: Character analysis results
            top_k: Number of results to return
            
        Returns:
            List of retrieved evidence
        """
        if top_k is None:
            top_k = model_config.TOP_K_DENSE
        
        logger.debug(f"Semantic retrieval for query: {query[:50]}...")
        
        # Extract character names from query
        character_names = self._extract_character_names(query)
        if character_analysis:
            character_names.update(self._extract_character_names_from_analysis(character_analysis))
        
        if not character_names:
            # Fallback to dense retrieval
            return self.dense_retrieval(query, chunks, top_k=top_k)
        
        # Score chunks based on character mentions
        chunk_scores = []
        for i, chunk in enumerate(chunks):
            chunk_text = chunk.get('text', '').lower()
            score = 0.0
            
            # Check for character mentions
            for name in character_names:
                if name.lower() in chunk_text:
                    # Increase score for character mentions
                    score += 0.5
                    
                    # Check for interactions
                    if self._contains_interaction(chunk_text, name):
                        score += 0.3
            
            # Check for relationship keywords
            relationship_keywords = ['with', 'and', 'together', 'against', 'between']
            if any(keyword in chunk_text for keyword in relationship_keywords):
                score += 0.2
            
            chunk_scores.append(score)
        
        # Get top_k chunks
        chunk_scores = np.array(chunk_scores)
        top_indices = np.argsort(chunk_scores)[-top_k:][::-1]
        
        evidence = []
        for idx in top_indices:
            if chunk_scores[idx] > 0:
                chunk = chunks[idx]
                evidence.append(RetrievedEvidence(
                    text=chunk.get('text', ''),
                    chunk_id=chunk.get('chunk_id', f'chunk_{idx}'),
                    relevance_score=float(chunk_scores[idx]),
                    retrieval_method="semantic",
                    position=(chunk.get('start_pos', 0), chunk.get('end_pos', 0)),
                    metadata={
                        "chunk_index": idx,
                        "character_mentions": character_names,
                        "semantic_score": float(chunk_scores[idx])
                    }
                ))
        
        self.stats["semantic_retrievals"] += 1
        return evidence
    
    def temporal_retrieval(self,
                          query: str,
                          chunks: List[Dict[str, Any]],
                          structure_analysis: Optional[Dict[str, Any]] = None,
                          top_k: Optional[int] = None) -> List[RetrievedEvidence]:
        """
        Temporal retrieval focusing on timeline and sequence information
        
        Args:
            query: Query text
            chunks: List of text chunks
            structure_analysis: Narrative structure analysis
            top_k: Number of results to return
            
        Returns:
            List of retrieved evidence
        """
        if top_k is None:
            top_k = 10
        
        logger.debug(f"Temporal retrieval for query: {query[:50]}...")
        
        # Extract temporal cues from query
        temporal_cues = self._extract_temporal_cues(query)
        
        # Build temporal index if not exists
        if not self.temporal_index:
            self._build_temporal_index(chunks, structure_analysis)
        
        # Score chunks based on temporal relevance
        chunk_scores = []
        for i, chunk in enumerate(chunks):
            chunk_text = chunk.get('text', '')
            score = 0.0
            
            # Check temporal markers in chunk
            chunk_temporal_cues = self._extract_temporal_cues(chunk_text)
            
            # Score based on temporal cue overlap
            overlap = len(temporal_cues.intersection(chunk_temporal_cues))
            score += overlap * 0.3
            
            # Score based on position in narrative
            if structure_analysis:
                chunk_pos = chunk.get('metadata', {}).get('chunk_index', i)
                total_chunks = len(chunks)
                
                # Prefer chunks near narrative middle for general queries
                if not temporal_cues:
                    distance_from_middle = abs(chunk_pos - total_chunks/2) / total_chunks
                    score += (1 - distance_from_middle) * 0.4
            
            # Check for timeline markers
            timeline_markers = ['after', 'before', 'then', 'next', 'later', 'earlier']
            for marker in timeline_markers:
                if marker in chunk_text.lower():
                    score += 0.1
            
            chunk_scores.append(score)
        
        # Get top_k chunks
        chunk_scores = np.array(chunk_scores)
        top_indices = np.argsort(chunk_scores)[-top_k:][::-1]
        
        evidence = []
        for idx in top_indices:
            if chunk_scores[idx] > 0:
                chunk = chunks[idx]
                evidence.append(RetrievedEvidence(
                    text=chunk.get('text', ''),
                    chunk_id=chunk.get('chunk_id', f'chunk_{idx}'),
                    relevance_score=float(chunk_scores[idx]),
                    retrieval_method="temporal",
                    position=(chunk.get('start_pos', 0), chunk.get('end_pos', 0)),
                    metadata={
                        "chunk_index": idx,
                        "temporal_cues": list(temporal_cues),
                        "temporal_score": float(chunk_scores[idx])
                    }
                ))
        
        self.stats["temporal_retrievals"] += 1
        return evidence
    
    def hybrid_retrieval(self,
                        query: str,
                        chunks: List[Dict[str, Any]],
                        embeddings: Optional[Dict[str, np.ndarray]] = None,
                        character_analysis: Optional[Dict[str, Any]] = None,
                        structure_analysis: Optional[Dict[str, Any]] = None,
                        strategy_weights: Optional[Dict[str, float]] = None) -> List[RetrievedEvidence]:
        """
        Hybrid retrieval combining multiple strategies
        
        Args:
            query: Query text
            chunks: List of text chunks
            embeddings: Precomputed embeddings
            character_analysis: Character analysis results
            structure_analysis: Narrative structure analysis
            strategy_weights: Weights for each retrieval strategy
            
        Returns:
            List of retrieved evidence
        """
        if strategy_weights is None:
            strategy_weights = {
                "dense": 0.4,
                "sparse": 0.3,
                "semantic": 0.2,
                "temporal": 0.1
            }
        
        logger.debug(f"Hybrid retrieval for query: {query[:50]}...")
        
        # Check cache
        cache_key = f"hybrid_{hashlib.md5(query.encode()).hexdigest()}_{hashlib.md5(str(strategy_weights).encode()).hexdigest()}"
        if cache_key in self.cache:
            self.stats["cache_hits"] += 1
            return self.cache[cache_key]
        
        # Execute all retrieval strategies
        all_evidence = []
        
        # Dense retrieval
        dense_evidence = self.dense_retrieval(query, chunks, embeddings)
        all_evidence.extend([(e, "dense") for e in dense_evidence])
        
        # Sparse retrieval
        sparse_evidence = self.sparse_retrieval(query, chunks)
        all_evidence.extend([(e, "sparse") for e in sparse_evidence])
        
        # Semantic retrieval
        semantic_evidence = self.semantic_retrieval(query, chunks, character_analysis)
        all_evidence.extend([(e, "semantic") for e in semantic_evidence])
        
        # Temporal retrieval
        temporal_evidence = self.temporal_retrieval(query, chunks, structure_analysis)
        all_evidence.extend([(e, "temporal") for e in temporal_evidence])
        
        # Combine scores using weights
        combined_scores = defaultdict(float)
        combined_evidence = {}
        
        for evidence, strategy in all_evidence:
            chunk_key = evidence.chunk_id
            
            if chunk_key not in combined_evidence:
                combined_evidence[chunk_key] = evidence
                combined_scores[chunk_key] = 0.0
            
            # Weight the score by strategy
            weight = strategy_weights.get(strategy, 0.25)
            combined_scores[chunk_key] += evidence.relevance_score * weight
        
        # Sort by combined score
        sorted_chunks = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Create final evidence list
        final_evidence = []
        for chunk_key, score in sorted_chunks:
            evidence = combined_evidence[chunk_key]
            # Update score with combined value
            evidence.relevance_score = score
            evidence.retrieval_method = "hybrid"
            final_evidence.append(evidence)
        
        # Rerank if cross-encoder is available
        if self.reranker and len(final_evidence) > 1:
            final_evidence = self._rerank_with_cross_encoder(query, final_evidence)
        
        # Cache results
        self.cache[cache_key] = final_evidence
        self.stats["hybrid_retrievals"] += 1
        
        return final_evidence
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization for BM25"""
        # Basic tokenization - can be improved
        return text.lower().split()
    
    def _extract_character_names(self, text: str) -> set:
        """Extract character names from text"""
        # Simple extraction - can be improved with NER
        names = set()
        
        # Common patterns for names
        patterns = [
            r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',  # First Last
            r'\b(?:Mr|Mrs|Ms|Dr)\. [A-Z][a-z]+\b',  # Title Name
            r'\b[A-Z][a-z]+\'s\b',  # Name's (possessive)
        ]
        
        import re
        for pattern in patterns:
            matches = re.findall(pattern, text)
            names.update(matches)
        
        return names
    
    def _extract_character_names_from_analysis(self, character_analysis: Dict[str, Any]) -> set:
        """Extract character names from analysis"""
        names = set()
        
        if 'characters' in character_analysis:
            for character in character_analysis['characters']:
                if hasattr(character, 'canonical_name'):
                    names.add(character.canonical_name)
                elif isinstance(character, dict) and 'canonical_name' in character:
                    names.add(character['canonical_name'])
        
        return names
    
    def _contains_interaction(self, text: str, character_name: str) -> bool:
        """Check if text contains character interaction"""
        interaction_verbs = ['said', 'asked', 'replied', 'told', 'spoke', 'whispered', 'shouted']
        
        # Check for interaction patterns
        patterns = [
            f"{character_name} (?:{'|'.join(interaction_verbs)})",
            f"(?:{'|'.join(interaction_verbs)}) to {character_name}",
            f"{character_name} and \w+",
            f"\w+ and {character_name}"
        ]
        
        import re
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        
        return False
    
    def _extract_temporal_cues(self, text: str) -> set:
        """Extract temporal cues from text"""
        cues = set()
        
        temporal_words = [
            'after', 'before', 'then', 'next', 'later', 'earlier',
            'yesterday', 'today', 'tomorrow', 'now', 'soon',
            'first', 'second', 'third', 'finally', 'last',
            'morning', 'afternoon', 'evening', 'night',
            'spring', 'summer', 'autumn', 'winter',
            'year', 'month', 'week', 'day', 'hour', 'minute'
        ]
        
        for word in temporal_words:
            if word in text.lower():
                cues.add(word)
        
        # Extract time expressions with regex
        import re
        time_patterns = [
            r'\b\d{1,2}:\d{2}\b',  # 12:30
            r'\b\d{1,2} (?:am|pm)\b',  # 12 pm
            r'\bin \d+ (?:days|weeks|months|years)\b',
            r'\b\d+ (?:days|weeks|months|years) (?:ago|later)\b'
        ]
        
        for pattern in time_patterns:
            matches = re.findall(pattern, text.lower())
            cues.update(matches)
        
        return cues
    
    def _build_temporal_index(self, chunks: List[Dict[str, Any]], structure_analysis: Optional[Dict[str, Any]]):
        """Build temporal index from chunks"""
        for i, chunk in enumerate(chunks):
            chunk_text = chunk.get('text', '')
            temporal_cues = self._extract_temporal_cues(chunk_text)
            
            for cue in temporal_cues:
                self.temporal_index[cue].append(i)
    
    def _rerank_with_cross_encoder(self, query: str, evidence: List[RetrievedEvidence]) -> List[RetrievedEvidence]:
        """Rerank evidence using cross-encoder"""
        if not self.reranker or len(evidence) < 2:
            return evidence
        
        # Prepare pairs for cross-encoder
        pairs = [(query, e.text) for e in evidence]
        
        # Get scores from cross-encoder
        scores = self.reranker.predict(pairs)
        
        # Update evidence scores
        for i, e in enumerate(evidence):
            e.relevance_score = float(scores[i])
            e.metadata['cross_encoder_score'] = float(scores[i])
        
        # Sort by new scores
        evidence.sort(key=lambda x: x.relevance_score, reverse=True)
        
        return evidence
    
    def combine_and_rerank(self,
                          evidence_sets: List[Tuple[str, List[RetrievedEvidence]]],
                          query: str,
                          top_k: Optional[int] = None) -> List[RetrievedEvidence]:
        """
        Combine and rerank multiple evidence sets
        
        Args:
            evidence_sets: List of (strategy_name, evidence_list) tuples
            query: Original query
            top_k: Number of final results
            
        Returns:
            Combined and reranked evidence
        """
        if top_k is None:
            top_k = model_config.RETRIEVAL_TOP_K
        
        logger.debug(f"Combining {len(evidence_sets)} evidence sets")
        
        # Combine all evidence
        all_evidence = {}
        strategy_counts = defaultdict(int)
        
        for strategy_name, evidence_list in evidence_sets:
            for evidence in evidence_list:
                chunk_key = evidence.chunk_id
                
                if chunk_key not in all_evidence:
                    all_evidence[chunk_key] = {
                        'evidence': evidence,
                        'scores': defaultdict(float),
                        'strategies': []
                    }
                
                all_evidence[chunk_key]['scores'][strategy_name] = evidence.relevance_score
                all_evidence[chunk_key]['strategies'].append(strategy_name)
                strategy_counts[strategy_name] += 1
        
        # Calculate combined scores (weighted by strategy importance)
        combined_scores = {}
        total_strategies = sum(strategy_counts.values())
        
        for chunk_key, data in all_evidence.items():
            combined_score = 0.0
            
            for strategy_name, score in data['scores'].items():
                # Weight by strategy frequency (more strategies mentioning a chunk = more important)
                strategy_weight = strategy_counts[strategy_name] / total_strategies
                combined_score += score * strategy_weight
            
            # Boost chunks found by multiple strategies
            strategy_count = len(data['strategies'])
            if strategy_count > 1:
                combined_score *= (1 + 0.1 * (strategy_count - 1))
            
            combined_scores[chunk_key] = combined_score
        
        # Sort by combined score
        sorted_chunks = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        # Create final evidence list
        final_evidence = []
        for chunk_key, score in sorted_chunks:
            evidence = all_evidence[chunk_key]['evidence']
            evidence.relevance_score = score
            evidence.retrieval_method = "combined"
            evidence.metadata['combined_strategies'] = all_evidence[chunk_key]['strategies']
            evidence.metadata['combined_score'] = score
            final_evidence.append(evidence)
        
        # Final reranking with cross-encoder
        if self.reranker and len(final_evidence) > 1:
            final_evidence = self._rerank_with_cross_encoder(query, final_evidence)
        
        return final_evidence
    
    def get_stats(self) -> Dict[str, Any]:
        """Get retrieval statistics"""
        stats = self.stats.copy()
        stats["cache_size"] = len(self.cache)
        return stats
    
    def clear_cache(self):
        """Clear retrieval cache"""
        self.cache.clear()
        logger.info("Retrieval cache cleared")