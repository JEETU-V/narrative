"""Advanced evidence ranking and re-ranking system"""
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
from dataclasses import dataclass
from collections import defaultdict
import heapq

from config.paths import paths
from config.settings import config
from config.models import model_config

logger = logging.getLogger(__name__)

@dataclass
class RankedEvidence:
    """Ranked evidence with multiple scores"""
    evidence: Any  # Could be RetrievedEvidence, SemanticEvidence, etc.
    final_score: float
    component_scores: Dict[str, float]
    ranking_method: str
    metadata: Dict[str, Any]

class EvidenceRanker:
    """Advanced evidence ranking system with multiple ranking strategies"""
    
    def __init__(self, config):
        self.config = config
        
        # Ranking strategies and their weights
        self.strategies = {
            'relevance': 0.3,
            'novelty': 0.2,
            'diversity': 0.15,
            'coherence': 0.15,
            'confidence': 0.1,
            'position': 0.05,
            'length': 0.05
        }
        
        # Cache for ranking computations
        self.cache = {}
        
        logger.info("EvidenceRanker initialized")
    
    def rank_evidence(self,
                     evidence_list: List[Any],
                     query: Optional[str] = None,
                     context: Optional[Dict[str, Any]] = None,
                     top_k: Optional[int] = None,
                     strategy_weights: Optional[Dict[str, float]] = None) -> List[RankedEvidence]:
        """
        Rank evidence using multiple strategies
        
        Args:
            evidence_list: List of evidence objects
            query: Original query (optional)
            context: Additional context (optional)
            top_k: Number of results to return
            strategy_weights: Custom weights for ranking strategies
            
        Returns:
            List of ranked evidence
        """
        if not evidence_list:
            return []
        
        if top_k is None:
            top_k = len(evidence_list)
        
        logger.debug(f"Ranking {len(evidence_list)} pieces of evidence")
        
        # Use custom weights or defaults
        weights = strategy_weights or self.strategies
        
        # Calculate scores for each strategy
        all_scores = defaultdict(list)
        
        for strategy, weight in weights.items():
            if weight > 0:
                scores = self._apply_ranking_strategy(
                    evidence_list, strategy, query, context
                )
                all_scores[strategy] = scores
        
        # Combine scores
        ranked_evidence = []
        for i, evidence in enumerate(evidence_list):
            component_scores = {}
            final_score = 0.0
            
            for strategy, scores in all_scores.items():
                if i < len(scores):
                    strategy_score = scores[i]
                    component_scores[strategy] = strategy_score
                    final_score += strategy_score * weights[strategy]
            
            ranked_evidence.append(RankedEvidence(
                evidence=evidence,
                final_score=final_score,
                component_scores=component_scores,
                ranking_method="weighted_combination",
                metadata={
                    "evidence_index": i,
                    "evidence_type": type(evidence).__name__
                }
            ))
        
        # Sort by final score
        ranked_evidence.sort(key=lambda x: x.final_score, reverse=True)
        
        # Apply diversity re-ranking
        if 'diversity' in weights and weights['diversity'] > 0:
            ranked_evidence = self._rerank_for_diversity(
                ranked_evidence, query, context
            )
        
        return ranked_evidence[:top_k]
    
    def _apply_ranking_strategy(self,
                               evidence_list: List[Any],
                               strategy: str,
                               query: Optional[str] = None,
                               context: Optional[Dict[str, Any]] = None) -> List[float]:
        """Apply specific ranking strategy"""
        
        if strategy == 'relevance':
            return self._calculate_relevance_scores(evidence_list, query)
        
        elif strategy == 'novelty':
            return self._calculate_novelty_scores(evidence_list, context)
        
        elif strategy == 'diversity':
            return self._calculate_diversity_scores(evidence_list)
        
        elif strategy == 'coherence':
            return self._calculate_coherence_scores(evidence_list, query)
        
        elif strategy == 'confidence':
            return self._calculate_confidence_scores(evidence_list)
        
        elif strategy == 'position':
            return self._calculate_position_scores(evidence_list)
        
        elif strategy == 'length':
            return self._calculate_length_scores(evidence_list)
        
        else:
            # Default: uniform scores
            return [0.5] * len(evidence_list)
    
    def _calculate_relevance_scores(self, 
                                  evidence_list: List[Any],
                                  query: Optional[str] = None) -> List[float]:
        """Calculate relevance scores"""
        scores = []
        
        for evidence in evidence_list:
            # Try to get relevance score from evidence object
            if hasattr(evidence, 'relevance_score'):
                scores.append(evidence.relevance_score)
            elif hasattr(evidence, 'metadata') and 'relevance_score' in evidence.metadata:
                scores.append(evidence.metadata['relevance_score'])
            else:
                # Default relevance
                scores.append(0.5)
        
        # Normalize scores to [0, 1]
        if scores:
            min_score = min(scores)
            max_score = max(scores)
            if max_score > min_score:
                scores = [(s - min_score) / (max_score - min_score) for s in scores]
            else:
                scores = [0.5] * len(scores)
        
        return scores
    
    def _calculate_novelty_scores(self,
                                 evidence_list: List[Any],
                                 context: Optional[Dict[str, Any]] = None) -> List[float]:
        """Calculate novelty scores (information not seen before)"""
        if not context or 'seen_evidence' not in context:
            # No context, assume all evidence is novel
            return [1.0] * len(evidence_list)
        
        seen_evidence = context.get('seen_evidence', [])
        if not seen_evidence:
            return [1.0] * len(evidence_list)
        
        scores = []
        for evidence in evidence_list:
            # Calculate similarity with seen evidence
            max_similarity = 0.0
            
            for seen in seen_evidence:
                similarity = self._calculate_evidence_similarity(evidence, seen)
                max_similarity = max(max_similarity, similarity)
            
            # Novelty is inverse of similarity
            novelty = 1.0 - max_similarity
            scores.append(novelty)
        
        return scores
    
    def _calculate_diversity_scores(self, evidence_list: List[Any]) -> List[float]:
        """Calculate diversity scores"""
        if len(evidence_list) <= 1:
            return [1.0] * len(evidence_list)
        
        # Calculate pairwise similarities
        similarity_matrix = np.zeros((len(evidence_list), len(evidence_list)))
        
        for i in range(len(evidence_list)):
            for j in range(i + 1, len(evidence_list)):
                similarity = self._calculate_evidence_similarity(
                    evidence_list[i], evidence_list[j]
                )
                similarity_matrix[i, j] = similarity
                similarity_matrix[j, i] = similarity
        
        # Calculate diversity scores
        scores = []
        for i in range(len(evidence_list)):
            # Diversity is 1 - average similarity to other evidence
            if len(evidence_list) > 1:
                avg_similarity = np.mean(similarity_matrix[i, :])
                diversity = 1.0 - avg_similarity
                scores.append(diversity)
            else:
                scores.append(1.0)
        
        return scores
    
    def _calculate_coherence_scores(self,
                                  evidence_list: List[Any],
                                  query: Optional[str] = None) -> List[float]:
        """Calculate coherence scores (how well evidence fits together)"""
        if len(evidence_list) <= 1:
            return [1.0] * len(evidence_list)
        
        # Calculate coherence with query if available
        if query:
            query_coherence = []
            for evidence in evidence_list:
                coherence = self._calculate_query_coherence(evidence, query)
                query_coherence.append(coherence)
        else:
            query_coherence = [0.5] * len(evidence_list)
        
        # Calculate internal coherence
        internal_coherence = []
        for i, evidence in enumerate(evidence_list):
            # Calculate average similarity with other evidence
            similarities = []
            for j, other_evidence in enumerate(evidence_list):
                if i != j:
                    similarity = self._calculate_evidence_similarity(
                        evidence, other_evidence
                    )
                    similarities.append(similarity)
            
            if similarities:
                internal_coherence.append(np.mean(similarities))
            else:
                internal_coherence.append(0.5)
        
        # Combine query and internal coherence
        scores = []
        for qc, ic in zip(query_coherence, internal_coherence):
            combined = 0.6 * qc + 0.4 * ic
            scores.append(combined)
        
        return scores
    
    def _calculate_confidence_scores(self, evidence_list: List[Any]) -> List[float]:
        """Calculate confidence scores"""
        scores = []
        
        for evidence in evidence_list:
            # Try to get confidence from evidence object
            if hasattr(evidence, 'confidence'):
                scores.append(evidence.confidence)
            elif hasattr(evidence, 'metadata') and 'confidence' in evidence.metadata:
                scores.append(evidence.metadata['confidence'])
            else:
                # Default confidence
                scores.append(0.5)
        
        return scores
    
    def _calculate_position_scores(self, evidence_list: List[Any]) -> List[float]:
        """Calculate position scores (prefer earlier positions)"""
        scores = []
        
        for evidence in evidence_list:
            # Try to get position from evidence
            if hasattr(evidence, 'position'):
                pos = evidence.position
                if isinstance(pos, tuple):
                    pos = pos[0]  # Use start position
            elif hasattr(evidence, 'metadata') and 'position' in evidence.metadata:
                pos = evidence.metadata['position']
            else:
                pos = 0
            
            # Normalize position (lower position = higher score)
            # This is a simple linear decay
            score = max(0.1, 1.0 - (pos / 1000000))  # Adjust scaling as needed
            scores.append(score)
        
        return scores
    
    def _calculate_length_scores(self, evidence_list: List[Any]) -> List[float]:
        """Calculate length scores (prefer medium-length evidence)"""
        scores = []
        lengths = []
        
        for evidence in evidence_list:
            # Get text length
            if hasattr(evidence, 'text'):
                length = len(evidence.text)
            elif hasattr(evidence, 'metadata') and 'length' in evidence.metadata:
                length = evidence.metadata['length']
            else:
                length = 100  # Default
            
            lengths.append(length)
        
        if lengths:
            # Ideal length is median
            ideal_length = np.median(lengths)
            
            for length in lengths:
                # Score based on deviation from ideal length
                deviation = abs(length - ideal_length) / max(ideal_length, 1)
                score = max(0.1, 1.0 - deviation)
                scores.append(score)
        else:
            scores = [0.5] * len(evidence_list)
        
        return scores
    
    def _calculate_evidence_similarity(self, evidence1: Any, evidence2: Any) -> float:
        """Calculate similarity between two evidence pieces"""
        # Extract text from evidence
        text1 = self._extract_text(evidence1)
        text2 = self._extract_text(evidence2)
        
        if not text1 or not text2:
            return 0.0
        
        # Simple text similarity (could be improved with embeddings)
        # For now, use Jaccard similarity of words
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_query_coherence(self, evidence: Any, query: str) -> float:
        """Calculate coherence between evidence and query"""
        evidence_text = self._extract_text(evidence)
        
        if not evidence_text or not query:
            return 0.5
        
        # Simple word overlap
        evidence_words = set(evidence_text.lower().split())
        query_words = set(query.lower().split())
        
        if not evidence_words or not query_words:
            return 0.0
        
        overlap = len(evidence_words.intersection(query_words))
        return overlap / len(query_words) if len(query_words) > 0 else 0.0
    
    def _extract_text(self, evidence: Any) -> str:
        """Extract text from evidence object"""
        if hasattr(evidence, 'text'):
            return evidence.text
        elif hasattr(evidence, 'metadata') and 'text' in evidence.metadata:
            return evidence.metadata['text']
        elif isinstance(evidence, dict) and 'text' in evidence:
            return evidence['text']
        else:
            return ""
    
    def _rerank_for_diversity(self,
                             ranked_evidence: List[RankedEvidence],
                             query: Optional[str] = None,
                             context: Optional[Dict[str, Any]] = None) -> List[RankedEvidence]:
        """Re-rank for diversity using Maximal Marginal Relevance (MMR)"""
        if len(ranked_evidence) <= 2:
            return ranked_evidence
        
        # Parameters for MMR
        lambda_param = 0.7  # Balance between relevance and diversity
        
        selected = []
        remaining = ranked_evidence.copy()
        
        # Start with highest relevance
        first = remaining.pop(0)
        selected.append(first)
        
        while remaining and len(selected) < len(ranked_evidence):
            best_score = -1
            best_idx = -1
            
            for i, candidate in enumerate(remaining):
                # Calculate MMR score
                relevance = candidate.final_score
                
                # Calculate max similarity with selected documents
                max_similarity = 0.0
                for selected_doc in selected:
                    similarity = self._calculate_evidence_similarity(
                        candidate.evidence, selected_doc.evidence
                    )
                    max_similarity = max(max_similarity, similarity)
                
                mmr_score = (lambda_param * relevance - 
                           (1 - lambda_param) * max_similarity)
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i
            
            if best_idx >= 0:
                selected.append(remaining.pop(best_idx))
            else:
                break
        
        # Update final scores based on new order
        for i, evidence in enumerate(selected):
            evidence.final_score = evidence.final_score * (0.9 ** i)  # Decay with position
            evidence.ranking_method = "MMR_reranked"
        
        return selected
    
    def explain_ranking(self, ranked_evidence: RankedEvidence) -> Dict[str, Any]:
        """Provide explanation for ranking decision"""
        explanation = {
            "final_score": ranked_evidence.final_score,
            "component_scores": ranked_evidence.component_scores,
            "ranking_method": ranked_evidence.ranking_method,
            "strengths": [],
            "weaknesses": []
        }
        
        # Analyze component scores
        component_scores = ranked_evidence.component_scores
        
        # Identify strengths (scores > 0.7)
        for strategy, score in component_scores.items():
            if score > 0.7:
                explanation["strengths"].append({
                    "strategy": strategy,
                    "score": score,
                    "reason": self._get_strategy_explanation(strategy, score, "strength")
                })
        
        # Identify weaknesses (scores < 0.3)
        for strategy, score in component_scores.items():
            if score < 0.3:
                explanation["weaknesses"].append({
                    "strategy": strategy,
                    "score": score,
                    "reason": self._get_strategy_explanation(strategy, score, "weakness")
                })
        
        # Overall assessment
        if ranked_evidence.final_score >= 0.8:
            explanation["overall_assessment"] = "Highly relevant evidence"
        elif ranked_evidence.final_score >= 0.6:
            explanation["overall_assessment"] = "Moderately relevant evidence"
        elif ranked_evidence.final_score >= 0.4:
            explanation["overall_assessment"] = "Somewhat relevant evidence"
        else:
            explanation["overall_assessment"] = "Low relevance evidence"
        
        return explanation
    
    def _get_strategy_explanation(self, strategy: str, score: float, assessment: str) -> str:
        """Get explanation for a strategy score"""
        explanations = {
            "relevance": {
                "strength": "Highly relevant to the query",
                "weakness": "Low relevance to the query"
            },
            "novelty": {
                "strength": "Provides new information not seen before",
                "weakness": "Contains information already seen"
            },
            "diversity": {
                "strength": "Different from other evidence pieces",
                "weakness": "Similar to other evidence pieces"
            },
            "coherence": {
                "strength": "Fits well with other evidence",
                "weakness": "Doesn't fit well with other evidence"
            },
            "confidence": {
                "strength": "High confidence in evidence quality",
                "weakness": "Low confidence in evidence quality"
            },
            "position": {
                "strength": "Appears early in the narrative",
                "weakness": "Appears late in the narrative"
            },
            "length": {
                "strength": "Optimal length for evidence",
                "weakness": "Too short or too long for optimal evidence"
            }
        }
        
        if strategy in explanations and assessment in explanations[strategy]:
            return explanations[strategy][assessment]
        
        return f"{assessment.capitalize()} in {strategy}"