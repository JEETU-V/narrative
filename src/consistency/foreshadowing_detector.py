"""
Detects foreshadowing elements in narrative text.
"""

import re
import numpy as np
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass
from collections import defaultdict, Counter
import spacy
from spacy.tokens import Doc, Span
from sentence_transformers import SentenceTransformer
import torch
import torch.nn as nn

@dataclass
class ForeshadowingInstance:
    """A detected instance of foreshadowing."""
    id: str
    foreshadowing_text: str
    payoff_text: str
    foreshadowing_location: Tuple[int, int]
    payoff_location: Tuple[int, int]
    confidence: float
    type: str  # symbolic, verbal, situational, thematic
    connection_strength: float
    symbolic_elements: List[str]
    explanation: str
    
    def __str__(self):
        return f"{self.type.upper()}: {self.foreshadowing_text[:50]}... -> {self.payoff_text[:50]}..."

@dataclass
class ForeshadowingPattern:
    """A pattern of foreshadowing."""
    pattern_type: str
    keywords: List[str]
    common_payoffs: List[str]
    weight: float

class ForeshadowingDetector:
    """Detects foreshadowing in narrative text."""
    
    def __init__(self, spacy_model: str = "en_core_web_sm", 
                 use_embeddings: bool = True):
        self.nlp = spacy.load(spacy_model)
        self.use_embeddings = use_embeddings
        
        if use_embeddings:
            try:
                self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            except ImportError:
                self.use_embeddings = False
                self.sentence_model = None
        
        # Foreshadowing patterns
        self.patterns = self._initialize_patterns()
        
        # Symbolic mappings
        self.symbolic_mappings = {
            'weather': {
                'storm': ['conflict', 'danger', 'turmoil'],
                'rain': ['sadness', 'cleansing', 'renewal'],
                'sunshine': ['happiness', 'success', 'clarity'],
                'fog': ['confusion', 'mystery', 'uncertainty'],
                'darkness': ['danger', 'evil', 'ignorance']
            },
            'colors': {
                'red': ['danger', 'passion', 'anger', 'blood'],
                'black': ['death', 'evil', 'mystery', 'elegance'],
                'white': ['purity', 'innocence', 'peace', 'death'],
                'green': ['envy', 'nature', 'growth', 'sickness'],
                'blue': ['sadness', 'calm', 'stability', 'cold']
            },
            'animals': {
                'raven': ['death', 'prophecy', 'mystery'],
                'wolf': ['danger', 'wildness', 'loyalty'],
                'snake': ['deceit', 'danger', 'transformation'],
                'dove': ['peace', 'innocence', 'purity'],
                'lion': ['courage', 'royalty', 'strength']
            }
        }
        
        # Cache for embeddings
        self.embedding_cache = {}
    
    def _initialize_patterns(self) -> List[ForeshadowingPattern]:
        """Initialize foreshadowing patterns."""
        patterns = [
            ForeshadowingPattern(
                pattern_type='prophecy',
                keywords=['prophecy', 'prophesied', 'foretold', 'omen', 'augury', 
                         'portent', 'prediction', 'oracle', 'divination'],
                common_payoffs=['fulfillment', 'comes true', 'realized', 'manifested'],
                weight=0.9
            ),
            ForeshadowingPattern(
                pattern_type='warning',
                keywords=['warning', 'caution', 'beware', 'danger ahead', 
                         'be careful', 'watch out', 'heed my words'],
                common_payoffs=['disaster', 'tragedy', 'danger', 'attack', 'betrayal'],
                weight=0.8
            ),
            ForeshadowingPattern(
                pattern_type='dream',
                keywords=['dream', 'nightmare', 'vision', 'dreamt', 'saw in a dream'],
                common_payoffs=['comes true', 'realized', 'similar event', 'parallel'],
                weight=0.7
            ),
            ForeshadowingPattern(
                pattern_type='symbolic',
                keywords=[],
                common_payoffs=[],
                weight=0.6
            ),
            ForeshadowingPattern(
                pattern_type='verbal',
                keywords=['little did they know', 'had they known', 
                         'if only they knew', 'unbeknownst to', 'secretly'],
                common_payoffs=['revealed', 'discovered', 'uncovered', 'exposed'],
                weight=0.75
            )
        ]
        return patterns
    
    def detect_foreshadowing(self, text: str, 
                           window_size: int = 1000) -> List[ForeshadowingInstance]:
        """
        Detect foreshadowing in text.
        
        Args:
            text: Input text
            window_size: Maximum distance between foreshadowing and payoff
        
        Returns:
            List of detected foreshadowing instances
        """
        instances = []
        
        # Split text into chunks for processing
        chunks = self._split_into_chunks(text, window_size)
        
        # Process each chunk
        for chunk_idx, chunk in enumerate(chunks):
            chunk_start = chunk_idx * window_size
            
            # Extract sentences
            doc = self.nlp(chunk)
            sentences = list(doc.sents)
            
            # Get sentence embeddings if available
            if self.use_embeddings and self.sentence_model:
                sentence_texts = [sent.text for sent in sentences]
                sentence_embeddings = self.sentence_model.encode(sentence_texts)
            else:
                sentence_embeddings = None
            
            # Check for pattern-based foreshadowing
            pattern_instances = self._detect_pattern_foreshadowing(
                sentences, sentence_embeddings, chunk_start
            )
            instances.extend(pattern_instances)
            
            # Check for symbolic foreshadowing
            symbolic_instances = self._detect_symbolic_foreshadowing(
                sentences, sentence_embeddings, chunk_start
            )
            instances.extend(symbolic_instances)
        
        # Filter and deduplicate instances
        filtered_instances = self._filter_instances(instances)
        
        return filtered_instances
    
    def _split_into_chunks(self, text: str, chunk_size: int) -> List[str]:
        """Split text into overlapping chunks."""
        chunks = []
        for i in range(0, len(text), chunk_size // 2):
            chunk = text[i:i + chunk_size]
            if chunk:
                chunks.append(chunk)
        return chunks
    
    def _detect_pattern_foreshadowing(self, sentences: List[Span],
                                     embeddings: Optional[np.ndarray],
                                     offset: int) -> List[ForeshadowingInstance]:
        """Detect pattern-based foreshadowing."""
        instances = []
        
        for pattern in self.patterns:
            if not pattern.keywords:
                continue
            
            # Find sentences containing pattern keywords
            for i, sent in enumerate(sentences):
                sent_text = sent.text.lower()
                
                if any(keyword in sent_text for keyword in pattern.keywords):
                    # Found potential foreshadowing
                    foreshadowing_sent = sent
                    
                    # Look for payoff in subsequent sentences
                    for j in range(i + 1, min(i + 20, len(sentences))):  # Look ahead 20 sentences
                        payoff_sent = sentences[j]
                        
                        # Check if payoff sentence contains common payoff words
                        payoff_text = payoff_sent.text.lower()
                        payoff_score = sum(1 for word in pattern.common_payoffs 
                                         if word in payoff_text)
                        
                        # Calculate semantic similarity if embeddings available
                        similarity = 0.0
                        if embeddings is not None:
                            similarity = self._calculate_similarity(
                                embeddings[i], embeddings[j]
                            )
                        
                        # Combined score
                        combined_score = (payoff_score * 0.3 + 
                                        similarity * 0.5 + 
                                        pattern.weight * 0.2)
                        
                        if combined_score > 0.5:  # Threshold
                            instance = ForeshadowingInstance(
                                id=f"pattern_{len(instances)}",
                                foreshadowing_text=foreshadowing_sent.text,
                                payoff_text=payoff_sent.text,
                                foreshadowing_location=(
                                    offset + foreshadowing_sent.start_char,
                                    offset + foreshadowing_sent.end_char
                                ),
                                payoff_location=(
                                    offset + payoff_sent.start_char,
                                    offset + payoff_sent.end_char
                                ),
                                confidence=combined_score,
                                type=pattern.pattern_type,
                                connection_strength=similarity,
                                symbolic_elements=self._extract_symbolic_elements(
                                    foreshadowing_sent.text
                                ),
                                explanation=self._generate_explanation(
                                    pattern.pattern_type, 
                                    foreshadowing_sent.text,
                                    payoff_sent.text
                                )
                            )
                            instances.append(instance)
        
        return instances
    
    def _detect_symbolic_foreshadowing(self, sentences: List[Span],
                                      embeddings: Optional[np.ndarray],
                                      offset: int) -> List[ForeshadowingInstance]:
        """Detect symbolic foreshadowing."""
        instances = []
        
        # Extract symbolic elements from each sentence
        symbolic_data = []
        for i, sent in enumerate(sentences):
            symbols = self._extract_symbolic_elements(sent.text)
            if symbols:
                symbolic_data.append({
                    'sentence': sent,
                    'index': i,
                    'symbols': symbols,
                    'meanings': [self._get_symbol_meanings(s) for s in symbols]
                })
        
        # Look for symbolic connections
        for i, data1 in enumerate(symbolic_data):
            for j, data2 in enumerate(symbolic_data[i+1:], i+1):
                # Check if symbols connect to later events
                connection_score = self._calculate_symbolic_connection(
                    data1, data2, sentences, embeddings
                )
                
                if connection_score > 0.6:  # Threshold
                    instance = ForeshadowingInstance(
                        id=f"symbolic_{len(instances)}",
                        foreshadowing_text=data1['sentence'].text,
                        payoff_text=data2['sentence'].text,
                        foreshadowing_location=(
                            offset + data1['sentence'].start_char,
                            offset + data1['sentence'].end_char
                        ),
                        payoff_location=(
                            offset + data2['sentence'].start_char,
                            offset + data2['sentence'].end_char
                        ),
                        confidence=connection_score,
                        type='symbolic',
                        connection_strength=connection_score,
                        symbolic_elements=data1['symbols'],
                        explanation=self._generate_symbolic_explanation(
                            data1, data2, connection_score
                        )
                    )
                    instances.append(instance)
        
        return instances
    
    def _extract_symbolic_elements(self, text: str) -> List[str]:
        """Extract symbolic elements from text."""
        symbols = []
        doc = self.nlp(text)
        
        # Check for symbolic nouns
        for token in doc:
            token_text = token.text.lower()
            
            # Check in symbolic mappings
            for category, mapping in self.symbolic_mappings.items():
                if token_text in mapping:
                    symbols.append(token_text)
            
            # Check for symbolic adjectives
            if token.pos_ == 'ADJ':
                adj_symbols = ['dark', 'light', 'bright', 'dull', 'cold', 'warm',
                              'sharp', 'blunt', 'heavy', 'light', 'empty', 'full']
                if token_text in adj_symbols:
                    symbols.append(token_text)
        
        # Check for symbolic phrases
        symbolic_phrases = [
            'broken mirror', 'black cat', 'shooting star', 'full moon',
            'blood moon', 'raven\'s cry', 'wolf\'s howl', 'snake\'s hiss'
        ]
        
        for phrase in symbolic_phrases:
            if phrase in text.lower():
                symbols.append(phrase)
        
        return list(set(symbols))
    
    def _get_symbol_meanings(self, symbol: str) -> List[str]:
        """Get possible meanings for a symbol."""
        meanings = []
        
        for category, mapping in self.symbolic_mappings.items():
            if symbol in mapping:
                meanings.extend(mapping[symbol])
        
        return meanings
    
    def _calculate_symbolic_connection(self, data1: Dict, data2: Dict,
                                      sentences: List[Span],
                                      embeddings: Optional[np.ndarray]) -> float:
        """Calculate connection strength between symbolic elements."""
        score = 0.0
        
        # Check for shared symbols
        shared_symbols = set(data1['symbols']).intersection(set(data2['symbols']))
        if shared_symbols:
            score += 0.3
        
        # Check for related meanings
        all_meanings1 = [meaning for sublist in data1['meanings'] for meaning in sublist]
        all_meanings2 = [meaning for sublist in data2['meanings'] for meaning in sublist]
        
        shared_meanings = set(all_meanings1).intersection(set(all_meanings2))
        if shared_meanings:
            score += 0.2
        
        # Semantic similarity if embeddings available
        if embeddings is not None:
            similarity = self._calculate_similarity(
                embeddings[data1['index']], embeddings[data2['index']]
            )
            score += similarity * 0.5
        
        return min(1.0, score)
    
    def _calculate_similarity(self, emb1: np.ndarray, 
                            emb2: np.ndarray) -> float:
        """Calculate cosine similarity between embeddings."""
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = np.dot(emb1, emb2) / (norm1 * norm2)
        return float(similarity)
    
    def _generate_explanation(self, pattern_type: str,
                            foreshadowing: str, payoff: str) -> str:
        """Generate explanation for detected foreshadowing."""
        explanations = {
            'prophecy': f"The prophecy '{foreshadowing[:50]}...' foreshadows the later event '{payoff[:50]}...'",
            'warning': f"The warning '{foreshadowing[:50]}...' foreshadows the danger that occurs: '{payoff[:50]}...'",
            'dream': f"The dream/vision '{foreshadowing[:50]}...' foreshadows the real event '{payoff[:50]}...'",
            'verbal': f"The narrative comment '{foreshadowing[:50]}...' hints at the later revelation '{payoff[:50]}...'",
            'symbolic': f"Symbolic elements in '{foreshadowing[:50]}...' foreshadow events in '{payoff[:50]}...'"
        }
        
        return explanations.get(pattern_type, 
                              f"Potential foreshadowing connection detected.")
    
    def _generate_symbolic_explanation(self, data1: Dict, data2: Dict,
                                     score: float) -> str:
        """Generate explanation for symbolic foreshadowing."""
        symbols = ', '.join(data1['symbols'][:3])
        meanings = []
        
        for symbol in data1['symbols'][:2]:
            symbol_meanings = self._get_symbol_meanings(symbol)
            if symbol_meanings:
                meanings.extend(symbol_meanings[:2])
        
        unique_meanings = list(set(meanings))[:3]
        
        return (f"Symbolic elements '{symbols}' (suggesting {', '.join(unique_meanings)}) "
                f"foreshadow later events with {score:.0%} confidence.")
    
    def _filter_instances(self, instances: List[ForeshadowingInstance]) -> List[ForeshadowingInstance]:
        """Filter and deduplicate foreshadowing instances."""
        if not instances:
            return []
        
        # Sort by confidence
        instances.sort(key=lambda x: x.confidence, reverse=True)
        
        # Remove duplicates (similar foreshadowing pointing to same payoff)
        filtered = []
        seen_pairs = set()
        
        for instance in instances:
            pair_key = (instance.foreshadowing_location[0], 
                       instance.payoff_location[0])
            
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                filtered.append(instance)
        
        return filtered
    
    def analyze_foreshadowing_density(self, text: str, 
                                     chunk_size: int = 5000) -> Dict[str, float]:
        """
        Analyze foreshadowing density throughout the text.
        
        Returns:
            Dictionary with density metrics
        """
        # Split text into chapters/sections (simplified)
        sections = self._split_into_sections(text, chunk_size)
        
        analysis = {
            'total_instances': 0,
            'density_per_section': [],
            'type_distribution': defaultdict(int),
            'average_confidence': 0.0,
            'foreshadowing_ratio': 0.0
        }
        
        all_instances = []
        
        for section_idx, section in enumerate(sections):
            instances = self.detect_foreshadowing(section)
            all_instances.extend(instances)
            
            # Calculate density for this section
            word_count = len(section.split())
            if word_count > 0:
                density = len(instances) / (word_count / 1000)  # instances per 1000 words
            else:
                density = 0
            
            analysis['density_per_section'].append({
                'section': section_idx,
                'density': density,
                'instance_count': len(instances)
            })
        
        # Overall statistics
        if all_instances:
            analysis['total_instances'] = len(all_instances)
            analysis['average_confidence'] = np.mean([i.confidence for i in all_instances])
            
            # Type distribution
            for instance in all_instances:
                analysis['type_distribution'][instance.type] += 1
            
            # Foreshadowing ratio
            total_sentences = len(list(self.nlp(text).sents))
            if total_sentences > 0:
                analysis['foreshadowing_ratio'] = len(all_instances) / total_sentences
        
        return analysis
    
    def _split_into_sections(self, text: str, chunk_size: int) -> List[str]:
        """Split text into sections."""
        # Simple splitting by paragraphs or chapter markers
        sections = []
        
        # Try to split by double newlines (paragraphs)
        paragraphs = text.split('\n\n')
        
        current_section = []
        current_size = 0
        
        for para in paragraphs:
            para_size = len(para.split())
            
            if current_size + para_size > chunk_size and current_section:
                sections.append(' '.join(current_section))
                current_section = [para]
                current_size = para_size
            else:
                current_section.append(para)
                current_size += para_size
        
        if current_section:
            sections.append(' '.join(current_section))
        
        return sections
    
    def generate_report(self, text: str) -> Dict[str, Any]:
        """Generate comprehensive foreshadowing report."""
        # Detect all foreshadowing
        instances = self.detect_foreshadowing(text)
        
        # Analyze density
        density_analysis = self.analyze_foreshadowing_density(text)
        
        # Group instances by type
        instances_by_type = defaultdict(list)
        for instance in instances:
            instances_by_type[instance.type].append(instance)
        
        # Calculate effectiveness scores
        effectiveness = {}
        for foreshadow_type, type_instances in instances_by_type.items():
            if type_instances:
                avg_confidence = np.mean([i.confidence for i in type_instances])
                avg_distance = np.mean([i.payoff_location[0] - i.foreshadowing_location[0] 
                                      for i in type_instances])
                
                # Effectiveness: higher confidence and optimal distance is better
                # Optimal distance: not too close, not too far (normalized)
                distance_score = 1.0 - min(1.0, abs(avg_distance - 5000) / 10000)
                effectiveness[foreshadow_type] = avg_confidence * 0.7 + distance_score * 0.3
        
        report = {
            'summary': {
                'total_foreshadowing_instances': len(instances),
                'average_confidence': density_analysis['average_confidence'],
                'foreshadowing_density': density_analysis['foreshadowing_ratio'],
                'most_common_type': max(density_analysis['type_distribution'].items(), 
                                       key=lambda x: x[1])[0] if density_analysis['type_distribution'] else None
            },
            'by_type': {
                'counts': dict(density_analysis['type_distribution']),
                'effectiveness': effectiveness
            },
            'density_analysis': density_analysis['density_per_section'],
            'key_instances': sorted(instances, key=lambda x: x.confidence, reverse=True)[:10],
            'recommendations': self._generate_recommendations(instances, density_analysis)
        }
        
        return report
    
    def _generate_recommendations(self, instances: List[ForeshadowingInstance],
                                density_analysis: Dict) -> List[str]:
        """Generate writing recommendations based on analysis."""
        recommendations = []
        
        # Check foreshadowing density
        total_instances = len(instances)
        if total_instances == 0:
            recommendations.append("Consider adding some foreshadowing to build anticipation.")
        elif total_instances < 5:
            recommendations.append("Moderate amount of foreshadowing detected. Good balance.")
        else:
            recommendations.append("Substantial foreshadowing detected. Ensure payoffs are satisfying.")
        
        # Check distribution
        density_values = [d['density'] for d in density_analysis.get('density_per_section', [])]
        if density_values:
            density_variance = np.var(density_values)
            if density_variance > 0.5:
                recommendations.append("Foreshadowing density varies significantly between sections. Consider more even distribution.")
        
        # Check confidence scores
        confidences = [i.confidence for i in instances]
        if confidences:
            avg_confidence = np.mean(confidences)
            if avg_confidence < 0.5:
                recommendations.append("Some foreshadowing connections are weak. Consider strengthening symbolic or thematic links.")
        
        return recommendations
    
    def visualize_foreshadowing_network(self, instances: List[ForeshadowingInstance]) -> Dict:
        """Create network visualization of foreshadowing connections."""
        network = {
            'nodes': [],
            'edges': []
        }
        
        # Add nodes for foreshadowing instances
        for i, instance in enumerate(instances):
            network['nodes'].append({
                'id': f"f_{i}",
                'label': instance.foreshadowing_text[:30] + "...",
                'type': 'foreshadowing',
                'confidence': instance.confidence,
                'foreshadowing_type': instance.type
            })
            
            network['nodes'].append({
                'id': f"p_{i}",
                'label': instance.payoff_text[:30] + "...",
                'type': 'payoff',
                'confidence': instance.confidence
            })
            
            # Add edge
            network['edges'].append({
                'source': f"f_{i}",
                'target': f"p_{i}",
                'strength': instance.connection_strength,
                'type': instance.type,
                'explanation': instance.explanation[:100] + "..."
            })
        
        return network