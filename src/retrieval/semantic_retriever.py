"""Semantic retriever focusing on meaning and context"""
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Set
import logging
from dataclasses import dataclass, field
import re
from collections import defaultdict
import hashlib

from config.paths import paths
from config.settings import config
from src.core.embedding_manager import AdvancedEmbeddingManager
from src.ner.character_tracker import AdvancedCharacterTracker

logger = logging.getLogger(__name__)

@dataclass
class SemanticEvidence:
    """Semantic evidence with context and meaning"""
    text: str
    chunk_id: str
    relevance_score: float
    semantic_tags: List[str]
    context_window: str
    position: Tuple[int, int]
    relationships: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "text": self.text,
            "chunk_id": self.chunk_id,
            "relevance_score": self.relevance_score,
            "semantic_tags": self.semantic_tags,
            "context_window": self.context_window,
            "position": self.position,
            "relationships": self.relationships,
            "metadata": self.metadata
        }

class SemanticRetriever:
    """Semantic retriever focusing on meaning, context, and relationships"""
    
    def __init__(self, config, embedding_manager: Optional[AdvancedEmbeddingManager] = None):
        self.config = config
        self.embedding_manager = embedding_manager or AdvancedEmbeddingManager(config, config)
        
        # Semantic knowledge base (could be loaded from file)
        self.semantic_knowledge = self._load_semantic_knowledge()
        
        # Relationship patterns
        self.relationship_patterns = self._compile_relationship_patterns()
        
        # Cache for semantic analyses
        self.cache = {}
        
        logger.info("SemanticRetriever initialized")
    
    def _load_semantic_knowledge(self) -> Dict[str, Any]:
        """Load semantic knowledge base"""
        # In a production system, this would load from a file or database
        # For now, we'll use a simple built-in knowledge base
        
        return {
            "character_traits": {
                "brave": ["courageous", "fearless", "heroic", "valiant"],
                "cowardly": ["timid", "fearful", "spineless", "pusillanimous"],
                "intelligent": ["smart", "clever", "wise", "knowledgeable"],
                "kind": ["compassionate", "gentle", "benevolent", "caring"],
                "cruel": ["mean", "malicious", "sadistic", "vicious"],
                "honest": ["truthful", "sincere", "forthright", "candid"],
                "deceitful": ["dishonest", "lying", "duplicitous", "fraudulent"],
                "loyal": ["faithful", "devoted", "dedicated", "steadfast"],
                "treacherous": ["disloyal", "traitorous", "perfidious", "unfaithful"]
            },
            "relationship_types": {
                "friendship": ["friends", "companions", "allies", "confidants"],
                "romantic": ["lovers", "partners", "sweethearts", "beloved"],
                "familial": ["family", "relatives", "kin", "blood relations"],
                "adversarial": ["enemies", "rivals", "opponents", "foes"],
                "professional": ["colleagues", "coworkers", "associates", "partners"],
                "mentorship": ["mentor", "protégé", "teacher", "student"]
            },
            "plot_elements": {
                "conflict": ["struggle", "battle", "fight", "dispute"],
                "resolution": ["solution", "outcome", "conclusion", "ending"],
                "climax": ["peak", "culmination", "pinnacle", "zenith"],
                "foreshadowing": ["hint", "omen", "portent", "premonition"],
                "revelation": ["disclosure", "unveiling", "exposure", "discovery"]
            },
            "themes": {
                "love": ["romance", "affection", "passion", "devotion"],
                "betrayal": ["treachery", "disloyalty", "deception", "duplicity"],
                "revenge": ["vengeance", "retribution", "payback", "reprisal"],
                "redemption": ["salvation", "atonement", "forgiveness", "reconciliation"],
                "power": ["authority", "control", "dominance", "influence"]
            }
        }
    
    def _compile_relationship_patterns(self) -> List[Tuple[str, str, str]]:
        """Compile patterns for relationship extraction"""
        patterns = [
            # Subject-Verb-Object patterns
            (r'(\w+) (loves|hates|trusts|distrusts|helps|hinders) (\w+)', 'emotional'),
            (r'(\w+) (is|was) (?:the )?(friend|enemy|rival|ally) of (\w+)', 'social'),
            (r'(\w+) and (\w+) (?:are|were) (?:close )?(friends|enemies|lovers)', 'social'),
            (r'(\w+) (?:is|was) (?:married|engaged) to (\w+)', 'familial'),
            (r'(\w+) (?:is|was) the (?:father|mother|son|daughter) of (\w+)', 'familial'),
            (r'(\w+) (?:works|worked) (?:for|with) (\w+)', 'professional'),
            (r'(\w+) (?:teaches|taught|mentors|mentored) (\w+)', 'professional'),
            
            # Interaction patterns
            (r'(\w+) said to (\w+)', 'communication'),
            (r'(\w+) looked at (\w+)', 'observation'),
            (r'(\w+) touched (\w+)', 'physical'),
            (r'(\w+) fought with (\w+)', 'conflict'),
            (r'(\w+) protected (\w+)', 'protective'),
            
            # Implicit relationship patterns
            (r'(\w+)\'s (?:friend|enemy|brother|sister) (\w+)', 'implied'),
            (r'the relationship between (\w+) and (\w+)', 'explicit'),
            (r'(\w+) and (\w+) shared a', 'shared_experience'),
        ]
        
        return patterns
    
    def retrieve_semantic(self,
                         query: str,
                         chunks: List[Dict[str, Any]],
                         character_analysis: Optional[Dict[str, Any]] = None,
                         top_k: int = 10,
                         include_context: bool = True) -> List[SemanticEvidence]:
        """
        Semantic retrieval focusing on meaning and relationships
        
        Args:
            query: Query text
            chunks: List of text chunks
            character_analysis: Character analysis results
            top_k: Number of results to return
            include_context: Whether to include context window
            
        Returns:
            List of semantic evidence
        """
        logger.debug(f"Semantic retrieval for query: {query[:50]}...")
        
        # Check cache
        cache_key = f"semantic_{hashlib.md5(query.encode()).hexdigest()}_{hashlib.md5(str(chunks).encode()).hexdigest()}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # Extract semantic features from query
        query_features = self._extract_semantic_features(query)
        
        # Score chunks based on semantic relevance
        chunk_scores = []
        chunk_features_list = []
        
        for i, chunk in enumerate(chunks):
            chunk_text = chunk.get('text', '')
            
            # Extract semantic features from chunk
            chunk_features = self._extract_semantic_features(chunk_text)
            chunk_features_list.append(chunk_features)
            
            # Calculate semantic similarity with query
            similarity = self._calculate_semantic_similarity(query_features, chunk_features)
            
            # Adjust based on character relevance
            if character_analysis:
                character_relevance = self._calculate_character_relevance(
                    chunk_text, character_analysis
                )
                similarity += character_relevance * 0.3
            
            # Adjust based on relationship relevance
            relationship_relevance = self._calculate_relationship_relevance(
                chunk_text, query
            )
            similarity += relationship_relevance * 0.2
            
            chunk_scores.append(similarity)
        
        # Get top_k chunks
        chunk_scores = np.array(chunk_scores)
        top_indices = np.argsort(chunk_scores)[-top_k:][::-1]
        
        evidence = []
        for idx in top_indices:
            if chunk_scores[idx] > 0:
                chunk = chunks[idx]
                chunk_text = chunk.get('text', '')
                
                # Get context window
                context_window = ""
                if include_context:
                    context_window = self._get_context_window(chunks, idx)
                
                # Extract relationships
                relationships = self._extract_relationships(chunk_text)
                
                # Extract semantic tags
                semantic_tags = self._extract_semantic_tags(chunk_features_list[idx])
                
                evidence.append(SemanticEvidence(
                    text=chunk_text,
                    chunk_id=chunk.get('chunk_id', f'chunk_{idx}'),
                    relevance_score=float(chunk_scores[idx]),
                    semantic_tags=semantic_tags,
                    context_window=context_window,
                    position=(chunk.get('start_pos', 0), chunk.get('end_pos', 0)),
                    relationships=relationships,
                    metadata={
                        "chunk_index": idx,
                        "feature_count": len(chunk_features_list[idx]),
                        "relationship_count": len(relationships)
                    }
                ))
        
        # Cache results
        self.cache[cache_key] = evidence
        
        return evidence
    
    def _extract_semantic_features(self, text: str) -> Dict[str, float]:
        """Extract semantic features from text"""
        features = defaultdict(float)
        text_lower = text.lower()
        
        # Check for character traits
        for trait, synonyms in self.semantic_knowledge["character_traits"].items():
            # Check for trait word
            if trait in text_lower:
                features[f"trait_{trait}"] += 1.0
            
            # Check for synonyms
            for synonym in synonyms:
                if synonym in text_lower:
                    features[f"trait_{trait}"] += 0.5
        
        # Check for relationship types
        for rel_type, synonyms in self.semantic_knowledge["relationship_types"].items():
            for synonym in synonyms:
                if synonym in text_lower:
                    features[f"relationship_{rel_type}"] += 1.0
        
        # Check for plot elements
        for element, synonyms in self.semantic_knowledge["plot_elements"].items():
            for synonym in synonyms:
                if synonym in text_lower:
                    features[f"plot_{element}"] += 1.0
        
        # Check for themes
        for theme, synonyms in self.semantic_knowledge["themes"].items():
            for synonym in synonyms:
                if synonym in text_lower:
                    features[f"theme_{theme}"] += 1.0
        
        # Extract action verbs
        action_verbs = self._extract_action_verbs(text)
        for verb in action_verbs:
            features[f"action_{verb}"] += 1.0
        
        # Extract emotional words
        emotional_words = self._extract_emotional_words(text)
        for emotion in emotional_words:
            features[f"emotion_{emotion}"] += 1.0
        
        return dict(features)
    
    def _extract_action_verbs(self, text: str) -> List[str]:
        """Extract action verbs from text"""
        # Simple verb extraction - could be improved with POS tagging
        common_verbs = [
            'run', 'jump', 'fight', 'attack', 'defend', 'escape', 'chase',
            'speak', 'shout', 'whisper', 'argue', 'discuss', 'explain',
            'think', 'consider', 'plan', 'decide', 'realize', 'understand',
            'feel', 'experience', 'suffer', 'enjoy', 'love', 'hate',
            'create', 'build', 'destroy', 'change', 'transform', 'become',
            'find', 'lose', 'search', 'discover', 'hide', 'reveal'
        ]
        
        found_verbs = []
        text_lower = text.lower()
        
        for verb in common_verbs:
            # Check for verb in different forms
            if (verb in text_lower or 
                f"{verb}s" in text_lower or
                f"{verb}ed" in text_lower or
                f"{verb}ing" in text_lower):
                found_verbs.append(verb)
        
        return found_verbs
    
    def _extract_emotional_words(self, text: str) -> List[str]:
        """Extract emotional words from text"""
        emotions = {
            'happy': ['happy', 'joyful', 'delighted', 'pleased', 'content'],
            'sad': ['sad', 'unhappy', 'depressed', 'mournful', 'melancholy'],
            'angry': ['angry', 'furious', 'enraged', 'irate', 'wrathful'],
            'afraid': ['afraid', 'fearful', 'scared', 'terrified', 'frightened'],
            'surprised': ['surprised', 'astonished', 'amazed', 'shocked', 'stunned'],
            'disgusted': ['disgusted', 'repulsed', 'revolted', 'sickened', 'nauseated'],
            'excited': ['excited', 'thrilled', 'eager', 'enthusiastic', 'animated'],
            'calm': ['calm', 'peaceful', 'serene', 'tranquil', 'relaxed']
        }
        
        found_emotions = []
        text_lower = text.lower()
        
        for emotion, words in emotions.items():
            for word in words:
                if word in text_lower:
                    found_emotions.append(emotion)
                    break  # Only add emotion once
        
        return found_emotions
    
    def _calculate_semantic_similarity(self, 
                                     features1: Dict[str, float], 
                                     features2: Dict[str, float]) -> float:
        """Calculate semantic similarity between feature sets"""
        if not features1 or not features2:
            return 0.0
        
        # Get all unique feature names
        all_features = set(features1.keys()) | set(features2.keys())
        
        # Create feature vectors
        vec1 = np.array([features1.get(f, 0.0) for f in all_features])
        vec2 = np.array([features2.get(f, 0.0) for f in all_features])
        
        # Calculate cosine similarity
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = np.dot(vec1, vec2) / (norm1 * norm2)
        
        # Apply weighting based on feature importance
        important_features = [f for f in all_features if f.startswith(('trait_', 'theme_'))]
        if important_features:
            # Give extra weight to important features
            important_sim = 0.0
            for f in important_features:
                val1 = features1.get(f, 0.0)
                val2 = features2.get(f, 0.0)
                if val1 > 0 and val2 > 0:
                    important_sim += min(val1, val2)
            
            if important_sim > 0:
                similarity = 0.7 * similarity + 0.3 * important_sim
        
        return float(similarity)
    
    def _calculate_character_relevance(self, 
                                     text: str, 
                                     character_analysis: Dict[str, Any]) -> float:
        """Calculate relevance to character analysis"""
        if not character_analysis or 'characters' not in character_analysis:
            return 0.0
        
        relevance = 0.0
        text_lower = text.lower()
        
        for character in character_analysis['characters']:
            # Get character name
            if hasattr(character, 'canonical_name'):
                char_name = character.canonical_name
            elif isinstance(character, dict) and 'canonical_name' in character:
                char_name = character['canonical_name']
            else:
                continue
            
            # Check if character is mentioned
            if char_name.lower() in text_lower:
                relevance += 0.5
            
            # Check for character attributes
            if hasattr(character, 'attributes'):
                for attr_type, attr_values in character.attributes.items():
                    for value in attr_values:
                        if value.lower() in text_lower:
                            relevance += 0.3
            
            # Check for character relationships
            if hasattr(character, 'relationships'):
                for rel_type, rels in character.relationships.items():
                    for rel_char_id, strength in rels:
                        # This would require looking up the other character
                        relevance += strength * 0.2
        
        # Normalize relevance
        return min(relevance, 1.0)
    
    def _calculate_relationship_relevance(self, text: str, query: str) -> float:
        """Calculate relevance based on relationships"""
        # Extract relationships from text
        text_relationships = self._extract_relationships(text)
        query_relationships = self._extract_relationships(query)
        
        if not text_relationships or not query_relationships:
            return 0.0
        
        # Calculate similarity between relationship sets
        similarity = 0.0
        
        for q_rel in query_relationships:
            for t_rel in text_relationships:
                # Check if relationships are similar
                rel_similarity = self._compare_relationships(q_rel, t_rel)
                similarity += rel_similarity
        
        # Normalize
        max_pairs = len(query_relationships) * len(text_relationships)
        if max_pairs > 0:
            similarity /= max_pairs
        
        return similarity
    
    def _extract_relationships(self, text: str) -> List[Dict[str, Any]]:
        """Extract relationships from text"""
        relationships = []
        text_lower = text.lower()
        
        for pattern, rel_type, relationship_type in self.relationship_patterns:
            matches = re.finditer(pattern, text_lower, re.IGNORECASE)
            
            for match in matches:
                groups = match.groups()
                if len(groups) >= 2:
                    # Extract entities
                    entity1 = groups[0]
                    entity2 = groups[-1]
                    
                    # Determine relationship strength
                    strength = self._determine_relationship_strength(
                        rel_type, text_lower
                    )
                    
                    relationship = {
                        "entity1": entity1,
                        "entity2": entity2,
                        "type": relationship_type,
                        "strength": strength,
                        "text": match.group(0),
                        "context": text_lower[max(0, match.start()-50):min(len(text_lower), match.end()+50)]
                    }
                    
                    relationships.append(relationship)
        
        return relationships
    
    def _determine_relationship_strength(self, rel_type: str, context: str) -> float:
        """Determine strength of relationship based on context"""
        base_strength = 0.5
        
        # Adjust based on relationship type
        type_strengths = {
            'emotional': 0.8,
            'familial': 0.9,
            'social': 0.7,
            'professional': 0.6,
            'communication': 0.5,
            'physical': 0.8,
            'conflict': 0.9,
            'protective': 0.8,
            'implied': 0.4,
            'explicit': 1.0,
            'shared_experience': 0.7
        }
        
        strength = type_strengths.get(rel_type, base_strength)
        
        # Adjust based on intensifiers in context
        intensifiers = ['very', 'extremely', 'deeply', 'truly', 'completely']
        for intensifier in intensifiers:
            if intensifier in context:
                strength = min(strength * 1.2, 1.0)
        
        # Adjust based on qualifiers
        qualifiers = ['slightly', 'somewhat', 'barely', 'hardly']
        for qualifier in qualifiers:
            if qualifier in context:
                strength = max(strength * 0.8, 0.1)
        
        return strength
    
    def _compare_relationships(self, rel1: Dict[str, Any], rel2: Dict[str, Any]) -> float:
        """Compare two relationships for similarity"""
        similarity = 0.0
        
        # Check relationship type
        if rel1.get('type') == rel2.get('type'):
            similarity += 0.3
        
        # Check if entities match (could be improved with entity resolution)
        if (rel1.get('entity1') == rel2.get('entity1') and 
            rel1.get('entity2') == rel2.get('entity2')):
            similarity += 0.4
        elif (rel1.get('entity1') == rel2.get('entity2') and 
              rel1.get('entity2') == rel2.get('entity1')):
            similarity += 0.3  # Reverse relationship
        
        # Check relationship strength similarity
        strength1 = rel1.get('strength', 0.5)
        strength2 = rel2.get('strength', 0.5)
        strength_sim = 1.0 - abs(strength1 - strength2)
        similarity += strength_sim * 0.3
        
        return min(similarity, 1.0)
    
    def _get_context_window(self, chunks: List[Dict[str, Any]], idx: int, window_size: int = 2) -> str:
        """Get context window around a chunk"""
        start_idx = max(0, idx - window_size)
        end_idx = min(len(chunks), idx + window_size + 1)
        
        context_chunks = []
        for i in range(start_idx, end_idx):
            if i == idx:
                context_chunks.append(f">>> {chunks[i].get('text', '')} <<<")
            else:
                context_chunks.append(chunks[i].get('text', ''))
        
        return "\n\n...\n\n".join(context_chunks)
    
    def _extract_semantic_tags(self, features: Dict[str, float]) -> List[str]:
        """Extract semantic tags from features"""
        tags = []
        
        for feature, score in features.items():
            if score > 0.5:
                # Extract the meaningful part of the feature name
                if feature.startswith('trait_'):
                    tags.append(feature[6:])  # Remove 'trait_'
                elif feature.startswith('theme_'):
                    tags.append(feature[6:])  # Remove 'theme_'
                elif feature.startswith('plot_'):
                    tags.append(feature[5:])  # Remove 'plot_'
                elif feature.startswith('relationship_'):
                    tags.append(feature[13:])  # Remove 'relationship_'
                elif feature.startswith('action_'):
                    tags.append(f"action:{feature[7:]}")
                elif feature.startswith('emotion_'):
                    tags.append(f"emotion:{feature[8:]}")
        
        # Return top 10 tags by score
        sorted_tags = sorted(
            tags,
            key=lambda t: features.get(self._get_feature_name(t), 0),
            reverse=True
        )[:10]
        
        return sorted_tags
    
    def _get_feature_name(self, tag: str) -> str:
        """Get feature name from tag"""
        if ':' in tag:
            prefix, value = tag.split(':', 1)
            return f"{prefix}_{value}"
        else:
            # Try to guess the feature type
            for feature_type in ['trait', 'theme', 'plot', 'relationship']:
                if any(word in tag for word in self.semantic_knowledge.get(f"{feature_type}s", {})):
                    return f"{feature_type}_{tag}"
        
        return tag
    
    def analyze_semantic_structure(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze semantic structure across chunks"""
        all_features = []
        all_relationships = []
        
        for chunk in chunks:
            chunk_text = chunk.get('text', '')
            
            # Extract features
            features = self._extract_semantic_features(chunk_text)
            all_features.append(features)
            
            # Extract relationships
            relationships = self._extract_relationships(chunk_text)
            all_relationships.extend(relationships)
        
        # Analyze feature distribution
        feature_distribution = defaultdict(int)
        for features in all_features:
            for feature, score in features.items():
                if score > 0.3:
                    feature_distribution[feature] += 1
        
        # Analyze relationship network
        relationship_types = defaultdict(int)
        relationship_strengths = []
        
        for rel in all_relationships:
            relationship_types[rel.get('type', 'unknown')] += 1
            relationship_strengths.append(rel.get('strength', 0.5))
        
        # Calculate semantic coherence
        coherence = self._calculate_semantic_coherence(all_features)
        
        return {
            "total_chunks": len(chunks),
            "unique_features": len(feature_distribution),
            "total_relationships": len(all_relationships),
            "relationship_types": dict(relationship_types),
            "avg_relationship_strength": np.mean(relationship_strengths) if relationship_strengths else 0,
            "semantic_coherence": coherence,
            "feature_distribution": dict(sorted(
                feature_distribution.items(),
                key=lambda x: x[1],
                reverse=True
            )[:20]),  # Top 20 features
            "most_common_relationships": sorted(
                relationship_types.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]
        }
    
    def _calculate_semantic_coherence(self, features_list: List[Dict[str, float]]) -> float:
        """Calculate semantic coherence across chunks"""
        if len(features_list) < 2:
            return 1.0
        
        coherence_scores = []
        
        for i in range(len(features_list) - 1):
            similarity = self._calculate_semantic_similarity(
                features_list[i],
                features_list[i + 1]
            )
            coherence_scores.append(similarity)
        
        if coherence_scores:
            return float(np.mean(coherence_scores))
        
        return 0.0