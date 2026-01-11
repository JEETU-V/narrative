"""
Dialogue consistency analysis for narrative coherence.
"""

import re
import numpy as np
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass
from collections import defaultdict, Counter
import spacy
from spacy.tokens import Doc, Span
import torch
import torch.nn as nn

@dataclass
class Character:
    """Character representation for dialogue analysis."""
    name: str
    aliases: List[str]
    gender: Optional[str] = None
    traits: List[str] = None
    relationships: Dict[str, str] = None  # character_name: relationship_type
    
    def __post_init__(self):
        if self.traits is None:
            self.traits = []
        if self.relationships is None:
            self.relationships = {}

@dataclass 
class DialogueTurn:
    """A single dialogue turn."""
    speaker: str
    text: str
    turn_index: int
    context: Optional[str] = None
    metadata: Optional[Dict] = None

class DialogueAnalyzer:
    """Analyzes dialogue for consistency and coherence."""
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.nlp = spacy.load(spacy_model)
        self.characters: Dict[str, Character] = {}
        self.dialogue_history: List[DialogueTurn] = []
        
        # Rules for dialogue analysis
        self.consistency_rules = {
            'character_voice': True,
            'relationship_consistency': True,
            'topic_coherence': True,
            'turn_taking': True,
            'knowledge_consistency': True
        }
        
        # Load pretrained models for specific checks
        self._load_models()
    
    def _load_models(self):
        """Load necessary models for analysis."""
        try:
            # Sentence transformer for semantic similarity
            from sentence_transformers import SentenceTransformer
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        except ImportError:
            self.sentence_model = None
        
        # Character voice model (placeholder)
        self.voice_embeddings = {}
    
    def add_character(self, character: Character):
        """Add a character to the analyzer."""
        self.characters[character.name] = character
        for alias in character.aliases:
            self.characters[alias] = character
    
    def analyze_dialogue(self, dialogue: List[DialogueTurn]) -> Dict[str, Any]:
        """
        Analyze a dialogue for consistency issues.
        
        Args:
            dialogue: List of dialogue turns
        
        Returns:
            Analysis results with issues and scores
        """
        self.dialogue_history.extend(dialogue)
        
        analysis = {
            'issues': [],
            'scores': {},
            'warnings': [],
            'character_consistency': {},
            'topic_coherence': {}
        }
        
        # Perform various analyses
        if self.consistency_rules['character_voice']:
            voice_analysis = self._analyze_character_voice(dialogue)
            analysis['character_consistency'].update(voice_analysis)
        
        if self.consistency_rules['relationship_consistency']:
            relationship_issues = self._check_relationship_consistency(dialogue)
            analysis['issues'].extend(relationship_issues)
        
        if self.consistency_rules['topic_coherence']:
            coherence_scores = self._analyze_topic_coherence(dialogue)
            analysis['topic_coherence'].update(coherence_scores)
        
        if self.consistency_rules['turn_taking']:
            turn_issues = self._analyze_turn_taking(dialogue)
            analysis['issues'].extend(turn_issues)
        
        if self.consistency_rules['knowledge_consistency']:
            knowledge_issues = self._check_knowledge_consistency(dialogue)
            analysis['issues'].extend(knowledge_issues)
        
        # Calculate overall consistency score
        analysis['scores']['overall_consistency'] = self._calculate_overall_score(analysis)
        
        return analysis
    
    def _analyze_character_voice(self, dialogue: List[DialogueTurn]) -> Dict[str, float]:
        """Analyze consistency of character voice and speaking style."""
        character_dialogues = defaultdict(list)
        
        # Group dialogues by character
        for turn in dialogue:
            if turn.speaker in self.characters:
                character_dialogues[turn.speaker].append(turn.text)
        
        voice_consistency = {}
        
        for character_name, dialogues in character_dialogues.items():
            if len(dialogues) < 2:
                continue
            
            # Extract linguistic features
            features = self._extract_linguistic_features(dialogues)
            
            # Calculate consistency metrics
            consistency_score = self._calculate_voice_consistency(features)
            voice_consistency[character_name] = consistency_score
        
        return voice_consistency
    
    def _extract_linguistic_features(self, dialogues: List[str]) -> Dict[str, List[float]]:
        """Extract linguistic features from dialogues."""
        features = {
            'sentence_length': [],
            'vocabulary_complexity': [],
            'formality_score': [],
            'emotional_tone': [],
            'question_ratio': []
        }
        
        for dialogue in dialogues:
            doc = self.nlp(dialogue)
            
            # Sentence length
            if doc.has_annotation("SENT_START"):
                sentences = list(doc.sents)
                avg_sentence_length = sum(len(sent) for sent in sentences) / len(sentences)
                features['sentence_length'].append(avg_sentence_length)
            
            # Vocabulary complexity (type-token ratio)
            tokens = [token.text.lower() for token in doc if not token.is_punct and not token.is_space]
            if tokens:
                ttr = len(set(tokens)) / len(tokens)
                features['vocabulary_complexity'].append(ttr)
            
            # Formality score (simplified)
            formal_words = ['shall', 'must', 'ought', 'therefore', 'however', 'furthermore']
            informal_words = ['gonna', 'wanna', 'yeah', 'uh', 'like', 'you know']
            
            formal_count = sum(1 for token in doc if token.text.lower() in formal_words)
            informal_count = sum(1 for token in doc if token.text.lower() in informal_words)
            
            total_words = len([token for token in doc if not token.is_punct])
            if total_words > 0:
                formality = (formal_count - informal_count) / total_words
                features['formality_score'].append(formality)
            
            # Question ratio
            question_count = sum(1 for sent in doc.sents if sent.text.strip().endswith('?'))
            if len(list(doc.sents)) > 0:
                features['question_ratio'].append(question_count / len(list(doc.sents)))
        
        return features
    
    def _calculate_voice_consistency(self, features: Dict[str, List[float]]) -> float:
        """Calculate consistency score for voice features."""
        if not features:
            return 1.0
        
        consistency_scores = []
        
        for feature_name, values in features.items():
            if len(values) < 2:
                continue
            
            # Calculate coefficient of variation (lower is more consistent)
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            if mean_val != 0:
                cv = std_val / mean_val
                # Convert to consistency score (0-1, higher is more consistent)
                consistency = 1.0 / (1.0 + cv)
                consistency_scores.append(consistency)
        
        return np.mean(consistency_scores) if consistency_scores else 1.0
    
    def _check_relationship_consistency(self, dialogue: List[DialogueTurn]) -> List[Dict]:
        """Check consistency in character relationships."""
        issues = []
        
        for i, turn in enumerate(dialogue):
            if turn.speaker not in self.characters:
                continue
            
            speaker_char = self.characters[turn.speaker]
            doc = self.nlp(turn.text)
            
            # Extract mentioned characters
            mentioned_chars = []
            for token in doc:
                if token.text in self.characters:
                    mentioned_chars.append(token.text)
            
            # Check relationship consistency
            for mentioned_char in mentioned_chars:
                if mentioned_char in speaker_char.relationships:
                    expected_relation = speaker_char.relationships[mentioned_char]
                    
                    # Check if dialogue reflects this relationship
                    relation_keywords = self._get_relation_keywords(expected_relation)
                    has_relation_words = any(keyword in turn.text.lower() 
                                           for keyword in relation_keywords)
                    
                    if not has_relation_words:
                        issues.append({
                            'type': 'relationship_inconsistency',
                            'speaker': turn.speaker,
                            'mentioned': mentioned_char,
                            'expected_relation': expected_relation,
                            'turn_index': turn.turn_index,
                            'severity': 'medium'
                        })
        
        return issues
    
    def _get_relation_keywords(self, relation_type: str) -> List[str]:
        """Get keywords associated with relationship types."""
        relation_keywords = {
            'friend': ['friend', 'buddy', 'pal', 'mate', 'close'],
            'enemy': ['enemy', 'rival', 'foe', 'hate', 'against'],
            'family': ['father', 'mother', 'brother', 'sister', 'family'],
            'romantic': ['love', 'darling', 'sweetheart', 'romance', 'kiss'],
            'superior': ['boss', 'superior', 'commander', 'leader', 'sir'],
            'subordinate': ['subordinate', 'assistant', 'junior', 'employee']
        }
        return relation_keywords.get(relation_type, [])
    
    def _analyze_topic_coherence(self, dialogue: List[DialogueTurn]) -> Dict[str, float]:
        """Analyze topic coherence across dialogue turns."""
        if len(dialogue) < 2:
            return {'topic_coherence': 1.0}
        
        # Extract topics or key phrases from each turn
        topics = []
        for turn in dialogue:
            topic = self._extract_topic(turn.text)
            topics.append(topic)
        
        # Calculate semantic similarity between consecutive turns
        similarities = []
        if self.sentence_model:
            embeddings = self.sentence_model.encode([t['main_topic'] for t in topics])
            
            for i in range(len(embeddings) - 1):
                sim = np.dot(embeddings[i], embeddings[i + 1]) / (
                    np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1])
                )
                similarities.append(sim)
        
        coherence_score = np.mean(similarities) if similarities else 1.0
        
        return {
            'topic_coherence': float(coherence_score),
            'topic_transitions': similarities
        }
    
    def _extract_topic(self, text: str) -> Dict[str, Any]:
        """Extract main topic from text."""
        doc = self.nlp(text)
        
        # Simple topic extraction using nouns and named entities
        nouns = [token.text for token in doc if token.pos_ == 'NOUN']
        entities = [ent.text for ent in doc.ents if ent.label_ in ['PERSON', 'ORG', 'GPE', 'EVENT']]
        
        # Combine and find most frequent
        all_terms = nouns + entities
        if all_terms:
            term_counts = Counter(all_terms)
            main_topic = term_counts.most_common(1)[0][0]
        else:
            main_topic = "general"
        
        return {
            'main_topic': main_topic,
            'all_topics': list(set(all_terms)),
            'sentence_count': len(list(doc.sents))
        }
    
    def _analyze_turn_taking(self, dialogue: List[DialogueTurn]) -> List[Dict]:
        """Analyze turn-taking patterns for naturalness."""
        issues = []
        
        if len(dialogue) < 3:
            return issues
        
        # Check for unnatural patterns
        for i in range(1, len(dialogue) - 1):
            current = dialogue[i]
            previous = dialogue[i - 1]
            
            # Check if same speaker talks too much consecutively
            if current.speaker == previous.speaker:
                # Look ahead to see how many consecutive turns
                consecutive_count = 1
                for j in range(i + 1, len(dialogue)):
                    if dialogue[j].speaker == current.speaker:
                        consecutive_count += 1
                    else:
                        break
                
                if consecutive_count > 3:  # Threshold for monologue detection
                    issues.append({
                        'type': 'extended_monologue',
                        'speaker': current.speaker,
                        'consecutive_turns': consecutive_count,
                        'start_index': i - 1,
                        'severity': 'low'
                    })
            
            # Check for unanswered questions
            if previous.text.strip().endswith('?'):
                # Simple check if current turn answers the question
                if not self._is_likely_answer(current.text, previous.text):
                    issues.append({
                        'type': 'unanswered_question',
                        'questioner': previous.speaker,
                        'responder': current.speaker,
                        'question_index': i - 1,
                        'response_index': i,
                        'severity': 'medium'
                    })
        
        return issues
    
    def _is_likely_answer(self, response: str, question: str) -> bool:
        """Check if response is likely an answer to the question."""
        response_lower = response.lower()
        question_lower = question.lower()
        
        # Keywords that indicate an answer
        answer_indicators = ['yes', 'no', 'maybe', 'perhaps', 'i think', 'probably',
                            'certainly', 'absolutely', 'definitely', 'of course']
        
        # Check for answer indicators
        if any(indicator in response_lower for indicator in answer_indicators):
            return True
        
        # Check if response contains words from question
        question_words = set(question_lower.split())
        response_words = set(response_lower.split())
        
        overlap = len(question_words.intersection(response_words))
        if overlap > 2:  # Threshold
            return True
        
        return False
    
    def _check_knowledge_consistency(self, dialogue: List[DialogueTurn]) -> List[Dict]:
        """Check for knowledge inconsistencies in dialogue."""
        issues = []
        character_knowledge = defaultdict(set)
        
        for turn in dialogue:
            if turn.speaker not in self.characters:
                continue
            
            # Extract facts from dialogue
            facts = self._extract_facts(turn.text)
            
            # Check for contradictions with previously established knowledge
            for fact in facts:
                if fact in character_knowledge[turn.speaker]:
                    # Character repeats known fact - not necessarily an issue
                    pass
                else:
                    # Check if fact contradicts other characters' knowledge
                    for other_char, other_facts in character_knowledge.items():
                        if other_char != turn.speaker:
                            contradictory = self._check_fact_contradiction(fact, other_facts)
                            if contradictory:
                                issues.append({
                                    'type': 'knowledge_contradiction',
                                    'speaker': turn.speaker,
                                    'contradicts': other_char,
                                    'fact': fact,
                                    'turn_index': turn.turn_index,
                                    'severity': 'high'
                                })
            
            # Update character knowledge
            character_knowledge[turn.speaker].update(facts)
        
        return issues
    
    def _extract_facts(self, text: str) -> Set[str]:
        """Extract factual statements from text."""
        doc = self.nlp(text)
        facts = set()
        
        # Extract simple factual patterns
        for sent in doc.sents:
            # Look for declarative sentences
            if not sent.text.strip().endswith('?'):
                # Extract subject-verb-object patterns
                for token in sent:
                    if token.dep_ in ['nsubj', 'nsubjpass'] and token.head.pos_ == 'VERB':
                        # Simple fact representation
                        fact = f"{token.text} {token.head.lemma_}"
                        facts.add(fact.lower())
        
        return facts
    
    def _check_fact_contradiction(self, fact1: str, facts2: Set[str]) -> bool:
        """Check if two facts contradict each other."""
        # Simple contradiction detection
        negation_words = ['not', "n't", 'never', 'no', 'none']
        
        fact1_words = set(fact1.split())
        
        for fact2 in facts2:
            fact2_words = set(fact2.split())
            
            # Check for direct negation
            common_words = fact1_words.intersection(fact2_words)
            if len(common_words) >= 2:  # At least subject and verb in common
                # Check if one contains negation and the other doesn't
                has_negation1 = any(word in negation_words for word in fact1_words)
                has_negation2 = any(word in negation_words for word in fact2_words)
                
                if has_negation1 != has_negation2:
                    return True
        
        return False
    
    def _calculate_overall_score(self, analysis: Dict) -> float:
        """Calculate overall consistency score."""
        scores = []
        
        # Character consistency scores
        for score in analysis['character_consistency'].values():
            if isinstance(score, (int, float)):
                scores.append(score)
        
        # Topic coherence
        if 'topic_coherence' in analysis.get('topic_coherence', {}):
            scores.append(analysis['topic_coherence']['topic_coherence'])
        
        # Penalize for issues
        issue_penalty = 0
        for issue in analysis['issues']:
            severity = issue.get('severity', 'low')
            if severity == 'high':
                issue_penalty += 0.2
            elif severity == 'medium':
                issue_penalty += 0.1
            else:
                issue_penalty += 0.05
        
        # Calculate weighted average
        if scores:
            base_score = np.mean(scores)
            final_score = max(0, min(1, base_score - issue_penalty))
        else:
            final_score = 1.0 - min(0.5, issue_penalty)  # Cap penalty at 0.5
        
        return final_score
    
    def generate_feedback(self, analysis: Dict) -> str:
        """Generate human-readable feedback from analysis."""
        feedback_parts = []
        
        # Overall score
        overall_score = analysis['scores'].get('overall_consistency', 1.0)
        if overall_score >= 0.8:
            feedback_parts.append("Dialogue consistency is good.")
        elif overall_score >= 0.6:
            feedback_parts.append("Dialogue consistency is acceptable with some issues.")
        else:
            feedback_parts.append("Dialogue consistency needs improvement.")
        
        # Character voice feedback
        for char_name, score in analysis.get('character_consistency', {}).items():
            if score < 0.7:
                feedback_parts.append(f"Character '{char_name}' shows inconsistent speaking style.")
        
        # Specific issues
        high_priority = [i for i in analysis['issues'] if i.get('severity') == 'high']
        medium_priority = [i for i in analysis['issues'] if i.get('severity') == 'medium']
        
        if high_priority:
            feedback_parts.append(f"Found {len(high_priority)} high-priority consistency issues.")
        
        if medium_priority:
            feedback_parts.append(f"Found {len(medium_priority)} medium-priority issues.")
        
        # Topic coherence
        topic_score = analysis.get('topic_coherence', {}).get('topic_coherence', 1.0)
        if topic_score < 0.6:
            feedback_parts.append("Topic transitions could be smoother.")
        
        return "\n".join(feedback_parts)