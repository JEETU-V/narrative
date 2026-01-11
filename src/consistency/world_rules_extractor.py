"""
Extracts and validates world rules from narrative text.
"""

import re
import json
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass
from collections import defaultdict
import spacy
from spacy.tokens import Doc, Span
import numpy as np
import networkx as nx

@dataclass
class WorldRule:
    """A rule governing the narrative world."""
    id: str
    description: str
    rule_type: str  # physical, social, magical, technological, etc.
    conditions: List[str]
    exceptions: List[str]
    certainty: float  # 0-1
    source_text: Optional[str] = None
    source_location: Optional[Tuple[int, int]] = None
    
    def __str__(self):
        return f"{self.rule_type.upper()}: {self.description}"

@dataclass
class RuleViolation:
    """A violation of a world rule."""
    rule_id: str
    violating_text: str
    location: Tuple[int, int]
    severity: str  # low, medium, high
    explanation: str
    suggested_fix: Optional[str] = None

class WorldRulesExtractor:
    """Extracts world rules from narrative text."""
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.nlp = spacy.load(spacy_model)
        self.rules: Dict[str, WorldRule] = {}
        self.rule_patterns = self._initialize_rule_patterns()
        self.categories = {
            'physical': ['gravity', 'physics', 'biology', 'chemistry', 'geography'],
            'social': ['customs', 'laws', 'traditions', 'hierarchy', 'etiquette'],
            'magical': ['spells', 'magic', 'supernatural', 'curses', 'enchantments'],
            'technological': ['technology', 'machines', 'computers', 'weapons', 'transport'],
            'temporal': ['time', 'ageing', 'history', 'prophecy', 'fate']
        }
    
    def _initialize_rule_patterns(self) -> Dict[str, List[re.Pattern]]:
        """Initialize regex patterns for rule extraction."""
        patterns = {
            'universal_law': [
                re.compile(r'(in|of) this (world|universe|realm),?\s*(.+?)\.', re.IGNORECASE),
                re.compile(r'the (law|rule) (?:of|is) (.+?)\.', re.IGNORECASE),
                re.compile(r'(?:always|never) (.+?)\.', re.IGNORECASE)
            ],
            'capability': [
                re.compile(r'(can|cannot|can\'t) (.+?)\.', re.IGNORECASE),
                re.compile(r'(?:is|are) (?:able|unable) to (.+?)\.', re.IGNORECASE),
                re.compile(r'have the (?:ability|power) to (.+?)\.', re.IGNORECASE)
            ],
            'limitation': [
                re.compile(r'(?:cannot|can\'t|unable to) (.+?)\.', re.IGNORECASE),
                re.compile(r'no (?:one|person|creature) can (.+?)\.', re.IGNORECASE),
                re.compile(r'it is impossible to (.+?)\.', re.IGNORECASE)
            ],
            'social_norm': [
                re.compile(r'it is (?:customary|traditional) to (.+?)\.', re.IGNORECASE),
                re.compile(r'(?:must|should) (.+?)\.', re.IGNORECASE),
                re.compile(r'it is (?:forbidden|prohibited) to (.+?)\.', re.IGNORECASE)
            ]
        }
        return patterns
    
    def extract_rules_from_text(self, text: str, 
                               doc_id: str = "document") -> List[WorldRule]:
        """
        Extract world rules from text.
        
        Args:
            text: Input text
            doc_id: Document identifier
        
        Returns:
            List of extracted rules
        """
        rules = []
        doc = self.nlp(text)
        
        # Split into sentences for processing
        sentences = list(doc.sents)
        
        for sent_idx, sent in enumerate(sentences):
            sent_text = sent.text
            sent_start = sent.start_char
            sent_end = sent.end_char
            
            # Check each pattern type
            for rule_type, patterns in self.rule_patterns.items():
                for pattern in patterns:
                    matches = list(pattern.finditer(sent_text))
                    
                    for match in matches:
                        # Extract rule content
                        if len(match.groups()) >= 1:
                            rule_content = match.group(1) if len(match.groups()) == 1 else match.group(2)
                            
                            # Classify rule
                            category = self._classify_rule(rule_content, rule_type)
                            
                            # Create rule
                            rule_id = f"{doc_id}_rule_{len(self.rules) + len(rules)}"
                            rule = WorldRule(
                                id=rule_id,
                                description=rule_content.strip(),
                                rule_type=category,
                                conditions=self._extract_conditions(rule_content),
                                exceptions=self._extract_exceptions(sent_text),
                                certainty=self._calculate_certainty(sent_text),
                                source_text=sent_text,
                                source_location=(sent_start + match.start(), 
                                               sent_start + match.end())
                            )
                            
                            rules.append(rule)
        
        # Add extracted rules to registry
        for rule in rules:
            self.rules[rule.id] = rule
        
        return rules
    
    def _classify_rule(self, rule_text: str, pattern_type: str) -> str:
        """Classify a rule into a category."""
        rule_lower = rule_text.lower()
        
        # Check each category
        for category, keywords in self.categories.items():
            if any(keyword in rule_lower for keyword in keywords):
                return category
        
        # Default based on pattern type
        type_mapping = {
            'universal_law': 'physical',
            'capability': 'physical',
            'limitation': 'physical',
            'social_norm': 'social'
        }
        
        return type_mapping.get(pattern_type, 'general')
    
    def _extract_conditions(self, rule_text: str) -> List[str]:
        """Extract conditions from rule text."""
        conditions = []
        doc = self.nlp(rule_text)
        
        # Look for conditional phrases
        conditional_markers = ['if', 'when', 'unless', 'provided that', 'as long as']
        
        for token in doc:
            if token.text.lower() in conditional_markers:
                # Extract the conditional clause
                subtree = [t.text for t in token.subtree]
                conditions.append(' '.join(subtree))
        
        # If no explicit conditions, check for implied ones
        if not conditions:
            # Look for modal verbs that might imply conditions
            modals = ['can', 'could', 'may', 'might', 'must', 'shall', 'should', 'will', 'would']
            for token in doc:
                if token.text.lower() in modals:
                    # The condition is implicit in the modal
                    conditions.append(f"implicit: {token.text}")
        
        return conditions
    
    def _extract_exceptions(self, sentence: str) -> List[str]:
        """Extract exceptions from sentence."""
        exceptions = []
        
        # Look for exception markers
        exception_patterns = [
            r'except (?:for|when) (.+?)\.',
            r'unless (.+?)\.',
            r'but not (.+?)\.',
            r'with the exception of (.+?)\.'
        ]
        
        for pattern in exception_patterns:
            matches = re.finditer(pattern, sentence, re.IGNORECASE)
            for match in matches:
                exceptions.append(match.group(1).strip())
        
        return exceptions
    
    def _calculate_certainty(self, sentence: str) -> float:
        """Calculate certainty score for a rule."""
        certainty = 0.7  # Base certainty
        
        # Adjust based on linguistic cues
        certainty_boosters = ['always', 'never', 'must', 'cannot', 'impossible']
        certainty_reducers = ['sometimes', 'usually', 'often', 'might', 'could', 'possibly']
        
        sentence_lower = sentence.lower()
        
        for booster in certainty_boosters:
            if booster in sentence_lower:
                certainty = min(1.0, certainty + 0.2)
        
        for reducer in certainty_reducers:
            if reducer in sentence_lower:
                certainty = max(0.3, certainty - 0.1)
        
        # Check for hedging
        hedging_phrases = ['it is said', 'they say', 'according to', 'apparently']
        for phrase in hedging_phrases:
            if phrase in sentence_lower:
                certainty = max(0.4, certainty - 0.3)
        
        return certainty
    
    def validate_text_against_rules(self, text: str) -> List[RuleViolation]:
        """
        Validate text against extracted world rules.
        
        Args:
            text: Text to validate
        
        Returns:
            List of rule violations
        """
        violations = []
        doc = self.nlp(text)
        
        # Check each rule
        for rule_id, rule in self.rules.items():
            rule_violations = self._check_rule_violation(rule, doc)
            violations.extend(rule_violations)
        
        # Check for internal consistency within the text
        internal_violations = self._check_internal_consistency(doc)
        violations.extend(internal_violations)
        
        return violations
    
    def _check_rule_violation(self, rule: WorldRule, 
                            doc: Doc) -> List[RuleViolation]:
        """Check for violations of a specific rule."""
        violations = []
        
        # Extract rule keywords for matching
        rule_keywords = self._extract_keywords(rule.description)
        
        # Check each sentence
        for sent in doc.sents:
            sent_text = sent.text.lower()
            sent_start = sent.start_char
            
            # Check if sentence contains rule keywords
            if any(keyword in sent_text for keyword in rule_keywords):
                # Check for potential violation
                is_violation, explanation = self._assess_violation(
                    rule, sent_text, rule_keywords
                )
                
                if is_violation:
                    violation = RuleViolation(
                        rule_id=rule.id,
                        violating_text=sent.text,
                        location=(sent_start, sent.end_char),
                        severity=self._determine_severity(rule, sent_text),
                        explanation=explanation,
                        suggested_fix=self._suggest_fix(rule, sent.text)
                    )
                    violations.append(violation)
        
        return violations
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text."""
        doc = self.nlp(text)
        
        # Get nouns and verbs as keywords
        keywords = []
        for token in doc:
            if token.pos_ in ['NOUN', 'VERB', 'ADJ'] and not token.is_stop:
                keywords.append(token.lemma_.lower())
        
        # Also include named entities
        for ent in doc.ents:
            keywords.append(ent.text.lower())
        
        return list(set(keywords))
    
    def _assess_violation(self, rule: WorldRule, 
                         sentence: str, 
                         rule_keywords: List[str]) -> Tuple[bool, str]:
        """Assess if a sentence violates a rule."""
        # This is a simplified implementation
        # In practice, you'd use more sophisticated NLP
        
        rule_lower = rule.description.lower()
        sentence_lower = sentence.lower()
        
        # Check for negation of rule
        if 'cannot' in rule_lower or 'never' in rule_lower:
            # Rule prohibits something
            prohibited_action = rule_lower.replace('cannot', '').replace('never', '').strip()
            if prohibited_action in sentence_lower:
                return True, f"Action '{prohibited_action}' is prohibited by rule"
        
        # Check for capability violation
        if 'can' in rule_lower and 'only' in rule_lower:
            # Rule limits capability
            pass
        
        return False, ""
    
    def _determine_severity(self, rule: WorldRule, sentence: str) -> str:
        """Determine severity of a rule violation."""
        # Base severity on rule type and certainty
        if rule.certainty > 0.8:
            base_severity = 'high'
        elif rule.certainty > 0.5:
            base_severity = 'medium'
        else:
            base_severity = 'low'
        
        # Adjust based on rule type
        if rule.rule_type in ['physical', 'magical']:
            # Physical/magical rules are usually more important
            if base_severity == 'low':
                return 'medium'
        
        return base_severity
    
    def _suggest_fix(self, rule: WorldRule, violating_sentence: str) -> str:
        """Suggest a fix for a rule violation."""
        # Simple suggestion based on rule type
        if 'cannot' in rule.description.lower():
            return f"Consider changing the action to something allowed by: {rule.description}"
        elif 'must' in rule.description.lower():
            return f"Ensure the action complies with: {rule.description}"
        else:
            return f"Review consistency with rule: {rule.description}"
    
    def _check_internal_consistency(self, doc: Doc) -> List[RuleViolation]:
        """Check for internal consistency within the text."""
        violations = []
        
        # Extract all stated facts/rules from the document
        stated_facts = self._extract_stated_facts(doc)
        
        # Check for contradictions among stated facts
        contradictions = self._find_contradictions(stated_facts)
        
        for fact1, fact2 in contradictions:
            violation = RuleViolation(
                rule_id="internal_consistency",
                violating_text=f"{fact1['text']} vs {fact2['text']}",
                location=(fact1['start'], fact2['end']),
                severity='medium',
                explanation=f"Contradiction between stated facts",
                suggested_fix="Reconcile the contradictory statements"
            )
            violations.append(violation)
        
        return violations
    
    def _extract_stated_facts(self, doc: Doc) -> List[Dict]:
        """Extract stated facts from document."""
        facts = []
        
        for sent in doc.sents:
            # Simple fact extraction (can be enhanced)
            if not sent.text.strip().endswith('?'):  # Not questions
                facts.append({
                    'text': sent.text,
                    'start': sent.start_char,
                    'end': sent.end_char,
                    'entities': [ent.text for ent in sent.ents]
                })
        
        return facts
    
    def _find_contradictions(self, facts: List[Dict]) -> List[Tuple[Dict, Dict]]:
        """Find contradictions among facts."""
        contradictions = []
        
        # Simple contradiction detection (can be enhanced with NLP)
        for i, fact1 in enumerate(facts):
            for j, fact2 in enumerate(facts[i+1:], i+1):
                if self._are_contradictory(fact1['text'], fact2['text']):
                    contradictions.append((fact1, fact2))
        
        return contradictions
    
    def _are_contradictory(self, text1: str, text2: str) -> bool:
        """Check if two texts are contradictory."""
        # Simple keyword-based contradiction detection
        text1_lower = text1.lower()
        text2_lower = text2.lower()
        
        # Check for explicit contradictions
        contradiction_pairs = [
            ('is', 'is not'), ('are', 'are not'), ('can', 'cannot'),
            ('always', 'sometimes'), ('never', 'sometimes'),
            ('all', 'some'), ('none', 'some')
        ]
        
        for positive, negative in contradiction_pairs:
            if positive in text1_lower and negative in text2_lower:
                # Check if they're about the same subject
                if self._same_subject(text1, text2):
                    return True
        
        return False
    
    def _same_subject(self, text1: str, text2: str) -> bool:
        """Check if two texts have the same subject."""
        doc1 = self.nlp(text1)
        doc2 = self.nlp(text2)
        
        # Extract main nouns/entities
        subjects1 = [token.text for token in doc1 if token.dep_ == 'nsubj']
        subjects2 = [token.text for token in doc2 if token.dep_ == 'nsubj']
        
        # Also consider named entities
        entities1 = [ent.text for ent in doc1.ents]
        entities2 = [ent.text for ent in doc2.ents]
        
        all_subjects1 = set(subjects1 + entities1)
        all_subjects2 = set(subjects2 + entities2)
        
        # Check for overlap
        return len(all_subjects1.intersection(all_subjects2)) > 0
    
    def export_rules(self, format: str = 'json') -> Dict:
        """Export all rules in specified format."""
        rules_data = {
            'metadata': {
                'total_rules': len(self.rules),
                'categories': {cat: 0 for cat in self.categories.keys()},
                'generated_at': datetime.now().isoformat()
            },
            'rules': []
        }
        
        # Count rules by category
        for rule in self.rules.values():
            rules_data['metadata']['categories'][rule.rule_type] = \
                rules_data['metadata']['categories'].get(rule.rule_type, 0) + 1
        
        # Export rule details
        for rule in self.rules.values():
            rule_data = {
                'id': rule.id,
                'description': rule.description,
                'type': rule.rule_type,
                'conditions': rule.conditions,
                'exceptions': rule.exceptions,
                'certainty': rule.certainty,
                'source': {
                    'text': rule.source_text,
                    'location': rule.source_location
                }
            }
            rules_data['rules'].append(rule_data)
        
        return rules_data
    
    def visualize_rule_network(self) -> nx.Graph:
        """Create a network visualization of rules and their relationships."""
        G = nx.Graph()
        
        # Add rules as nodes
        for rule_id, rule in self.rules.items():
            G.add_node(rule_id, 
                      type=rule.rule_type,
                      description=rule.description[:50] + "...",
                      certainty=rule.certainty)
        
        # Add edges based on shared concepts
        for rule1_id, rule1 in self.rules.items():
            for rule2_id, rule2 in self.rules.items():
                if rule1_id >= rule2_id:
                    continue
                
                # Calculate similarity
                similarity = self._calculate_rule_similarity(rule1, rule2)
                
                if similarity > 0.3:  # Threshold
                    G.add_edge(rule1_id, rule2_id, weight=similarity)
        
        return G
    
    def _calculate_rule_similarity(self, rule1: WorldRule, 
                                 rule2: WorldRule) -> float:
        """Calculate similarity between two rules."""
        # Extract keywords
        keywords1 = set(self._extract_keywords(rule1.description))
        keywords2 = set(self._extract_keywords(rule2.description))
        
        # Jaccard similarity
        if not keywords1 or not keywords2:
            return 0.0
        
        intersection = len(keywords1.intersection(keywords2))
        union = len(keywords1.union(keywords2))
        
        return intersection / union if union > 0 else 0.0