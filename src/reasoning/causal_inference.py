"""Causal inference engine for narrative reasoning"""
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Set
import logging
from dataclasses import dataclass, field
from collections import defaultdict, deque
import networkx as nx
from enum import Enum

from config.paths import paths
from config.settings import config
from config.constants import ContradictionType

logger = logging.getLogger(__name__)

class CausalRelationType(Enum):
    CAUSES = "causes"
    PREVENTS = "prevents"
    ENABLES = "enables"
    INHIBITS = "inhibits"
    CORRELATES = "correlates"
    TEMPORAL = "temporal"
    LOGICAL = "logical"

class CausalStrength(Enum):
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    SPECULATIVE = "speculative"

@dataclass
class CausalEvent:
    """Causal event representation"""
    event_id: str
    description: str
    event_type: str
    timestamp: Optional[float] = None
    location: Optional[str] = None
    actors: List[str] = field(default_factory=list)
    objects: List[str] = field(default_factory=list)
    preconditions: List[str] = field(default_factory=list)
    effects: List[str] = field(default_factory=list)
    confidence: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class CausalRelation:
    """Causal relation between events"""
    relation_id: str
    source_event_id: str
    target_event_id: str
    relation_type: CausalRelationType
    strength: CausalStrength
    confidence: float
    evidence: List[Dict[str, Any]]
    conditions: List[str] = field(default_factory=list)
    exceptions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class CausalChain:
    """Chain of causal events"""
    chain_id: str
    events: List[CausalEvent]
    relations: List[CausalRelation]
    chain_strength: float
    completeness: float
    alternative_chains: List[List[str]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

class BayesianCausalInference:
    """Bayesian causal inference engine for narrative reasoning"""
    
    def __init__(self, config):
        self.config = config
        
        # Causal graph
        self.causal_graph = nx.DiGraph()
        
        # Event storage
        self.events: Dict[str, CausalEvent] = {}
        
        # Relation storage
        self.relations: Dict[str, CausalRelation] = {}
        
        # Evidence storage
        self.evidence: List[Dict[str, Any]] = []
        
        # Counterfactual reasoning cache
        self.counterfactual_cache = {}
        
        # Causal patterns
        self.causal_patterns = self._compile_causal_patterns()
        
        # Bayesian network parameters
        self.prior_probabilities = defaultdict(float)
        self.conditional_probabilities = defaultdict(dict)
        
        logger.info("BayesianCausalInference initialized")
    
    def _compile_causal_patterns(self) -> Dict[str, List[Tuple[str, CausalRelationType]]]:
        """Compile patterns for causal relation extraction"""
        patterns = {
            # Direct causation
            "direct_causation": [
                (r'(\w+) causes (\w+)', CausalRelationType.CAUSES),
                (r'(\w+) leads to (\w+)', CausalRelationType.CAUSES),
                (r'(\w+) results in (\w+)', CausalRelationType.CAUSES),
                (r'(\w+) makes (\w+) happen', CausalRelationType.CAUSES),
                (r'due to (\w+), (\w+)', CausalRelationType.CAUSES),
                (r'because of (\w+), (\w+)', CausalRelationType.CAUSES),
            ],
            
            # Prevention
            "prevention": [
                (r'(\w+) prevents (\w+)', CausalRelationType.PREVENTS),
                (r'(\w+) stops (\w+)', CausalRelationType.PREVENTS),
                (r'(\w+) blocks (\w+)', CausalRelationType.PREVENTS),
                (r'(\w+) inhibits (\w+)', CausalRelationType.INHIBITS),
            ],
            
            # Enablement
            "enablement": [
                (r'(\w+) enables (\w+)', CausalRelationType.ENABLES),
                (r'(\w+) allows (\w+)', CausalRelationType.ENABLES),
                (r'(\w+) makes possible (\w+)', CausalRelationType.ENABLES),
                (r'(\w+) permits (\w+)', CausalRelationType.ENABLES),
            ],
            
            # Temporal sequence (potential causation)
            "temporal": [
                (r'(\w+) then (\w+)', CausalRelationType.TEMPORAL),
                (r'(\w+) after (\w+)', CausalRelationType.TEMPORAL),
                (r'(\w+) before (\w+)', CausalRelationType.TEMPORAL),
                (r'(\w+) followed by (\w+)', CausalRelationType.TEMPORAL),
            ],
            
            # Logical implication
            "logical": [
                (r'(\w+) implies (\w+)', CausalRelationType.LOGICAL),
                (r'(\w+) entails (\w+)', CausalRelationType.LOGICAL),
                (r'if (\w+) then (\w+)', CausalRelationType.LOGICAL),
                (r'(\w+) means (\w+)', CausalRelationType.LOGICAL),
            ],
            
            # Correlation
            "correlation": [
                (r'(\w+) is associated with (\w+)', CausalRelationType.CORRELATES),
                (r'(\w+) correlates with (\w+)', CausalRelationType.CORRELATES),
                (r'(\w+) and (\w+) occur together', CausalRelationType.CORRELATES),
                (r'when (\w+), (\w+)', CausalRelationType.CORRELATES),
            ]
        }
        
        return patterns
    
    async def infer_async(self,
                         evidence: List[Dict[str, Any]],
                         backstory: str,
                         character_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform causal inference asynchronously
        
        Args:
            evidence: Retrieved evidence
            backstory: Backstory text
            character_analysis: Character analysis results
            
        Returns:
            Causal inference results
        """
        logger.info("Starting causal inference...")
        
        # Extract events from evidence and backstory
        events = await self._extract_events(evidence, backstory, character_analysis)
        
        # Extract causal relations
        relations = await self._extract_causal_relations(events, evidence, backstory)
        
        # Build causal graph
        self._build_causal_graph(events, relations)
        
        # Find causal chains
        causal_chains = await self._find_causal_chains(events, relations, backstory)
        
        # Check for causal contradictions
        contradictions = await self._find_causal_contradictions(relations, events)
        
        # Perform counterfactual reasoning
        counterfactuals = await self._perform_counterfactual_reasoning(events, relations)
        
        # Calculate causal consistency
        consistency_metrics = self._calculate_causal_consistency(contradictions, relations)
        
        # Update Bayesian network
        self._update_bayesian_network(events, relations)
        
        result = {
            "events_extracted": len(events),
            "causal_relations_found": len(relations),
            "causal_chains_found": len(causal_chains),
            "causal_contradictions": len(contradictions),
            "causal_chains": self._summarize_causal_chains(causal_chains),
            "contradictions": contradictions[:10],  # Top 10 contradictions
            "counterfactual_insights": counterfactuals[:5],  # Top 5 counterfactuals
            "consistency_metrics": consistency_metrics,
            "causal_graph_stats": self._get_causal_graph_stats(),
            "key_causal_relationships": self._get_key_causal_relationships(relations)
        }
        
        logger.info(f"Causal inference complete: {len(relations)} relations, {len(contradictions)} contradictions")
        return result
    
    async def _extract_events(self,
                            evidence: List[Dict[str, Any]],
                            backstory: str,
                            character_analysis: Dict[str, Any]) -> List[CausalEvent]:
        """Extract causal events from evidence and backstory"""
        events = []
        
        # Extract events from backstory
        backstory_events = await self._extract_events_from_text(backstory, "backstory")
        events.extend(backstory_events)
        
        # Extract events from evidence
        for i, ev in enumerate(evidence):
            if hasattr(ev, 'text'):
                text = ev.text
            elif isinstance(ev, dict) and 'text' in ev:
                text = ev['text']
            else:
                continue
            
            evidence_events = await self._extract_events_from_text(
                text, 
                f"evidence_{i}",
                metadata={
                    "chunk_id": ev.chunk_id if hasattr(ev, 'chunk_id') else f"evidence_{i}",
                    "position": ev.position if hasattr(ev, 'position') else (0, 0)
                }
            )
            events.extend(evidence_events)
        
        # Extract character-based events
        character_events = await self._extract_character_events(character_analysis)
        events.extend(character_events)
        
        # Deduplicate events
        unique_events = self._deduplicate_events(events)
        
        logger.info(f"Extracted {len(unique_events)} unique causal events")
        return unique_events
    
    async def _extract_events_from_text(self, 
                                       text: str, 
                                       source: str,
                                       metadata: Optional[Dict[str, Any]] = None) -> List[CausalEvent]:
        """Extract events from text"""
        events = []
        
        if not text.strip():
            return events
        
        # Split into sentences
        import re
        sentences = re.split(r'[.!?]+', text)
        
        for i, sentence in enumerate(sentences):
            if not sentence.strip():
                continue
            
            sentence = sentence.strip()
            
            # Check for event indicators
            event_indicators = [
                # Action verbs
                r'\b(run|jump|fight|attack|defend|escape|chase)\b',
                # Communication verbs
                r'\b(say|speak|tell|ask|reply|shout|whisper)\b',
                # Cognitive verbs
                r'\b(think|know|believe|understand|realize|decide)\b',
                # Change verbs
                r'\b(become|change|transform|grow|develop|improve)\b',
                # Creation/destruction verbs
                r'\b(create|build|make|destroy|break|ruin)\b',
                # Movement verbs
                r'\b(go|come|leave|arrive|enter|exit)\b',
                # Interaction verbs
                r'\b(meet|see|find|lose|give|take|receive)\b',
            ]
            
            has_event = False
            for pattern in event_indicators:
                if re.search(pattern, sentence, re.IGNORECASE):
                    has_event = True
                    break
            
            if has_event:
                event_id = f"{source}_event_{i}_{hash(sentence) % 10000}"
                
                # Extract event components
                event_type = self._determine_event_type(sentence)
                actors = self._extract_actors(sentence)
                objects = self._extract_objects(sentence)
                preconditions = self._extract_preconditions(sentence)
                effects = self._extract_effects(sentence)
                
                event = CausalEvent(
                    event_id=event_id,
                    description=sentence,
                    event_type=event_type,
                    actors=actors,
                    objects=objects,
                    preconditions=preconditions,
                    effects=effects,
                    confidence=self._calculate_event_confidence(sentence),
                    metadata={
                        "source": source,
                        "sentence_index": i,
                        "sentence_length": len(sentence),
                        **(metadata or {})
                    }
                )
                
                events.append(event)
        
        return events
    
    def _determine_event_type(self, sentence: str) -> str:
        """Determine type of event"""
        sentence_lower = sentence.lower()
        
        # Action events
        if any(word in sentence_lower for word in ['run', 'jump', 'fight', 'attack', 'defend']):
            return "action"
        # Communication events
        elif any(word in sentence_lower for word in ['say', 'speak', 'tell', 'ask', 'reply']):
            return "communication"
        # Cognitive events
        elif any(word in sentence_lower for word in ['think', 'know', 'believe', 'understand', 'realize']):
            return "cognitive"
        # Change events
        elif any(word in sentence_lower for word in ['become', 'change', 'transform', 'grow', 'develop']):
            return "change"
        # Creation events
        elif any(word in sentence_lower for word in ['create', 'build', 'make']):
            return "creation"
        # Destruction events
        elif any(word in sentence_lower for word in ['destroy', 'break', 'ruin', 'kill']):
            return "destruction"
        # Movement events
        elif any(word in sentence_lower for word in ['go', 'come', 'leave', 'arrive', 'enter']):
            return "movement"
        # Interaction events
        elif any(word in sentence_lower for word in ['meet', 'see', 'find', 'lose', 'give', 'take']):
            return "interaction"
        else:
            return "general"
    
    def _extract_actors(self, sentence: str) -> List[str]:
        """Extract actors from sentence"""
        actors = []
        
        # Simple extraction - in production, use NER
        import re
        
        # Look for nouns before verbs
        words = sentence.split()
        for i, word in enumerate(words):
            if i > 0 and words[i-1].lower() in ['the', 'a', 'an']:
                actors.append(word)
            elif word[0].isupper() and i < len(words) - 1 and words[i+1].lower() in ['said', 'asked', 'replied']:
                actors.append(word)
        
        return actors[:3]  # Limit to top 3
    
    def _extract_objects(self, sentence: str) -> List[str]:
        """Extract objects from sentence"""
        objects = []
        
        # Simple extraction
        import re
        
        # Look for nouns after verbs
        words = sentence.split()
        for i, word in enumerate(words):
            if i > 0 and words[i-1].lower() in ['took', 'grabbed', 'picked', 'found', 'lost']:
                objects.append(word)
        
        return objects[:3]
    
    def _extract_preconditions(self, sentence: str) -> List[str]:
        """Extract preconditions from sentence"""
        preconditions = []
        
        # Look for conditional phrases
        import re
        
        conditional_patterns = [
            r'if (\w+)',
            r'when (\w+)',
            r'provided that (\w+)',
            r'assuming (\w+)',
            r'given that (\w+)',
        ]
        
        for pattern in conditional_patterns:
            matches = re.findall(pattern, sentence, re.IGNORECASE)
            preconditions.extend(matches)
        
        return preconditions
    
    def _extract_effects(self, sentence: str) -> List[str]:
        """Extract effects from sentence"""
        effects = []
        
        # Look for result phrases
        import re
        
        effect_patterns = [
            r'so (\w+)',
            r'therefore (\w+)',
            r'as a result (\w+)',
            r'consequently (\w+)',
            r'thus (\w+)',
        ]
        
        for pattern in effect_patterns:
            matches = re.findall(pattern, sentence, re.IGNORECASE)
            effects.extend(matches)
        
        return effects
    
    def _calculate_event_confidence(self, sentence: str) -> float:
        """Calculate confidence in event extraction"""
        confidence = 0.5
        
        # More specific sentences have higher confidence
        sentence_length = len(sentence.split())
        if sentence_length > 10:
            confidence += 0.2
        elif sentence_length > 5:
            confidence += 0.1
        
        # Sentences with clear actors and actions have higher confidence
        import re
        
        has_actor = re.search(r'\b[A-Z][a-z]+\b', sentence) is not None
        has_action = re.search(r'\b(run|jump|fight|say|think|become|create|go|meet)\b', sentence, re.IGNORECASE) is not None
        
        if has_actor and has_action:
            confidence += 0.3
        
        return min(max(confidence, 0.1), 1.0)
    
    async def _extract_character_events(self, character_analysis: Dict[str, Any]) -> List[CausalEvent]:
        """Extract events from character analysis"""
        events = []
        
        if not character_analysis or 'characters' not in character_analysis:
            return events
        
        for character in character_analysis['characters']:
            # Extract character actions and decisions
            if hasattr(character, 'mentions'):
                for mention in character.mentions:
                    if hasattr(mention, 'context'):
                        context = mention.context
                        
                        # Check if context contains an event
                        event_indicators = ['said', 'did', 'went', 'thought', 'decided']
                        if any(indicator in context.lower() for indicator in event_indicators):
                            event_id = f"character_{character.id}_event_{hash(context) % 10000}"
                            
                            event = CausalEvent(
                                event_id=event_id,
                                description=context,
                                event_type="character_action",
                                actors=[character.canonical_name if hasattr(character, 'canonical_name') else str(character)],
                                confidence=0.6,
                                metadata={
                                    "character_id": character.id,
                                    "mention_context": context
                                }
                            )
                            
                            events.append(event)
        
        return events
    
    def _deduplicate_events(self, events: List[CausalEvent]) -> List[CausalEvent]:
        """Deduplicate similar events"""
        unique_events = []
        seen_descriptions = set()
        
        for event in events:
            # Normalize description for comparison
            normalized_desc = event.description.lower().strip()
            
            if normalized_desc not in seen_descriptions:
                seen_descriptions.add(normalized_desc)
                unique_events.append(event)
            else:
                # Merge with existing event
                for existing_event in unique_events:
                    if existing_event.description.lower().strip() == normalized_desc:
                        # Update confidence
                        existing_event.confidence = max(existing_event.confidence, event.confidence)
                        
                        # Merge actors and objects
                        existing_event.actors.extend(
                            [a for a in event.actors if a not in existing_event.actors]
                        )
                        existing_event.objects.extend(
                            [o for o in event.objects if o not in existing_event.objects]
                        )
                        break
        
        return unique_events
    
    async def _extract_causal_relations(self,
                                      events: List[CausalEvent],
                                      evidence: List[Dict[str, Any]],
                                      backstory: str) -> List[CausalRelation]:
        """Extract causal relations between events"""
        relations = []
        
        # Extract from backstory
        backstory_relations = await self._extract_relations_from_text(backstory, events, "backstory")
        relations.extend(backstory_relations)
        
        # Extract from evidence
        for i, ev in enumerate(evidence):
            if hasattr(ev, 'text'):
                text = ev.text
            elif isinstance(ev, dict) and 'text' in ev:
                text = ev['text']
            else:
                continue
            
            evidence_relations = await self._extract_relations_from_text(
                text, events, f"evidence_{i}"
            )
            relations.extend(evidence_relations)
        
        # Infer relations based on event proximity and similarity
        inferred_relations = await self._infer_relations_from_event_proximity(events, evidence)
        relations.extend(inferred_relations)
        
        # Deduplicate relations
        unique_relations = self._deduplicate_relations(relations)
        
        logger.info(f"Extracted {len(unique_relations)} causal relations")
        return unique_relations
    
    async def _extract_relations_from_text(self,
                                         text: str,
                                         events: List[CausalEvent],
                                         source: str) -> List[CausalRelation]:
        """Extract causal relations from text"""
        relations = []
        
        if not text.strip():
            return relations
        
        import re
        
        # Check all causal patterns
        for pattern_category, pattern_list in self.causal_patterns.items():
            for pattern_str, relation_type in pattern_list:
                matches = re.finditer(pattern_str, text, re.IGNORECASE)
                
                for match in matches:
                    groups = match.groups()
                    if len(groups) >= 2:
                        cause_text = groups[0]
                        effect_text = groups[1]
                        
                        # Find matching events
                        cause_events = self._find_events_matching_text(events, cause_text)
                        effect_events = self._find_events_matching_text(events, effect_text)
                        
                        if cause_events and effect_events:
                            # Create relation between matching events
                            for cause_event in cause_events[:2]:  # Limit to top 2 matches
                                for effect_event in effect_events[:2]:
                                    relation_id = f"{source}_rel_{hash(match.group(0)) % 10000}"
                                    
                                    # Determine strength
                                    strength = self._determine_causal_strength(
                                        pattern_category, match.group(0), text
                                    )
                                    
                                    # Determine confidence
                                    confidence = self._determine_relation_confidence(
                                        pattern_category, cause_event, effect_event, text
                                    )
                                    
                                    relation = CausalRelation(
                                        relation_id=relation_id,
                                        source_event_id=cause_event.event_id,
                                        target_event_id=effect_event.event_id,
                                        relation_type=relation_type,
                                        strength=strength,
                                        confidence=confidence,
                                        evidence=[{
                                            "text": match.group(0),
                                            "source": source,
                                            "context": text[max(0, match.start()-50):min(len(text), match.end()+50)]
                                        }],
                                        metadata={
                                            "pattern_category": pattern_category,
                                            "match_text": match.group(0),
                                            "source": source
                                        }
                                    )
                                    
                                    relations.append(relation)
        
        return relations
    
    def _find_events_matching_text(self, events: List[CausalEvent], text: str) -> List[CausalEvent]:
        """Find events matching text"""
        matching_events = []
        text_lower = text.lower()
        
        for event in events:
            # Check if text appears in event description
            if text_lower in event.description.lower():
                matching_events.append(event)
            
            # Check if text matches actor names
            for actor in event.actors:
                if text_lower in actor.lower():
                    matching_events.append(event)
                    break
        
        return matching_events
    
    def _determine_causal_strength(self, 
                                  pattern_category: str, 
                                  match_text: str, 
                                  context: str) -> CausalStrength:
        """Determine strength of causal relation"""
        # Base strength by pattern category
        strength_map = {
            "direct_causation": CausalStrength.STRONG,
            "prevention": CausalStrength.STRONG,
            "enablement": CausalStrength.MODERATE,
            "temporal": CausalStrength.WEAK,
            "logical": CausalStrength.MODERATE,
            "correlation": CausalStrength.WEAK
        }
        
        strength = strength_map.get(pattern_category, CausalStrength.SPECULATIVE)
        
        # Adjust based on context
        context_lower = context.lower()
        match_lower = match_text.lower()
        
        # Stronger language indicates stronger causation
        strong_words = ['always', 'never', 'certainly', 'definitely', 'must']
        if any(word in match_lower for word in strong_words):
            if strength == CausalStrength.WEAK:
                strength = CausalStrength.MODERATE
            elif strength == CausalStrength.MODERATE:
                strength = CausalStrength.STRONG
        
        # Weaker language indicates weaker causation
        weak_words = ['maybe', 'perhaps', 'might', 'could', 'possibly']
        if any(word in context_lower for word in weak_words):
            if strength == CausalStrength.STRONG:
                strength = CausalStrength.MODERATE
            elif strength == CausalStrength.MODERATE:
                strength = CausalStrength.WEAK
        
        return strength
    
    def _determine_relation_confidence(self,
                                     pattern_category: str,
                                     cause_event: CausalEvent,
                                     effect_event: CausalEvent,
                                     context: str) -> float:
        """Determine confidence in causal relation"""
        confidence = 0.7  # Base confidence
        
        # Adjust based on pattern category
        category_confidence = {
            "direct_causation": 0.8,
            "prevention": 0.7,
            "enablement": 0.6,
            "temporal": 0.5,
            "logical": 0.9,
            "correlation": 0.4
        }
        
        confidence *= category_confidence.get(pattern_category, 0.5)
        
        # Adjust based on event confidence
        confidence *= (cause_event.confidence + effect_event.confidence) / 2
        
        # Adjust based on context clarity
        if len(context) > 50:  # More context = more confidence
            confidence *= 1.1
        
        return min(max(confidence, 0.1), 1.0)
    
    async def _infer_relations_from_event_proximity(self,
                                                   events: List[CausalEvent],
                                                   evidence: List[Dict[str, Any]]) -> List[CausalRelation]:
        """Infer causal relations from event proximity in narrative"""
        relations = []
        
        if len(events) < 2:
            return relations
        
        # Create event timeline based on evidence positions
        event_positions = []
        for event in events:
            if 'position' in event.metadata:
                position = event.metadata['position']
                if isinstance(position, tuple):
                    event_positions.append((event, position[0]))  # Use start position
                else:
                    event_positions.append((event, position))
            else:
                event_positions.append((event, 0))
        
        # Sort by position
        event_positions.sort(key=lambda x: x[1])
        
        # Create relations between consecutive events
        for i in range(len(event_positions) - 1):
            event1, pos1 = event_positions[i]
            event2, pos2 = event_positions[i + 1]
            
            # Only create relation if events are reasonably close
            if pos2 - pos1 < 5000:  # Within 5000 characters
                relation_id = f"inferred_rel_{event1.event_id}_{event2.event_id}"
                
                # Check if events share actors
                shared_actors = set(event1.actors) & set(event2.actors)
                
                # Determine relation type based on event types
                relation_type = self._infer_relation_type(event1, event2)
                strength = CausalStrength.WEAK
                confidence = 0.3  # Low confidence for inferred relations
                
                # Increase confidence if events share actors
                if shared_actors:
                    confidence = 0.5
                    strength = CausalStrength.MODERATE
                
                relation = CausalRelation(
                    relation_id=relation_id,
                    source_event_id=event1.event_id,
                    target_event_id=event2.event_id,
                    relation_type=relation_type,
                    strength=strength,
                    confidence=confidence,
                    evidence=[{
                        "type": "inferred_from_proximity",
                        "position_difference": pos2 - pos1,
                        "shared_actors": list(shared_actors)
                    }],
                    metadata={
                        "inference_method": "proximity",
                        "position1": pos1,
                        "position2": pos2
                    }
                )
                
                relations.append(relation)
        
        return relations
    
    def _infer_relation_type(self, event1: CausalEvent, event2: CausalEvent) -> CausalRelationType:
        """Infer relation type between two events"""
        # Based on event types
        type_combinations = {
            ("action", "action"): CausalRelationType.CAUSES,
            ("action", "change"): CausalRelationType.CAUSES,
            ("communication", "action"): CausalRelationType.ENABLES,
            ("cognitive", "action"): CausalRelationType.CAUSES,
            ("creation", "destruction"): CausalRelationType.PREVENTS,
            ("movement", "interaction"): CausalRelationType.ENABLES,
        }
        
        combination = (event1.event_type, event2.event_type)
        return type_combinations.get(combination, CausalRelationType.TEMPORAL)
    
    def _deduplicate_relations(self, relations: List[CausalRelation]) -> List[CausalRelation]:
        """Deduplicate similar relations"""
        unique_relations = []
        seen_pairs = set()
        
        for relation in relations:
            pair_key = (relation.source_event_id, relation.target_event_id, relation.relation_type)
            
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                unique_relations.append(relation)
            else:
                # Merge with existing relation
                for existing_relation in unique_relations:
                    if (existing_relation.source_event_id == relation.source_event_id and
                        existing_relation.target_event_id == relation.target_event_id and
                        existing_relation.relation_type == relation.relation_type):
                        
                        # Update confidence and strength
                        existing_relation.confidence = max(existing_relation.confidence, relation.confidence)
                        
                        # Merge evidence
                        existing_relation.evidence.extend(relation.evidence)
                        
                        # Update to stronger strength
                        strength_order = {
                            CausalStrength.STRONG: 4,
                            CausalStrength.MODERATE: 3,
                            CausalStrength.WEAK: 2,
                            CausalStrength.SPECULATIVE: 1
                        }
                        
                        if strength_order.get(relation.strength, 0) > strength_order.get(existing_relation.strength, 0):
                            existing_relation.strength = relation.strength
                        
                        break
        
        return unique_relations
    
    def _build_causal_graph(self, events: List[CausalEvent], relations: List[CausalRelation]):
        """Build causal graph from events and relations"""
        self.causal_graph.clear()
        
        # Add event nodes
        for event in events:
            self.causal_graph.add_node(
                event.event_id,
                description=event.description,
                event_type=event.event_type,
                confidence=event.confidence,
                metadata=event.metadata
            )
        
        # Add relation edges
        for relation in relations:
            self.causal_graph.add_edge(
                relation.source_event_id,
                relation.target_event_id,
                relation_type=relation.relation_type,
                strength=relation.strength,
                confidence=relation.confidence,
                evidence=relation.evidence,
                metadata=relation.metadata
            )
        
        logger.info(f"Causal graph built: {len(events)} nodes, {len(relations)} edges")
    
    async def _find_causal_chains(self,
                                 events: List[CausalEvent],
                                 relations: List[CausalRelation],
                                 backstory: str) -> List[CausalChain]:
        """Find causal chains connecting events"""
        chains = []
        
        if not self.causal_graph or len(self.causal_graph) < 2:
            return chains
        
        # Find key events (events with high in-degree or out-degree)
        key_events = self._find_key_events()
        
        # Find chains starting from key events
        for start_event in key_events[:10]:  # Limit to top 10 key events
            # Find paths to other events
            for end_event in self.causal_graph.nodes():
                if start_event != end_event:
                    try:
                        # Find all simple paths
                        paths = list(nx.all_simple_paths(
                            self.causal_graph, 
                            start_event, 
                            end_event,
                            cutoff=5  # Limit chain length
                        ))
                        
                        for path in paths:
                            if len(path) >= 2:  # At least 2 events for a chain
                                chain_id = f"chain_{start_event}_{end_event}_{hash(str(path)) % 10000}"
                                
                                # Get events and relations in chain
                                chain_events = [self.events[node_id] for node_id in path if node_id in self.events]
                                chain_relations = []
                                
                                for i in range(len(path) - 1):
                                    source = path[i]
                                    target = path[i + 1]
                                    
                                    # Get relation between these events
                                    edge_data = self.causal_graph.get_edge_data(source, target)
                                    if edge_data:
                                        for edge_key, data in edge_data.items():
                                            chain_relations.append(data)
                                
                                # Calculate chain strength and completeness
                                chain_strength = self._calculate_chain_strength(chain_relations)
                                completeness = self._calculate_chain_completeness(chain_events, chain_relations, backstory)
                                
                                # Find alternative chains
                                alternative_chains = self._find_alternative_chains(start_event, end_event, path)
                                
                                chain = CausalChain(
                                    chain_id=chain_id,
                                    events=chain_events,
                                    relations=chain_relations,
                                    chain_strength=chain_strength,
                                    completeness=completeness,
                                    alternative_chains=alternative_chains,
                                    metadata={
                                        "path_length": len(path),
                                        "start_event": start_event,
                                        "end_event": end_event
                                    }
                                )
                                
                                chains.append(chain)
                    except nx.NetworkXNoPath:
                        continue
                    except Exception as e:
                        logger.debug(f"Error finding path from {start_event} to {end_event}: {e}")
        
        # Sort chains by strength and completeness
        chains.sort(key=lambda c: (c.chain_strength * c.completeness), reverse=True)
        
        logger.info(f"Found {len(chains)} causal chains")
        return chains[:20]  # Return top 20 chains
    
    def _find_key_events(self) -> List[str]:
        """Find key events in causal graph"""
        if not self.causal_graph:
            return []
        
        # Calculate centrality measures
        try:
            # Degree centrality
            degree_centrality = nx.degree_centrality(self.causal_graph)
            
            # Betweenness centrality
            betweenness_centrality = nx.betweenness_centrality(self.causal_graph)
            
            # Combine scores
            event_scores = []
            for node in self.causal_graph.nodes():
                degree_score = degree_centrality.get(node, 0)
                betweenness_score = betweenness_centrality.get(node, 0)
                combined_score = 0.6 * degree_score + 0.4 * betweenness_score
                
                event_scores.append((node, combined_score))
            
            # Sort by score
            event_scores.sort(key=lambda x: x[1], reverse=True)
            
            return [event_id for event_id, _ in event_scores[:20]]  # Top 20 key events
        
        except Exception as e:
            logger.error(f"Error finding key events: {e}")
            return list(self.causal_graph.nodes())[:10]
    
    def _calculate_chain_strength(self, relations: List[Dict[str, Any]]) -> float:
        """Calculate strength of a causal chain"""
        if not relations:
            return 0.0
        
        # Map strength to numerical values
        strength_values = {
            CausalStrength.STRONG: 1.0,
            CausalStrength.MODERATE: 0.7,
            CausalStrength.WEAK: 0.4,
            CausalStrength.SPECULATIVE: 0.1
        }
        
        total_strength = 0.0
        total_confidence = 0.0
        
        for relation in relations:
            strength = relation.get('strength', CausalStrength.WEAK)
            confidence = relation.get('confidence', 0.5)
            
            strength_value = strength_values.get(strength, 0.4)
            total_strength += strength_value * confidence
            total_confidence += confidence
        
        if total_confidence > 0:
            average_strength = total_strength / total_confidence
        else:
            average_strength = 0.0
        
        # Apply length penalty (longer chains are weaker)
        length_penalty = 0.9 ** len(relations)  # Exponential decay
        
        return average_strength * length_penalty
    
    def _calculate_chain_completeness(self,
                                    events: List[CausalEvent],
                                    relations: List[Dict[str, Any]],
                                    backstory: str) -> float:
        """Calculate completeness of a causal chain"""
        if len(events) < 2:
            return 0.0
        
        completeness = 0.5  # Base completeness
        
        # Check if chain connects important backstory elements
        backstory_keywords = self._extract_backstory_keywords(backstory)
        chain_keywords = set()
        
        for event in events:
            chain_keywords.update(event.description.lower().split()[:10])
        
        # Calculate keyword overlap
        if backstory_keywords and chain_keywords:
            overlap = len(backstory_keywords.intersection(chain_keywords))
            keyword_coverage = overlap / len(backstory_keywords) if backstory_keywords else 0
            completeness += keyword_coverage * 0.3
        
        # Check chain length (longer chains are more complete)
        length_score = min(len(events) / 10, 1.0) * 0.2
        completeness += length_score
        
        return min(max(completeness, 0.0), 1.0)
    
    def _extract_backstory_keywords(self, backstory: str) -> Set[str]:
        """Extract keywords from backstory"""
        if not backstory.strip():
            return set()
        
        import re
        from collections import Counter
        
        # Remove common words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        
        words = re.findall(r'\b[a-zA-Z]+\b', backstory.lower())
        words = [w for w in words if w not in stop_words and len(w) > 2]
        
        # Get most common words
        word_counts = Counter(words)
        common_words = [word for word, count in word_counts.most_common(20)]
        
        return set(common_words)
    
    def _find_alternative_chains(self, start_event: str, end_event: str, excluded_path: List[str]) -> List[List[str]]:
        """Find alternative causal chains between events"""
        alternative_chains = []
        
        if not self.causal_graph or start_event not in self.causal_graph or end_event not in self.causal_graph:
            return alternative_chains
        
        try:
            # Find all simple paths excluding the given path
            all_paths = list(nx.all_simple_paths(
                self.causal_graph,
                start_event,
                end_event,
                cutoff=5
            ))
            
            for path in all_paths:
                if path != excluded_path:
                    alternative_chains.append(path)
            
            # Limit to top 3 alternative chains
            return alternative_chains[:3]
        
        except nx.NetworkXNoPath:
            return alternative_chains
        except Exception as e:
            logger.debug(f"Error finding alternative chains: {e}")
            return alternative_chains
    
    async def _find_causal_contradictions(self,
                                         relations: List[CausalRelation],
                                         events: List[CausalEvent]) -> List[Dict[str, Any]]:
        """Find causal contradictions"""
        contradictions = []
        
        if len(relations) < 2:
            return contradictions
        
        # Check for contradictory relations between same events
        relation_pairs = defaultdict(list)
        
        for relation in relations:
            key = (relation.source_event_id, relation.target_event_id)
            relation_pairs[key].append(relation)
        
        # Check each pair for contradictions
        for (source, target), rel_list in relation_pairs.items():
            if len(rel_list) >= 2:
                # Check for contradictory relation types
                for i in range(len(rel_list)):
                    for j in range(i + 1, len(rel_list)):
                        rel1 = rel_list[i]
                        rel2 = rel_list[j]
                        
                        # Check if relations contradict each other
                        if self._relations_contradict(rel1, rel2):
                            contradiction_id = f"contradiction_{source}_{target}_{hash(str(rel1) + str(rel2)) % 10000}"
                            
                            source_event = next((e for e in events if e.event_id == source), None)
                            target_event = next((e for e in events if e.event_id == target), None)
                            
                            contradiction = {
                                "contradiction_id": contradiction_id,
                                "event1_id": source,
                                "event2_id": target,
                                "event1_description": source_event.description if source_event else "Unknown",
                                "event2_description": target_event.description if target_event else "Unknown",
                                "relation1": {
                                    "type": rel1.relation_type.value,
                                    "strength": rel1.strength.value,
                                    "confidence": rel1.confidence,
                                    "evidence": rel1.evidence[0]["text"] if rel1.evidence else "No evidence"
                                },
                                "relation2": {
                                    "type": rel2.relation_type.value,
                                    "strength": rel2.strength.value,
                                    "confidence": rel2.confidence,
                                    "evidence": rel2.evidence[0]["text"] if rel2.evidence else "No evidence"
                                },
                                "contradiction_type": self._determine_contradiction_type(rel1, rel2),
                                "severity": self._determine_contradiction_severity(rel1, rel2),
                                "confidence": min(rel1.confidence, rel2.confidence) * 0.8,
                                "repair_suggestions": self._generate_contradiction_repairs(rel1, rel2)
                            }
                            
                            contradictions.append(contradiction)
        
        # Check for causal loops
        causal_loops = self._find_causal_loops()
        contradictions.extend(causal_loops)
        
        logger.info(f"Found {len(contradictions)} causal contradictions")
        return contradictions
    
    def _relations_contradict(self, rel1: CausalRelation, rel2: CausalRelation) -> bool:
        """Check if two relations contradict each other"""
        # Direct contradictions
        contradictory_pairs = [
            (CausalRelationType.CAUSES, CausalRelationType.PREVENTS),
            (CausalRelationType.CAUSES, CausalRelationType.INHIBITS),
            (CausalRelationType.ENABLES, CausalRelationType.PREVENTS),
            (CausalRelationType.ENABLES, CausalRelationType.INHIBITS),
        ]
        
        pair = (rel1.relation_type, rel2.relation_type)
        reverse_pair = (rel2.relation_type, rel1.relation_type)
        
        return pair in contradictory_pairs or reverse_pair in contradictory_pairs
    
    def _determine_contradiction_type(self, rel1: CausalRelation, rel2: CausalRelation) -> str:
        """Determine type of contradiction"""
        if (rel1.relation_type == CausalRelationType.CAUSES and 
            rel2.relation_type == CausalRelationType.PREVENTS):
            return "causation_prevention"
        elif (rel1.relation_type == CausalRelationType.CAUSES and 
              rel2.relation_type == CausalRelationType.INHIBITS):
            return "causation_inhibition"
        elif (rel1.relation_type == CausalRelationType.ENABLES and 
              rel2.relation_type == CausalRelationType.PREVENTS):
            return "enablement_prevention"
        elif (rel1.relation_type == CausalRelationType.ENABLES and 
              rel2.relation_type == CausalRelationType.INHIBITS):
            return "enablement_inhibition"
        else:
            return "general_contradiction"
    
    def _determine_contradiction_severity(self, rel1: CausalRelation, rel2: CausalRelation) -> str:
        """Determine severity of contradiction"""
        # Map strength to severity
        strength_values = {
            CausalStrength.STRONG: 3,
            CausalStrength.MODERATE: 2,
            CausalStrength.WEAK: 1,
            CausalStrength.SPECULATIVE: 0
        }
        
        rel1_strength = strength_values.get(rel1.strength, 1)
        rel2_strength = strength_values.get(rel2.strength, 1)
        
        total_strength = rel1_strength + rel2_strength
        
        if total_strength >= 5:
            return "critical"
        elif total_strength >= 3:
            return "major"
        else:
            return "minor"
    
    def _generate_contradiction_repairs(self, rel1: CausalRelation, rel2: CausalRelation) -> List[str]:
        """Generate repair suggestions for contradiction"""
        suggestions = []
        
        if (rel1.relation_type == CausalRelationType.CAUSES and 
            rel2.relation_type == CausalRelationType.PREVENTS):
            suggestions = [
                "Clarify conditions under which causation vs prevention occurs",
                "Add temporal or contextual qualifiers to distinguish different scenarios",
                "Consider if this represents a paradox or intentional narrative device"
            ]
        elif (rel1.relation_type == CausalRelationType.ENABLES and 
              rel2.relation_type == CausalRelationType.PREVENTS):
            suggestions = [
                "Specify different enabling vs preventing mechanisms",
                "Add conditions that determine whether enabling or preventing occurs",
                "Consider if enabling and preventing apply to different aspects"
            ]
        
        return suggestions
    
    def _find_causal_loops(self) -> List[Dict[str, Any]]:
        """Find causal loops in the graph"""
        loops = []
        
        if not self.causal_graph:
            return loops
        
        try:
            # Find simple cycles
            cycles = list(nx.simple_cycles(self.causal_graph))
            
            for cycle in cycles[:5]:  # Limit to first 5 cycles
                if len(cycle) >= 2:  # At least 2 nodes for a meaningful loop
                    loop_id = f"loop_{hash(str(cycle)) % 10000}"
                    
                    # Get event descriptions
                    event_descriptions = []
                    for node_id in cycle:
                        if node_id in self.events:
                            event_descriptions.append(self.events[node_id].description[:100])
                        else:
                            event_descriptions.append(node_id)
                    
                    loop = {
                        "loop_id": loop_id,
                        "cycle_length": len(cycle),
                        "events_in_loop": cycle,
                        "event_descriptions": event_descriptions,
                        "contradiction_type": "causal_loop",
                        "severity": "major",
                        "confidence": 0.7,
                        "description": f"Causal loop detected with {len(cycle)} events",
                        "repair_suggestions": [
                            "Break the causal loop by removing or modifying one relation",
                            "Add temporal constraints to prevent infinite recursion",
                            "Clarify if loop represents intentional narrative structure"
                        ]
                    }
                    
                    loops.append(loop)
        
        except Exception as e:
            logger.debug(f"Error finding causal loops: {e}")
        
        return loops
    
    async def _perform_counterfactual_reasoning(self,
                                              events: List[CausalEvent],
                                              relations: List[CausalRelation]) -> List[Dict[str, Any]]:
        """Perform counterfactual reasoning"""
        counterfactuals = []
        
        if len(events) < 2 or len(relations) < 1:
            return counterfactuals
        
        # Select key events for counterfactual analysis
        key_events = self._find_key_events()[:5]
        
        for event_id in key_events:
            event = next((e for e in events if e.event_id == event_id), None)
            if not event:
                continue
            
            # Find what would happen if this event didn't occur
            what_if_not = await self._what_if_event_not_occur(event_id, events, relations)
            
            if what_if_not:
                counterfactual_id = f"counterfactual_{event_id}_{hash(str(what_if_not)) % 10000}"
                
                counterfactual = {
                    "counterfactual_id": counterfactual_id,
                    "original_event": event.description,
                    "event_id": event_id,
                    "scenario": f"What if {event.description} did not occur?",
                    "predicted_effects": what_if_not["predicted_effects"],
                    "affected_events": what_if_not["affected_events"],
                    "confidence": what_if_not["confidence"],
                    "insights": what_if_not["insights"]
                }
                
                counterfactuals.append(counterfactual)
        
        logger.info(f"Generated {len(counterfactuals)} counterfactual insights")
        return counterfactuals
    
    async def _what_if_event_not_occur(self,
                                     event_id: str,
                                     events: List[CausalEvent],
                                     relations: List[CausalRelation]) -> Optional[Dict[str, Any]]:
        """Analyze what would happen if an event didn't occur"""
        if not self.causal_graph or event_id not in self.causal_graph:
            return None
        
        # Find events that depend on this event
        dependent_events = []
        for relation in relations:
            if relation.source_event_id == event_id:
                dependent_events.append(relation.target_event_id)
        
        if not dependent_events:
            return None
        
        # Predict effects
        predicted_effects = []
        affected_events = []
        
        for dep_event_id in dependent_events:
            dep_event = next((e for e in events if e.event_id == dep_event_id), None)
            if dep_event:
                relation = next((r for r in relations 
                               if r.source_event_id == event_id and r.target_event_id == dep_event_id), None)
                
                if relation:
                    predicted_effects.append({
                        "event": dep_event.description,
                        "relation_type": relation.relation_type.value,
                        "expected_effect": f"Event would not occur or be significantly altered"
                    })
                    affected_events.append(dep_event_id)
        
        # Calculate confidence
        confidence = 0.6  # Base confidence for counterfactuals
        
        # Generate insights
        insights = [
            f"If {event_id} did not occur, {len(affected_events)} downstream events would be affected",
            "Consider alternative narrative paths that could emerge",
            "This analysis helps identify critical plot points"
        ]
        
        return {
            "predicted_effects": predicted_effects[:5],  # Limit to top 5
            "affected_events": affected_events,
            "confidence": confidence,
            "insights": insights
        }
    
    def _calculate_causal_consistency(self,
                                     contradictions: List[Dict[str, Any]],
                                     relations: List[CausalRelation]) -> Dict[str, Any]:
        """Calculate causal consistency metrics"""
        if not relations:
            return {
                "consistency_score": 1.0,
                "contradiction_count": 0,
                "average_relation_confidence": 0.0,
                "graph_connectivity": 0.0
            }
        
        # Calculate contradiction score
        contradiction_score = len(contradictions) / max(len(relations), 1)
        
        # Calculate consistency score (inverse of contradiction score)
        consistency_score = 1.0 - min(contradiction_score, 1.0)
        
        # Calculate average relation confidence
        total_confidence = sum(r.confidence for r in relations)
        average_confidence = total_confidence / len(relations) if relations else 0.0
        
        # Calculate graph connectivity
        connectivity = 0.0
        if self.causal_graph and len(self.causal_graph) > 1:
            try:
                # Calculate weakly connected components
                weakly_connected = nx.is_weakly_connected(self.causal_graph)
                connectivity = 1.0 if weakly_connected else 0.5
            except:
                connectivity = 0.0
        
        return {
            "consistency_score": consistency_score,
            "contradiction_count": len(contradictions),
            "contradiction_density": contradiction_score,
            "average_relation_confidence": average_confidence,
            "graph_connectivity": connectivity,
            "total_relations": len(relations),
            "relation_types_distribution": self._count_relation_types(relations)
        }
    
    def _count_relation_types(self, relations: List[CausalRelation]) -> Dict[str, int]:
        """Count relations by type"""
        counts = defaultdict(int)
        
        for relation in relations:
            counts[relation.relation_type.value] += 1
        
        return dict(counts)
    
    def _update_bayesian_network(self, events: List[CausalEvent], relations: List[CausalRelation]):
        """Update Bayesian network probabilities"""
        # Simplified Bayesian network update
        # In production, implement full Bayesian network inference
        
        # Update prior probabilities based on event frequency
        total_events = len(events)
        for event in events:
            self.prior_probabilities[event.event_id] = 1.0 / total_events if total_events > 0 else 0.0
        
        # Update conditional probabilities based on relations
        for relation in relations:
            key = (relation.source_event_id, relation.target_event_id)
            
            # Map relation type to probability
            type_probabilities = {
                CausalRelationType.CAUSES: 0.9,
                CausalRelationType.PREVENTS: 0.1,
                CausalRelationType.ENABLES: 0.7,
                CausalRelationType.INHIBITS: 0.3,
                CausalRelationType.CORRELATES: 0.5,
                CausalRelationType.TEMPORAL: 0.6,
                CausalRelationType.LOGICAL: 0.8
            }
            
            base_prob = type_probabilities.get(relation.relation_type, 0.5)
            adjusted_prob = base_prob * relation.confidence
            
            self.conditional_probabilities[key] = {
                "probability": adjusted_prob,
                "relation_type": relation.relation_type.value,
                "confidence": relation.confidence
            }
    
    def _summarize_causal_chains(self, chains: List[CausalChain]) -> List[Dict[str, Any]]:
        """Summarize causal chains"""
        summaries = []
        
        for chain in chains[:10]:  # Top 10 chains
            summary = {
                "chain_id": chain.chain_id,
                "chain_length": len(chain.events),
                "chain_strength": chain.chain_strength,
                "completeness": chain.completeness,
                "start_event": chain.events[0].description[:100] if chain.events else "Unknown",
                "end_event": chain.events[-1].description[:100] if chain.events else "Unknown",
                "key_events": [e.description[:50] for e in chain.events[:3]],  # First 3 events
                "alternative_chains_count": len(chain.alternative_chains),
                "metadata": chain.metadata
            }
            
            summaries.append(summary)
        
        return summaries
    
    def _get_causal_graph_stats(self) -> Dict[str, Any]:
        """Get causal graph statistics"""
        if not self.causal_graph:
            return {"empty": True}
        
        try:
            stats = {
                "node_count": self.causal_graph.number_of_nodes(),
                "edge_count": self.causal_graph.number_of_edges(),
                "density": nx.density(self.causal_graph),
                "is_dag": nx.is_directed_acyclic_graph(self.causal_graph),
                "weakly_connected": nx.is_weakly_connected(self.causal_graph),
                "strongly_connected_components": nx.number_strongly_connected_components(self.causal_graph),
            }
            
            # Calculate average degree
            if stats["node_count"] > 0:
                total_degree = sum(dict(self.causal_graph.degree()).values())
                stats["average_degree"] = total_degree / stats["node_count"]
            
            # Calculate relation type distribution
            relation_counts = defaultdict(int)
            for _, _, data in self.causal_graph.edges(data=True):
                relation_type = data.get('relation_type', 'unknown')
                relation_counts[relation_type.value if hasattr(relation_type, 'value') else str(relation_type)] += 1
            
            stats["relation_type_distribution"] = dict(relation_counts)
            
            return stats
        
        except Exception as e:
            logger.error(f"Error calculating graph stats: {e}")
            return {"error": str(e)}
    
    def _get_key_causal_relationships(self, relations: List[CausalRelation]) -> List[Dict[str, Any]]:
        """Get key causal relationships"""
        if not relations:
            return []
        
        # Sort by confidence and strength
        sorted_relations = sorted(
            relations,
            key=lambda r: (r.confidence, 
                         1.0 if r.strength == CausalStrength.STRONG else
                         0.7 if r.strength == CausalStrength.MODERATE else
                         0.4 if r.strength == CausalStrength.WEAK else 0.1),
            reverse=True
        )
        
        key_relationships = []
        for relation in sorted_relations[:10]:  # Top 10
            source_event = self.events.get(relation.source_event_id)
            target_event = self.events.get(relation.target_event_id)
            
            relationship = {
                "relation_id": relation.relation_id,
                "source_event": source_event.description[:100] if source_event else relation.source_event_id,
                "target_event": target_event.description[:100] if target_event else relation.target_event_id,
                "relation_type": relation.relation_type.value,
                "strength": relation.strength.value,
                "confidence": relation.confidence,
                "evidence_count": len(relation.evidence)
            }
            
            key_relationships.append(relationship)
        
        return key_relationships
    
    def get_inference_summary(self) -> Dict[str, Any]:
        """Get summary of causal inference"""
        return {
            "total_events": len(self.events),
            "total_relations": len(self.relations),
            "causal_graph_stats": self._get_causal_graph_stats(),
            "bayesian_network_size": len(self.prior_probabilities),
            "most_common_relation_type": max(
                self._count_relation_types(list(self.relations.values())).items(),
                key=lambda x: x[1]
            )[0] if self.relations else "none"
        }
    
    def clear_inference(self):
        """Clear all inference data"""
        self.causal_graph.clear()
        self.events.clear()
        self.relations.clear()
        self.evidence.clear()
        self.counterfactual_cache.clear()
        self.prior_probabilities.clear()
        self.conditional_probabilities.clear()
        logger.info("All causal inference data cleared")