"""Constraint-based reasoning for narrative consistency"""
import re
import json
from typing import List, Dict, Any, Optional, Tuple, Set, Union
import logging
from dataclasses import dataclass, field
from collections import defaultdict
import asyncio
from enum import Enum

from config.paths import paths
from config.settings import config
from config.constants import ContradictionType

logger = logging.getLogger(__name__)

class ConstraintType(Enum):
    TEMPORAL = "temporal"
    CHARACTER = "character"
    CAUSAL = "causal"
    LOGICAL = "logical"
    PHYSICAL = "physical"
    SOCIAL = "social"
    WORLD = "world"

class ConstraintSeverity(Enum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"
    WARNING = "warning"

@dataclass
class NarrativeConstraint:
    """Representation of a narrative constraint"""
    constraint_id: str
    constraint_type: ConstraintType
    description: str
    source_text: str
    source_position: Tuple[int, int]
    confidence: float
    severity: ConstraintSeverity
    conditions: List[Dict[str, Any]]
    implications: List[Dict[str, Any]]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "constraint_id": self.constraint_id,
            "constraint_type": self.constraint_type.value,
            "description": self.description,
            "source_text": self.source_text,
            "source_position": self.source_position,
            "confidence": self.confidence,
            "severity": self.severity.value,
            "conditions": self.conditions,
            "implications": self.implications,
            "metadata": self.metadata
        }

@dataclass
class ConstraintViolation:
    """Representation of a constraint violation"""
    violation_id: str
    constraint_id: str
    violation_type: ContradictionType
    description: str
    evidence: List[Dict[str, Any]]
    severity: ConstraintSeverity
    confidence: float
    location: Tuple[str, Tuple[int, int]]  # (chunk_id, position)
    repair_suggestions: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

class MultiModalConstraintAnalyzer:
    """Multi-modal constraint analyzer for narrative consistency"""
    
    def __init__(self, config):
        self.config = config
        
        # Constraint storage
        self.constraints: Dict[str, NarrativeConstraint] = {}
        self.violations: Dict[str, ConstraintViolation] = {}
        
        # Constraint patterns
        self.constraint_patterns = self._compile_constraint_patterns()
        
        # Temporal constraints
        self.temporal_constraints = []
        
        # Character constraints
        self.character_constraints = []
        
        # World rules constraints
        self.world_constraints = []
        
        # Cache for constraint checking
        self.cache = {}
        
        logger.info("MultiModalConstraintAnalyzer initialized")
    
    def _compile_constraint_patterns(self) -> Dict[ConstraintType, List[Tuple[str, str]]]:
        """Compile patterns for constraint extraction"""
        patterns = {
            ConstraintType.TEMPORAL: [
                # Temporal sequence
                (r'(\w+) (?:before|after) (\w+)', 'temporal_sequence'),
                (r'(\w+) (?:then|next) (\w+)', 'temporal_sequence'),
                (r'(\w+) (?:during|while) (\w+)', 'temporal_overlap'),
                (r'(\w+) (?:always|never) (\w+)', 'temporal_quantifier'),
                
                # Time constraints
                (r'(\w+) (?:takes|lasts) (\d+) (?:hours|days|weeks|months|years)', 'duration'),
                (r'(\w+) (?:in|within) (\d+) (?:hours|days|weeks|months|years)', 'deadline'),
                (r'(\w+) (?:every|each) (\w+)', 'periodic'),
            ],
            
            ConstraintType.CHARACTER: [
                # Character traits
                (r'(\w+) is (?:always|never) (\w+)', 'character_trait'),
                (r'(\w+) (?:can|cannot) (\w+)', 'character_ability'),
                (r'(\w+) (?:has|does not have) (\w+)', 'character_possession'),
                (r'(\w+) (?:knows|does not know) (\w+)', 'character_knowledge'),
                (r'(\w+) (?:wants|desires) to (\w+)', 'character_goal'),
                (r'(\w+) (?:hates|loves) (\w+)', 'character_preference'),
                
                # Character relationships
                (r'(\w+) and (\w+) are (?:friends|enemies|related)', 'relationship'),
                (r'(\w+) is (?:the|a) (\w+) of (\w+)', 'role_relationship'),
            ],
            
            ConstraintType.CAUSAL: [
                # Cause-effect relationships
                (r'(\w+) (?:causes|leads to|results in) (\w+)', 'causation'),
                (r'(\w+) (?:because|since|as) (\w+)', 'explanation'),
                (r'(\w+) (?:if|when) (\w+) then (\w+)', 'conditional'),
                (r'(\w+) (?:requires|needs) (\w+)', 'prerequisite'),
                (r'(\w+) (?:prevents|blocks) (\w+)', 'prevention'),
            ],
            
            ConstraintType.LOGICAL: [
                # Logical constraints
                (r'(\w+) (?:implies|entails) (\w+)', 'implication'),
                (r'(\w+) (?:contradicts|conflicts with) (\w+)', 'contradiction'),
                (r'(\w+) (?:or|and) (\w+)', 'logical_connective'),
                (r'(\w+) (?:either|neither) (\w+) nor (\w+)', 'exclusive_disjunction'),
                (r'(\w+) (?:must|should|ought to) (\w+)', 'obligation'),
            ],
            
            ConstraintType.PHYSICAL: [
                # Physical constraints
                (r'(\w+) (?:cannot|cannot) (?:pass|go) through (\w+)', 'barrier'),
                (r'(\w+) (?:requires|needs) (\w+) to (\w+)', 'physical_requirement'),
                (r'(\w+) (?:can only|can) (\w+) (?:once|at most) (\d+) times', 'physical_limit'),
                (r'(\w+) (?:takes|requires) (\d+) (?:people|items) to (\w+)', 'collective_action'),
            ],
            
            ConstraintType.SOCIAL: [
                # Social constraints
                (r'(\w+) (?:must|should) (?:obey|follow) (\w+)', 'social_hierarchy'),
                (r'(\w+) (?:cannot|cannot) (?:speak|talk) to (\w+)', 'social_restriction'),
                (r'(\w+) (?:must|should) (?:marry|marry within) (\w+)', 'social_obligation'),
                (r'(\w+) (?:is forbidden|is not allowed) to (\w+)', 'social_prohibition'),
            ],
            
            ConstraintType.WORLD: [
                # World rules
                (r'(\w+) (?:always|never) (?:happens|occurs) in (\w+)', 'world_regularity'),
                (r'(\w+) (?:magic|technology) (?:can|cannot) (\w+)', 'world_rules'),
                (r'(\w+) (?:exists|does not exist) in (\w+)', 'world_existence'),
                (r'(\w+) (?:works|functions) by (\w+)', 'world_mechanism'),
            ]
        }
        
        return patterns
    
    async def analyze_async(self,
                          evidence: List[Dict[str, Any]],
                          backstory: str,
                          character_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze constraints asynchronously
        
        Args:
            evidence: Retrieved evidence
            backstory: Backstory text
            character_analysis: Character analysis results
            
        Returns:
            Constraint analysis results
        """
        logger.info("Starting constraint analysis...")
        
        # Extract constraints from backstory
        backstory_constraints = await self._extract_constraints_from_backstory(backstory)
        
        # Extract constraints from evidence
        evidence_constraints = await self._extract_constraints_from_evidence(evidence)
        
        # Extract character constraints
        character_constraints = await self._extract_character_constraints(character_analysis)
        
        # Combine all constraints
        all_constraints = backstory_constraints + evidence_constraints + character_constraints
        
        # Store constraints
        for constraint in all_constraints:
            self.constraints[constraint.constraint_id] = constraint
        
        # Check for violations
        violations = await self._check_constraint_violations(
            evidence, all_constraints, character_analysis
        )
        
        # Store violations
        for violation in violations:
            self.violations[violation.violation_id] = violation
        
        # Calculate consistency metrics
        consistency_metrics = self._calculate_consistency_metrics(violations)
        
        result = {
            "constraints_found": len(all_constraints),
            "constraints_by_type": self._count_constraints_by_type(all_constraints),
            "violations_found": len(violations),
            "violations_by_type": self._count_violations_by_type(violations),
            "violations": [v.to_dict() for v in violations[:10]],  # Top 10 violations
            "consistency_metrics": consistency_metrics,
            "most_severe_violations": self._get_most_severe_violations(violations, 5),
            "repair_suggestions": self._generate_repair_suggestions(violations)
        }
        
        logger.info(f"Constraint analysis complete: {len(violations)} violations found")
        return result
    
    async def _extract_constraints_from_backstory(self, backstory: str) -> List[NarrativeConstraint]:
        """Extract constraints from backstory text"""
        constraints = []
        
        if not backstory.strip():
            return constraints
        
        # Split backstory into sentences
        sentences = re.split(r'[.!?]+', backstory)
        
        for i, sentence in enumerate(sentences):
            if not sentence.strip():
                continue
            
            sentence = sentence.strip()
            
            # Check for constraints in sentence
            for constraint_type, patterns in self.constraint_patterns.items():
                for pattern, pattern_type in patterns:
                    matches = re.finditer(pattern, sentence, re.IGNORECASE)
                    
                    for match in matches:
                        constraint_id = f"backstory_{constraint_type.value}_{i}_{hash(sentence) % 10000}"
                        
                        # Extract conditions and implications
                        conditions, implications = self._extract_constraint_components(
                            sentence, match, constraint_type, pattern_type
                        )
                        
                        # Determine severity
                        severity = self._determine_constraint_severity(
                            constraint_type, pattern_type, sentence
                        )
                        
                        # Determine confidence
                        confidence = self._determine_constraint_confidence(
                            sentence, constraint_type, pattern_type
                        )
                        
                        constraint = NarrativeConstraint(
                            constraint_id=constraint_id,
                            constraint_type=constraint_type,
                            description=f"{pattern_type}: {match.group(0)}",
                            source_text=sentence,
                            source_position=(0, len(sentence)),
                            confidence=confidence,
                            severity=severity,
                            conditions=conditions,
                            implications=implications,
                            metadata={
                                "pattern": pattern,
                                "pattern_type": pattern_type,
                                "sentence_index": i,
                                "match_text": match.group(0)
                            }
                        )
                        
                        constraints.append(constraint)
        
        logger.info(f"Extracted {len(constraints)} constraints from backstory")
        return constraints
    
    async def _extract_constraints_from_evidence(self, evidence: List[Dict[str, Any]]) -> List[NarrativeConstraint]:
        """Extract constraints from evidence"""
        constraints = []
        
        for i, ev in enumerate(evidence):
            if hasattr(ev, 'text'):
                text = ev.text
            elif isinstance(ev, dict) and 'text' in ev:
                text = ev['text']
            else:
                continue
            
            # Get position
            if hasattr(ev, 'position'):
                position = ev.position
            elif isinstance(ev, dict) and 'position' in ev:
                position = ev['position']
            else:
                position = (0, len(text))
            
            # Get chunk ID
            if hasattr(ev, 'chunk_id'):
                chunk_id = ev.chunk_id
            elif isinstance(ev, dict) and 'chunk_id' in ev:
                chunk_id = ev['chunk_id']
            else:
                chunk_id = f"evidence_{i}"
            
            # Extract constraints from evidence text
            evidence_constraints = self._extract_constraints_from_text(
                text, chunk_id, position
            )
            constraints.extend(evidence_constraints)
        
        logger.info(f"Extracted {len(constraints)} constraints from evidence")
        return constraints
    
    def _extract_constraints_from_text(self, 
                                     text: str, 
                                     source_id: str, 
                                     position: Tuple[int, int]) -> List[NarrativeConstraint]:
        """Extract constraints from text"""
        constraints = []
        
        if not text.strip():
            return constraints
        
        sentences = re.split(r'[.!?]+', text)
        sentence_start = position[0]
        
        for sent_idx, sentence in enumerate(sentences):
            if not sentence.strip():
                continue
            
            sentence = sentence.strip()
            sentence_position = (sentence_start, sentence_start + len(sentence))
            
            # Check for constraints in sentence
            for constraint_type, patterns in self.constraint_patterns.items():
                for pattern, pattern_type in patterns:
                    matches = re.finditer(pattern, sentence, re.IGNORECASE)
                    
                    for match in matches:
                        constraint_id = f"{source_id}_{constraint_type.value}_{sent_idx}_{hash(sentence) % 10000}"
                        
                        # Extract conditions and implications
                        conditions, implications = self._extract_constraint_components(
                            sentence, match, constraint_type, pattern_type
                        )
                        
                        # Determine severity
                        severity = self._determine_constraint_severity(
                            constraint_type, pattern_type, sentence
                        )
                        
                        # Determine confidence
                        confidence = self._determine_constraint_confidence(
                            sentence, constraint_type, pattern_type
                        )
                        
                        constraint = NarrativeConstraint(
                            constraint_id=constraint_id,
                            constraint_type=constraint_type,
                            description=f"{pattern_type}: {match.group(0)}",
                            source_text=sentence,
                            source_position=sentence_position,
                            confidence=confidence,
                            severity=severity,
                            conditions=conditions,
                            implications=implications,
                            metadata={
                                "source_id": source_id,
                                "pattern": pattern,
                                "pattern_type": pattern_type,
                                "sentence_index": sent_idx,
                                "match_text": match.group(0)
                            }
                        )
                        
                        constraints.append(constraint)
            
            sentence_start += len(sentence) + 1
        
        return constraints
    
    async def _extract_character_constraints(self, character_analysis: Dict[str, Any]) -> List[NarrativeConstraint]:
        """Extract constraints from character analysis"""
        constraints = []
        
        if not character_analysis or 'characters' not in character_analysis:
            return constraints
        
        for character in character_analysis['characters']:
            # Extract character ID and name
            if hasattr(character, 'id'):
                char_id = character.id
                char_name = character.canonical_name if hasattr(character, 'canonical_name') else str(character)
            elif isinstance(character, dict):
                char_id = character.get('id', f'char_{hash(str(character)) % 10000}')
                char_name = character.get('canonical_name', str(character))
            else:
                continue
            
            # Extract traits as constraints
            if hasattr(character, 'attributes'):
                attributes = character.attributes
            elif isinstance(character, dict) and 'attributes' in character:
                attributes = character['attributes']
            else:
                attributes = {}
            
            for attr_type, attr_values in attributes.items():
                for value in attr_values:
                    constraint_id = f"character_{char_id}_{attr_type}_{hash(value) % 10000}"
                    
                    constraint = NarrativeConstraint(
                        constraint_id=constraint_id,
                        constraint_type=ConstraintType.CHARACTER,
                        description=f"{char_name} has {attr_type}: {value}",
                        source_text=f"{char_name} is {value}",
                        source_position=(0, 0),
                        confidence=0.8,
                        severity=ConstraintSeverity.MAJOR,
                        conditions=[{"subject": char_name, "attribute": attr_type, "value": value}],
                        implications=[{"if": f"{char_name} is {value}", "then": f"{char_name} behaves accordingly"}],
                        metadata={
                            "character_id": char_id,
                            "character_name": char_name,
                            "attribute_type": attr_type,
                            "attribute_value": value
                        }
                    )
                    
                    constraints.append(constraint)
            
            # Extract relationships as constraints
            if hasattr(character, 'relationships'):
                relationships = character.relationships
            elif isinstance(character, dict) and 'relationships' in character:
                relationships = character['relationships']
            else:
                relationships = {}
            
            for rel_type, rels in relationships.items():
                for other_char_id, strength in rels:
                    # Get other character name
                    other_char_name = "unknown"
                    for other_char in character_analysis['characters']:
                        if (hasattr(other_char, 'id') and other_char.id == other_char_id) or \
                           (isinstance(other_char, dict) and other_char.get('id') == other_char_id):
                            other_char_name = other_char.canonical_name if hasattr(other_char, 'canonical_name') \
                                            else other_char.get('canonical_name', 'unknown')
                            break
                    
                    constraint_id = f"relationship_{char_id}_{other_char_id}_{rel_type}"
                    
                    constraint = NarrativeConstraint(
                        constraint_id=constraint_id,
                        constraint_type=ConstraintType.CHARACTER,
                        description=f"{char_name} has {rel_type} relationship with {other_char_name}",
                        source_text=f"{char_name} and {other_char_name} are {rel_type}",
                        source_position=(0, 0),
                        confidence=strength,
                        severity=ConstraintSeverity.MAJOR,
                        conditions=[{
                            "subject1": char_name,
                            "subject2": other_char_name,
                            "relationship": rel_type,
                            "strength": strength
                        }],
                        implications=[{
                            "if": f"{char_name} interacts with {other_char_name}",
                            "then": f"Interaction should reflect {rel_type} relationship"
                        }],
                        metadata={
                            "character1_id": char_id,
                            "character1_name": char_name,
                            "character2_id": other_char_id,
                            "character2_name": other_char_name,
                            "relationship_type": rel_type,
                            "relationship_strength": strength
                        }
                    )
                    
                    constraints.append(constraint)
        
        logger.info(f"Extracted {len(constraints)} constraints from character analysis")
        return constraints
    
    def _extract_constraint_components(self,
                                     sentence: str,
                                     match: re.Match,
                                     constraint_type: ConstraintType,
                                     pattern_type: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Extract conditions and implications from constraint match"""
        conditions = []
        implications = []
        
        match_text = match.group(0)
        groups = match.groups()
        
        # Basic extraction based on constraint type
        if constraint_type == ConstraintType.TEMPORAL:
            if pattern_type == 'temporal_sequence':
                if len(groups) >= 2:
                    conditions.append({
                        "type": "temporal_sequence",
                        "event1": groups[0],
                        "event2": groups[1],
                        "relation": "before" if "before" in match_text.lower() else "after"
                    })
                    implications.append({
                        "if": f"{groups[0]} occurs",
                        "then": f"{groups[1]} should occur {groups[0]}"
                    })
        
        elif constraint_type == ConstraintType.CHARACTER:
            if pattern_type == 'character_trait':
                if len(groups) >= 2:
                    conditions.append({
                        "type": "character_trait",
                        "character": groups[0],
                        "trait": groups[1],
                        "quantifier": "always" if "always" in match_text.lower() else "never"
                    })
                    implications.append({
                        "if": f"{groups[0]} is in a situation",
                        "then": f"{groups[0]} should exhibit {groups[1]}"
                    })
        
        elif constraint_type == ConstraintType.CAUSAL:
            if pattern_type == 'causation':
                if len(groups) >= 2:
                    conditions.append({
                        "type": "causation",
                        "cause": groups[0],
                        "effect": groups[1]
                    })
                    implications.append({
                        "if": f"{groups[0]} occurs",
                        "then": f"{groups[1]} should occur"
                    })
        
        elif constraint_type == ConstraintType.LOGICAL:
            if pattern_type == 'implication':
                if len(groups) >= 2:
                    conditions.append({
                        "type": "implication",
                        "antecedent": groups[0],
                        "consequent": groups[1]
                    })
                    implications.append({
                        "if": f"{groups[0]} is true",
                        "then": f"{groups[1]} must be true"
                    })
        
        # Add generic conditions if none were extracted
        if not conditions:
            conditions.append({
                "type": "generic",
                "constraint": match_text,
                "pattern_type": pattern_type
            })
        
        if not implications:
            implications.append({
                "if": f"Constraint applies",
                "then": f"Constraint should be satisfied"
            })
        
        return conditions, implications
    
    def _determine_constraint_severity(self,
                                     constraint_type: ConstraintType,
                                     pattern_type: str,
                                     context: str) -> ConstraintSeverity:
        """Determine severity of a constraint"""
        # Base severity by constraint type
        severity_map = {
            ConstraintType.TEMPORAL: ConstraintSeverity.MAJOR,
            ConstraintType.CHARACTER: ConstraintSeverity.MAJOR,
            ConstraintType.CAUSAL: ConstraintSeverity.CRITICAL,
            ConstraintType.LOGICAL: ConstraintSeverity.CRITICAL,
            ConstraintType.PHYSICAL: ConstraintSeverity.MAJOR,
            ConstraintType.SOCIAL: ConstraintSeverity.MINOR,
            ConstraintType.WORLD: ConstraintSeverity.MAJOR
        }
        
        severity = severity_map.get(constraint_type, ConstraintSeverity.MINOR)
        
        # Adjust based on context
        context_lower = context.lower()
        
        # Stronger language indicates higher severity
        strong_words = ['must', 'cannot', 'never', 'always', 'impossible']
        if any(word in context_lower for word in strong_words):
            if severity == ConstraintSeverity.MINOR:
                severity = ConstraintSeverity.MAJOR
            elif severity == ConstraintSeverity.MAJOR:
                severity = ConstraintSeverity.CRITICAL
        
        # Weaker language indicates lower severity
        weak_words = ['should', 'could', 'might', 'perhaps', 'maybe']
        if any(word in context_lower for word in weak_words):
            if severity == ConstraintSeverity.CRITICAL:
                severity = ConstraintSeverity.MAJOR
            elif severity == ConstraintSeverity.MAJOR:
                severity = ConstraintSeverity.MINOR
        
        return severity
    
    def _determine_constraint_confidence(self,
                                       sentence: str,
                                       constraint_type: ConstraintType,
                                       pattern_type: str) -> float:
        """Determine confidence in constraint extraction"""
        confidence = 0.7  # Base confidence
        
        # Adjust based on constraint type
        type_confidence = {
            ConstraintType.TEMPORAL: 0.8,
            ConstraintType.CHARACTER: 0.7,
            ConstraintType.CAUSAL: 0.6,
            ConstraintType.LOGICAL: 0.9,
            ConstraintType.PHYSICAL: 0.8,
            ConstraintType.SOCIAL: 0.6,
            ConstraintType.WORLD: 0.7
        }
        
        confidence *= type_confidence.get(constraint_type, 0.7)
        
        # Adjust based on sentence clarity
        sentence_lower = sentence.lower()
        
        # Clear indicators increase confidence
        clear_indicators = ['must', 'cannot', 'never', 'always', 'requires', 'needs']
        if any(indicator in sentence_lower for indicator in clear_indicators):
            confidence *= 1.2
        
        # Vague indicators decrease confidence
        vague_indicators = ['maybe', 'perhaps', 'could', 'might', 'possibly']
        if any(indicator in sentence_lower for indicator in vague_indicators):
            confidence *= 0.8
        
        # Cap confidence
        confidence = min(max(confidence, 0.1), 1.0)
        
        return confidence
    
    async def _check_constraint_violations(self,
                                          evidence: List[Dict[str, Any]],
                                          constraints: List[NarrativeConstraint],
                                          character_analysis: Dict[str, Any]) -> List[ConstraintViolation]:
        """Check for constraint violations in evidence"""
        violations = []
        
        # Group constraints by type for efficient checking
        constraints_by_type = defaultdict(list)
        for constraint in constraints:
            constraints_by_type[constraint.constraint_type].append(constraint)
        
        # Check temporal constraints
        temporal_violations = await self._check_temporal_constraints(
            evidence, constraints_by_type.get(ConstraintType.TEMPORAL, [])
        )
        violations.extend(temporal_violations)
        
        # Check character constraints
        character_violations = await self._check_character_constraints(
            evidence, constraints_by_type.get(ConstraintType.CHARACTER, []), character_analysis
        )
        violations.extend(character_violations)
        
        # Check causal constraints
        causal_violations = await self._check_causal_constraints(
            evidence, constraints_by_type.get(ConstraintType.CAUSAL, [])
        )
        violations.extend(causal_violations)
        
        # Check logical constraints
        logical_violations = await self._check_logical_constraints(
            evidence, constraints_by_type.get(ConstraintType.LOGICAL, [])
        )
        violations.extend(logical_violations)
        
        # Check physical constraints
        physical_violations = await self._check_physical_constraints(
            evidence, constraints_by_type.get(ConstraintType.PHYSICAL, [])
        )
        violations.extend(physical_violations)
        
        # Check world constraints
        world_violations = await self._check_world_constraints(
            evidence, constraints_by_type.get(ConstraintType.WORLD, [])
        )
        violations.extend(world_violations)
        
        logger.info(f"Found {len(violations)} constraint violations")
        return violations
    
    async def _check_temporal_constraints(self,
                                        evidence: List[Dict[str, Any]],
                                        temporal_constraints: List[NarrativeConstraint]) -> List[ConstraintViolation]:
        """Check temporal constraints"""
        violations = []
        
        if not temporal_constraints:
            return violations
        
        # Extract events with temporal information
        events = []
        for ev in evidence:
            if hasattr(ev, 'metadata') and 'temporal_cues' in ev.metadata:
                events.append({
                    'text': ev.text if hasattr(ev, 'text') else str(ev),
                    'temporal_cues': ev.metadata['temporal_cues'],
                    'position': ev.position if hasattr(ev, 'position') else (0, 0),
                    'chunk_id': ev.chunk_id if hasattr(ev, 'chunk_id') else 'unknown'
                })
        
        # Check each constraint
        for constraint in temporal_constraints:
            for condition in constraint.conditions:
                if condition.get('type') == 'temporal_sequence':
                    event1 = condition.get('event1')
                    event2 = condition.get('event2')
                    relation = condition.get('relation')
                    
                    # Find events matching the constraint
                    matching_events1 = self._find_events_matching_pattern(events, event1)
                    matching_events2 = self._find_events_matching_pattern(events, event2)
                    
                    if matching_events1 and matching_events2:
                        # Check if temporal sequence is violated
                        for ev1 in matching_events1:
                            for ev2 in matching_events2:
                                if ev1['chunk_id'] != ev2['chunk_id']:
                                    # Check positions (simplified check)
                                    pos1 = ev1['position'][0] if isinstance(ev1['position'], tuple) else ev1['position']
                                    pos2 = ev2['position'][0] if isinstance(ev2['position'], tuple) else ev2['position']
                                    
                                    if relation == 'before' and pos1 > pos2:
                                        # Violation: event1 should come before event2, but comes after
                                        violation_id = f"temp_viol_{constraint.constraint_id}_{hash(str(ev1) + str(ev2)) % 10000}"
                                        
                                        violation = ConstraintViolation(
                                            violation_id=violation_id,
                                            constraint_id=constraint.constraint_id,
                                            violation_type=ContradictionType.TEMPORAL,
                                            description=f"Temporal sequence violation: {event1} should come {relation} {event2}, but order is reversed",
                                            evidence=[
                                                {"text": ev1['text'], "type": "violating_event"},
                                                {"text": ev2['text'], "type": "violating_event"}
                                            ],
                                            severity=constraint.severity,
                                            confidence=constraint.confidence * 0.8,
                                            location=(ev1['chunk_id'], ev1['position']),
                                            repair_suggestions=[
                                                f"Re-order events so that {event1} comes {relation} {event2}",
                                                f"Adjust temporal markers to reflect correct sequence",
                                                f"Add explicit time indicators to clarify sequence"
                                            ],
                                            metadata={
                                                "event1": event1,
                                                "event2": event2,
                                                "expected_relation": relation,
                                                "actual_relation": "after",
                                                "constraint_description": constraint.description
                                            }
                                        )
                                        
                                        violations.append(violation)
        
        return violations
    
    async def _check_character_constraints(self,
                                          evidence: List[Dict[str, Any]],
                                          character_constraints: List[NarrativeConstraint],
                                          character_analysis: Dict[str, Any]) -> List[ConstraintViolation]:
        """Check character constraints"""
        violations = []
        
        if not character_constraints:
            return violations
        
        # Extract character mentions from evidence
        character_mentions = defaultdict(list)
        for ev in evidence:
            if hasattr(ev, 'text'):
                text = ev.text
            elif isinstance(ev, dict) and 'text' in ev:
                text = ev['text']
            else:
                continue
            
            # Simple character name extraction
            # In production, use the character tracker
            for constraint in character_constraints:
                for condition in constraint.conditions:
                    if 'character' in condition:
                        char_name = condition['character']
                        if char_name.lower() in text.lower():
                            character_mentions[char_name].append({
                                'text': text,
                                'position': ev.position if hasattr(ev, 'position') else (0, len(text)),
                                'chunk_id': ev.chunk_id if hasattr(ev, 'chunk_id') else 'unknown'
                            })
        
        # Check each constraint
        for constraint in character_constraints:
            for condition in constraint.conditions:
                if condition.get('type') == 'character_trait':
                    character = condition.get('character')
                    trait = condition.get('trait')
                    quantifier = condition.get('quantifier', 'always')
                    
                    # Check character mentions for trait violations
                    mentions = character_mentions.get(character, [])
                    for mention in mentions:
                        mention_text = mention['text'].lower()
                        
                        # Check for trait violation
                        # This is simplified - in production, use more sophisticated trait checking
                        trait_keywords = self._get_trait_keywords(trait)
                        has_trait = any(keyword in mention_text for keyword in trait_keywords)
                        
                        if quantifier == 'always' and not has_trait:
                            # Character should always exhibit trait, but doesn't
                            violation_id = f"char_viol_{constraint.constraint_id}_{hash(mention['text']) % 10000}"
                            
                            violation = ConstraintViolation(
                                violation_id=violation_id,
                                constraint_id=constraint.constraint_id,
                                violation_type=ContradictionType.CHARACTER,
                                description=f"Character trait violation: {character} should {quantifier} be {trait}, but isn't in this context",
                                evidence=[
                                    {"text": mention['text'], "type": "violating_context"},
                                    {"text": constraint.source_text, "type": "constraint_source"}
                                ],
                                severity=constraint.severity,
                                confidence=constraint.confidence * 0.7,
                                location=(mention['chunk_id'], mention['position']),
                                repair_suggestions=[
                                    f"Adjust {character}'s behavior to be consistent with {trait} trait",
                                    f"Add internal monologue or justification for deviation from trait",
                                    f"Modify the scene to better align with character's established traits"
                                ],
                                metadata={
                                    "character": character,
                                    "expected_trait": trait,
                                    "quantifier": quantifier,
                                    "context": mention['text'],
                                    "constraint_description": constraint.description
                                }
                            )
                            
                            violations.append(violation)
                        
                        elif quantifier == 'never' and has_trait:
                            # Character should never exhibit trait, but does
                            violation_id = f"char_viol_{constraint.constraint_id}_{hash(mention['text']) % 10000}"
                            
                            violation = ConstraintViolation(
                                violation_id=violation_id,
                                constraint_id=constraint.constraint_id,
                                violation_type=ContradictionType.CHARACTER,
                                description=f"Character trait violation: {character} should {quantifier} be {trait}, but exhibits it in this context",
                                evidence=[
                                    {"text": mention['text'], "type": "violating_context"},
                                    {"text": constraint.source_text, "type": "constraint_source"}
                                ],
                                severity=constraint.severity,
                                confidence=constraint.confidence * 0.7,
                                location=(mention['chunk_id'], mention['position']),
                                repair_suggestions=[
                                    f"Remove or modify {character}'s behavior that contradicts {trait} prohibition",
                                    f"Add explanation for why character exhibits {trait} despite established constraint",
                                    f"Consider if this represents character development or temporary circumstance"
                                ],
                                metadata={
                                    "character": character,
                                    "prohibited_trait": trait,
                                    "quantifier": quantifier,
                                    "context": mention['text'],
                                    "constraint_description": constraint.description
                                }
                            )
                            
                            violations.append(violation)
        
        return violations
    
    def _get_trait_keywords(self, trait: str) -> List[str]:
        """Get keywords associated with a trait"""
        trait_map = {
            'brave': ['brave', 'courageous', 'fearless', 'heroic', 'bold'],
            'cowardly': ['cowardly', 'afraid', 'fearful', 'timid', 'scared'],
            'intelligent': ['smart', 'intelligent', 'clever', 'wise', 'knowledgeable'],
            'kind': ['kind', 'compassionate', 'gentle', 'caring', 'benevolent'],
            'cruel': ['cruel', 'mean', 'malicious', 'vicious', 'sadistic'],
            'honest': ['honest', 'truthful', 'sincere', 'forthright', 'candid'],
            'deceitful': ['deceitful', 'dishonest', 'lying', 'duplicitous', 'fraudulent'],
            'loyal': ['loyal', 'faithful', 'devoted', 'dedicated', 'steadfast'],
            'treacherous': ['treacherous', 'disloyal', 'traitorous', 'perfidious', 'unfaithful']
        }
        
        return trait_map.get(trait.lower(), [trait.lower()])
    
    async def _check_causal_constraints(self,
                                       evidence: List[Dict[str, Any]],
                                       causal_constraints: List[NarrativeConstraint]) -> List[ConstraintViolation]:
        """Check causal constraints"""
        violations = []
        
        if not causal_constraints:
            return violations
        
        # Simplified causal constraint checking
        # In production, implement more sophisticated causal reasoning
        
        for constraint in causal_constraints:
            for condition in constraint.conditions:
                if condition.get('type') == 'causation':
                    cause = condition.get('cause')
                    effect = condition.get('effect')
                    
                    # Find evidence of cause and effect
                    cause_evidence = []
                    effect_evidence = []
                    
                    for ev in evidence:
                        if hasattr(ev, 'text'):
                            text = ev.text.lower()
                        elif isinstance(ev, dict) and 'text' in ev:
                            text = ev['text'].lower()
                        else:
                            continue
                        
                        if cause.lower() in text:
                            cause_evidence.append(ev)
                        
                        if effect.lower() in text:
                            effect_evidence.append(ev)
                    
                    # Check if cause occurs without effect
                    if cause_evidence and not effect_evidence:
                        # Cause mentioned but effect never occurs
                        violation_id = f"causal_viol_{constraint.constraint_id}_{hash(str(cause_evidence)) % 10000}"
                        
                        violation = ConstraintViolation(
                            violation_id=violation_id,
                            constraint_id=constraint.constraint_id,
                            violation_type=ContradictionType.CAUSAL,
                            description=f"Causal constraint violation: {cause} should cause {effect}, but effect doesn't occur",
                            evidence=[
                                {"text": cause_evidence[0].text if hasattr(cause_evidence[0], 'text') else str(cause_evidence[0]), 
                                 "type": "cause_without_effect"}
                            ],
                            severity=constraint.severity,
                            confidence=constraint.confidence * 0.6,
                            location=(cause_evidence[0].chunk_id if hasattr(cause_evidence[0], 'chunk_id') else 'unknown', 
                                     cause_evidence[0].position if hasattr(cause_evidence[0], 'position') else (0, 0)),
                            repair_suggestions=[
                                f"Add occurrence of {effect} following {cause}",
                                f"Explain why {effect} doesn't occur despite {cause}",
                                f"Modify or remove the causal constraint if it's not intended"
                            ],
                            metadata={
                                "cause": cause,
                                "effect": effect,
                                "cause_evidence_count": len(cause_evidence),
                                "effect_evidence_count": 0,
                                "constraint_description": constraint.description
                            }
                        )
                        
                        violations.append(violation)
        
        return violations
    
    async def _check_logical_constraints(self,
                                       evidence: List[Dict[str, Any]],
                                       logical_constraints: List[NarrativeConstraint]) -> List[ConstraintViolation]:
        """Check logical constraints"""
        violations = []
        
        if not logical_constraints:
            return violations
        
        # Simplified logical constraint checking
        # In production, implement formal logic checking
        
        for constraint in logical_constraints:
            for condition in constraint.conditions:
                if condition.get('type') == 'contradiction':
                    element1 = condition.get('element1', '')
                    element2 = condition.get('element2', '')
                    
                    # Check if both contradictory elements appear together
                    both_present = False
                    contradiction_evidence = []
                    
                    for ev in evidence:
                        if hasattr(ev, 'text'):
                            text = ev.text.lower()
                        elif isinstance(ev, dict) and 'text' in ev:
                            text = ev['text'].lower()
                        else:
                            continue
                        
                        if element1.lower() in text and element2.lower() in text:
                            both_present = True
                            contradiction_evidence.append(ev)
                    
                    if both_present:
                        # Contradictory elements appear together
                        violation_id = f"logic_viol_{constraint.constraint_id}_{hash(str(contradiction_evidence)) % 10000}"
                        
                        violation = ConstraintViolation(
                            violation_id=violation_id,
                            constraint_id=constraint.constraint_id,
                            violation_type=ContradictionType.LOGICAL,
                            description=f"Logical contradiction: {element1} and {element2} cannot both be true, but appear together",
                            evidence=[
                                {"text": ev.text if hasattr(ev, 'text') else str(ev), 
                                 "type": "contradiction_evidence"}
                                for ev in contradiction_evidence[:2]  # Limit to first 2
                            ],
                            severity=constraint.severity,
                            confidence=constraint.confidence * 0.9,
                            location=(contradiction_evidence[0].chunk_id if hasattr(contradiction_evidence[0], 'chunk_id') else 'unknown', 
                                     contradiction_evidence[0].position if hasattr(contradiction_evidence[0], 'position') else (0, 0)),
                            repair_suggestions=[
                                f"Remove or modify reference to {element1} or {element2} to eliminate contradiction",
                                f"Add explanation for apparent contradiction",
                                f"Clarify context to show elements don't actually contradict"
                            ],
                            metadata={
                                "contradictory_element1": element1,
                                "contradictory_element2": element2,
                                "constraint_description": constraint.description
                            }
                        )
                        
                        violations.append(violation)
        
        return violations
    
    async def _check_physical_constraints(self,
                                        evidence: List[Dict[str, Any]],
                                        physical_constraints: List[NarrativeConstraint]) -> List[ConstraintViolation]:
        """Check physical constraints"""
        violations = []
        
        if not physical_constraints:
            return violations
        
        # Simplified physical constraint checking
        for constraint in physical_constraints:
            for condition in constraint.conditions:
                if condition.get('type') == 'barrier':
                    subject = condition.get('subject', '')
                    barrier = condition.get('barrier', '')
                    
                    # Check for violations of barrier constraint
                    for ev in evidence:
                        if hasattr(ev, 'text'):
                            text = ev.text.lower()
                        elif isinstance(ev, dict) and 'text' in ev:
                            text = ev['text'].lower()
                        else:
                            continue
                        
                        # Check if subject passes through barrier
                        if (subject.lower() in text and barrier.lower() in text and 
                            any(word in text for word in ['through', 'pass', 'cross', 'go'])):
                            
                            violation_id = f"physical_viol_{constraint.constraint_id}_{hash(text) % 10000}"
                            
                            violation = ConstraintViolation(
                                violation_id=violation_id,
                                constraint_id=constraint.constraint_id,
                                violation_type=ContradictionType.FACTUAL,
                                description=f"Physical constraint violation: {subject} cannot pass through {barrier}, but does",
                                evidence=[
                                    {"text": text, "type": "violating_action"}
                                ],
                                severity=constraint.severity,
                                confidence=constraint.confidence * 0.8,
                                location=(ev.chunk_id if hasattr(ev, 'chunk_id') else 'unknown', 
                                         ev.position if hasattr(ev, 'position') else (0, 0)),
                                repair_suggestions=[
                                    f"Remove or modify action of {subject} passing through {barrier}",
                                    f"Add explanation for how {subject} bypasses {barrier}",
                                    f"Modify physical constraint if it's not absolute"
                                ],
                                metadata={
                                    "subject": subject,
                                    "barrier": barrier,
                                    "action": "passing through",
                                    "constraint_description": constraint.description
                                }
                            )
                            
                            violations.append(violation)
        
        return violations
    
    async def _check_world_constraints(self,
                                     evidence: List[Dict[str, Any]],
                                     world_constraints: List[NarrativeConstraint]) -> List[ConstraintViolation]:
        """Check world rules constraints"""
        violations = []
        
        if not world_constraints:
            return violations
        
        # Simplified world constraint checking
        for constraint in world_constraints:
            for condition in constraint.conditions:
                if condition.get('type') == 'world_regularity':
                    event = condition.get('event', '')
                    location = condition.get('location', '')
                    regularity = condition.get('regularity', 'always')  # always or never
                    
                    # Check for violations
                    for ev in evidence:
                        if hasattr(ev, 'text'):
                            text = ev.text.lower()
                        elif isinstance(ev, dict) and 'text' in ev:
                            text = ev['text'].lower()
                        else:
                            continue
                        
                        # Check if event occurs in location against regularity
                        event_in_text = event.lower() in text
                        location_in_text = location.lower() in text if location else True
                        
                        if event_in_text and location_in_text:
                            if regularity == 'never':
                                # Event should never happen in location, but does
                                violation_id = f"world_viol_{constraint.constraint_id}_{hash(text) % 10000}"
                                
                                violation = ConstraintViolation(
                                    violation_id=violation_id,
                                    constraint_id=constraint.constraint_id,
                                    violation_type=ContradictionType.FACTUAL,
                                    description=f"World rule violation: {event} should {regularity} happen in {location}, but does",
                                    evidence=[
                                        {"text": text, "type": "violating_event"}
                                    ],
                                    severity=constraint.severity,
                                    confidence=constraint.confidence * 0.7,
                                    location=(ev.chunk_id if hasattr(ev, 'chunk_id') else 'unknown', 
                                             ev.position if hasattr(ev, 'position') else (0, 0)),
                                    repair_suggestions=[
                                        f"Move {event} to different location",
                                        f"Modify world rule to allow {event} in {location}",
                                        f"Add special circumstances explaining exception to rule"
                                    ],
                                    metadata={
                                        "event": event,
                                        "location": location,
                                        "regularity": regularity,
                                        "constraint_description": constraint.description
                                    }
                                )
                                
                                violations.append(violation)
        
        return violations
    
    def _find_events_matching_pattern(self, events: List[Dict[str, Any]], pattern: str) -> List[Dict[str, Any]]:
        """Find events matching a pattern"""
        matching_events = []
        
        for event in events:
            if pattern.lower() in event['text'].lower():
                matching_events.append(event)
        
        return matching_events
    
    def _calculate_consistency_metrics(self, violations: List[ConstraintViolation]) -> Dict[str, Any]:
        """Calculate consistency metrics from violations"""
        if not violations:
            return {
                "consistency_score": 1.0,
                "severity_breakdown": {},
                "type_breakdown": {},
                "average_confidence": 0.0,
                "violation_density": 0.0
            }
        
        # Severity breakdown
        severity_counts = defaultdict(int)
        severity_scores = {
            ConstraintSeverity.CRITICAL: 1.0,
            ConstraintSeverity.MAJOR: 0.7,
            ConstraintSeverity.MINOR: 0.3,
            ConstraintSeverity.WARNING: 0.1
        }
        
        # Type breakdown
        type_counts = defaultdict(int)
        
        # Calculate weighted violation score
        total_weighted_score = 0.0
        total_confidence = 0.0
        
        for violation in violations:
            severity_counts[violation.severity] += 1
            type_counts[violation.violation_type] += 1
            
            severity_weight = severity_scores.get(violation.severity, 0.5)
            weighted_score = severity_weight * violation.confidence
            total_weighted_score += weighted_score
            
            total_confidence += violation.confidence
        
        # Calculate consistency score (inverse of violation score)
        max_violations = len(violations) * 1.0  # Maximum possible weighted score
        if max_violations > 0:
            violation_score = total_weighted_score / max_violations
            consistency_score = 1.0 - violation_score
        else:
            consistency_score = 1.0
        
        # Normalize consistency score
        consistency_score = max(0.0, min(1.0, consistency_score))
        
        # Calculate average confidence
        avg_confidence = total_confidence / len(violations) if violations else 0.0
        
        metrics = {
            "consistency_score": consistency_score,
            "violation_count": len(violations),
            "severity_breakdown": {k.value: v for k, v in severity_counts.items()},
            "type_breakdown": {k.value: v for k, v in type_counts.items()},
            "average_confidence": avg_confidence,
            "weighted_violation_score": total_weighted_score,
            "most_common_violation_type": max(type_counts.items(), key=lambda x: x[1])[0].value if type_counts else "none"
        }
        
        return metrics
    
    def _count_constraints_by_type(self, constraints: List[NarrativeConstraint]) -> Dict[str, int]:
        """Count constraints by type"""
        counts = defaultdict(int)
        
        for constraint in constraints:
            counts[constraint.constraint_type.value] += 1
        
        return dict(counts)
    
    def _count_violations_by_type(self, violations: List[ConstraintViolation]) -> Dict[str, int]:
        """Count violations by type"""
        counts = defaultdict(int)
        
        for violation in violations:
            counts[violation.violation_type.value] += 1
        
        return dict(counts)
    
    def _get_most_severe_violations(self, violations: List[ConstraintViolation], limit: int = 5) -> List[Dict[str, Any]]:
        """Get most severe violations"""
        if not violations:
            return []
        
        # Sort by severity (critical first) and confidence
        severity_order = {
            ConstraintSeverity.CRITICAL: 4,
            ConstraintSeverity.MAJOR: 3,
            ConstraintSeverity.MINOR: 2,
            ConstraintSeverity.WARNING: 1
        }
        
        sorted_violations = sorted(
            violations,
            key=lambda v: (severity_order.get(v.severity, 0), v.confidence),
            reverse=True
        )[:limit]
        
        return [v.to_dict() for v in sorted_violations]
    
    def _generate_repair_suggestions(self, violations: List[ConstraintViolation]) -> List[str]:
        """Generate overall repair suggestions"""
        if not violations:
            return ["No violations found. Narrative is consistent."]
        
        suggestions = []
        
        # Group violations by type
        violations_by_type = defaultdict(list)
        for violation in violations:
            violations_by_type[violation.violation_type].append(violation)
        
        # Generate type-specific suggestions
        for violation_type, type_violations in violations_by_type.items():
            if violation_type == ContradictionType.TEMPORAL:
                suggestions.append(f"Review and adjust temporal sequence of {len(type_violations)} events")
            elif violation_type == ContradictionType.CHARACTER:
                suggestions.append(f"Ensure character consistency for {len(type_violations)} character-related issues")
            elif violation_type == ContradictionType.CAUSAL:
                suggestions.append(f"Check causal relationships for {len(type_violations)} logical inconsistencies")
            elif violation_type == ContradictionType.LOGICAL:
                suggestions.append(f"Resolve {len(type_violations)} logical contradictions")
            elif violation_type == ContradictionType.FACTUAL:
                suggestions.append(f"Correct {len(type_violations)} factual inconsistencies")
        
        # Add general suggestions
        suggestions.append("Review all constraint violations in detail")
        suggestions.append("Consider if some violations represent intentional narrative devices")
        suggestions.append("Balance consistency with narrative creativity and development")
        
        return suggestions
    
    def get_constraint_summary(self) -> Dict[str, Any]:
        """Get summary of all constraints"""
        return {
            "total_constraints": len(self.constraints),
            "constraints_by_type": self._count_constraints_by_type(list(self.constraints.values())),
            "total_violations": len(self.violations),
            "violations_by_type": self._count_violations_by_type(list(self.violations.values())),
            "most_common_constraint_type": max(
                self._count_constraints_by_type(list(self.constraints.values())).items(),
                key=lambda x: x[1]
            )[0] if self.constraints else "none"
        }
    
    def clear_constraints(self):
        """Clear all constraints and violations"""
        self.constraints.clear()
        self.violations.clear()
        self.cache.clear()
        logger.info("All constraints and violations cleared")