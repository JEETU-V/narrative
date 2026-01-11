"""
Detects plot holes and inconsistencies in narrative structure.
"""

import re
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass
from collections import defaultdict
import spacy
from spacy.tokens import Doc, Span
import networkx as nx
from enum import Enum

class PlotHoleType(Enum):
    """Types of plot holes."""
    TIMELINE = "timeline_inconsistency"
    CHARACTER = "character_inconsistency"
    LOGIC = "logical_inconsistency"
    MOTIVATION = "motivation_gap"
    KNOWLEDGE = "knowledge_inconsistency"
    CAUSALITY = "causality_break"
    RESOLUTION = "unresolved_subplot"

@dataclass
class PlotHole:
    """A detected plot hole."""
    id: str
    hole_type: PlotHoleType
    description: str
    location: Tuple[int, int]
    severity: str  # low, medium, high, critical
    evidence: List[str]
    characters_involved: List[str]
    suggested_fixes: List[str]
    confidence: float
    
    def __str__(self):
        return f"{self.hole_type.value.upper()}: {self.description}"

class PlotHoleDetector:
    """Detects plot holes in narrative text."""
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.nlp = spacy.load(spacy_model)
        
        # Knowledge bases for consistency checking
        self.common_knowledge = self._load_common_knowledge()
        self.plot_patterns = self._initialize_plot_patterns()
        
        # Tracking state
        self.characters = {}
        self.locations = set()
        self.timeline = []
        self.plot_points = []
        
    def _load_common_knowledge(self) -> Dict:
        """Load common knowledge for consistency checking."""
        return {
            'physical_laws': {
                'gravity': 'Objects fall downward unless supported',
                'time': 'Time moves forward linearly',
                'biology': 'Living beings need food, water, and rest',
                'physics': 'Objects cannot be in two places at once'
            },
            'common_sense': {
                'travel_time': 'Travel takes time proportional to distance',
                'communication': 'Information travels at finite speed',
                'resources': 'Resources are finite and deplete with use'
            }
        }
    
    def _initialize_plot_patterns(self) -> Dict:
        """Initialize common plot patterns for detection."""
        return {
            'setup_payoff': {
                'description': 'Elements introduced should be used or resolved',
                'check': self._check_setup_payoff
            },
            'character_consistency': {
                'description': 'Characters should act consistently with their traits',
                'check': self._check_character_consistency
            },
            'timeline_consistency': {
                'description': 'Events should occur in logical temporal order',
                'check': self._check_timeline_consistency
            },
            'causal_chains': {
                'description': 'Events should have causes and effects',
                'check': self._check_causal_chains
            },
            'knowledge_distribution': {
                'description': 'Characters should know only what they could know',
                'check': self._check_knowledge_distribution
            }
        }
    
    def analyze_plot(self, text: str) -> Dict[str, Any]:
        """
        Analyze plot for holes and inconsistencies.
        
        Args:
            text: Narrative text to analyze
        
        Returns:
            Analysis results with detected plot holes
        """
        # Reset state
        self.characters = {}
        self.locations = set()
        self.timeline = []
        self.plot_points = []
        
        # Extract plot elements
        self._extract_plot_elements(text)
        
        # Run all plot hole checks
        plot_holes = []
        
        for pattern_name, pattern_info in self.plot_patterns.items():
            holes = pattern_info['check'](text)
            plot_holes.extend(holes)
        
        # Additional comprehensive checks
        comprehensive_holes = self._run_comprehensive_checks(text)
        plot_holes.extend(comprehensive_holes)
        
        # Calculate overall plot health score
        health_score = self._calculate_plot_health(plot_holes, text)
        
        return {
            'plot_holes': plot_holes,
            'health_score': health_score,
            'character_count': len(self.characters),
            'location_count': len(self.locations),
            'plot_point_count': len(self.plot_points),
            'summary': self._generate_summary(plot_holes, health_score)
        }
    
    def _extract_plot_elements(self, text: str):
        """Extract plot elements from text."""
        doc = self.nlp(text)
        
        # Extract characters
        for ent in doc.ents:
            if ent.label_ == 'PERSON':
                if ent.text not in self.characters:
                    self.characters[ent.text] = {
                        'mentions': [],
                        'actions': [],
                        'traits': set(),
                        'knowledge': set(),
                        'locations': set()
                    }
                self.characters[ent.text]['mentions'].append(
                    (ent.start_char, ent.end_char)
                )
        
        # Extract locations
        for ent in doc.ents:
            if ent.label_ in ['GPE', 'LOC', 'FAC']:
                self.locations.add(ent.text)
        
        # Extract plot points (major events)
        sentences = list(doc.sents)
        for i, sent in enumerate(sentences):
            # Simple heuristic for plot points: sentences with action verbs
            has_action = any(token.pos_ == 'VERB' and token.dep_ == 'ROOT' 
                           for token in sent)
            has_character = any(ent.label_ == 'PERSON' for ent in sent.ents)
            
            if has_action and has_character:
                self.plot_points.append({
                    'sentence': sent.text,
                    'position': i,
                    'characters': [ent.text for ent in sent.ents 
                                  if ent.label_ == 'PERSON'],
                    'location': next((ent.text for ent in sent.ents 
                                    if ent.label_ in ['GPE', 'LOC', 'FAC']), None)
                })
    
    def _check_setup_payoff(self, text: str) -> List[PlotHole]:
        """Check for setups without payoffs."""
        holes = []
        
        # Extract elements that seem like setups
        setups = self._find_setups(text)
        
        # Check if setups have payoffs
        for setup in setups:
            if not self._has_payoff(setup, text):
                hole = PlotHole(
                    id=f"setup_{len(holes)}",
                    hole_type=PlotHoleType.RESOLUTION,
                    description=f"Unresolved setup: {setup['element']}",
                    location=setup['location'],
                    severity='medium',
                    evidence=[setup['context']],
                    characters_involved=setup.get('characters', []),
                    suggested_fixes=[
                        f"Add payoff for '{setup['element']}'",
                        f"Remove the setup if not needed",
                        f"Connect to existing plot elements"
                    ],
                    confidence=0.7
                )
                holes.append(hole)
        
        return holes
    
    def _find_setups(self, text: str) -> List[Dict]:
        """Find potential setup elements in text."""
        setups = []
        doc = self.nlp(text)
        
        # Patterns that often indicate setups
        setup_patterns = [
            r'(introduced|shown|revealed) (?:a |an |the )?(.+?) that',
            r'(mysterious|strange|curious) (.+?) that',
            r'(promised|vowed|swore) to (.+?)',
            r'(hinted at|suggested) (.+?)'
        ]
        
        for sent in doc.sents:
            sent_text = sent.text
            sent_start = sent.start_char
            
            for pattern in setup_patterns:
                matches = re.finditer(pattern, sent_text, re.IGNORECASE)
                for match in matches:
                    if len(match.groups()) >= 2:
                        element = match.group(2)
                        setups.append({
                            'element': element,
                            'context': sent_text,
                            'location': (sent_start, sent.end_char),
                            'characters': [ent.text for ent in sent.ents 
                                          if ent.label_ == 'PERSON']
                        })
        
        return setups
    
    def _has_payoff(self, setup: Dict, text: str) -> bool:
        """Check if a setup has a payoff later in the text."""
        # Simple keyword matching for now
        setup_element = setup['element'].lower()
        setup_end = setup['location'][1]
        
        # Look for the element in text after setup
        remaining_text = text[setup_end:]
        
        # Check if element is mentioned again with resolution words
        resolution_indicators = ['resolved', 'explained', 'revealed', 'discovered',
                                'understood', 'completed', 'finished', 'answered']
        
        for indicator in resolution_indicators:
            if indicator in remaining_text.lower() and setup_element in remaining_text.lower():
                return True
        
        return False
    
    def _check_character_consistency(self, text: str) -> List[PlotHole]:
        """Check for character inconsistencies."""
        holes = []
        
        if not self.characters:
            return holes
        
        # Track character traits and actions
        character_traits = defaultdict(set)
        character_actions = defaultdict(list)
        
        doc = self.nlp(text)
        
        for sent in doc.sents:
            # Extract character actions in this sentence
            characters_in_sent = [ent.text for ent in sent.ents 
                                 if ent.label_ == 'PERSON']
            
            for char in characters_in_sent:
                # Extract actions
                actions = [token.lemma_ for token in sent 
                          if token.head.text == char and token.pos_ == 'VERB']
                if actions:
                    character_actions[char].extend(actions)
                
                # Extract traits (adjectives describing character)
                traits = [token.text for token in sent 
                         if token.head.text == char and token.pos_ == 'ADJ']
                if traits:
                    character_traits[char].update(traits)
        
        # Check for inconsistencies
        for char, traits in character_traits.items():
            actions = character_actions.get(char, [])
            
            # Check if actions contradict traits
            for trait in traits:
                inconsistent_actions = self._get_inconsistent_actions(trait, actions)
                if inconsistent_actions:
                    hole = PlotHole(
                        id=f"character_{len(holes)}",
                        hole_type=PlotHoleType.CHARACTER,
                        description=f"Character '{char}' acts inconsistently with trait '{trait}'",
                        location=(0, 100),  # Simplified
                        severity='medium',
                        evidence=[f"Trait: {trait}", f"Inconsistent actions: {inconsistent_actions}"],
                        characters_involved=[char],
                        suggested_fixes=[
                            f"Adjust actions to be consistent with '{trait}'",
                            f"Modify trait description",
                            f"Add explanation for unusual behavior"
                        ],
                        confidence=0.6
                    )
                    holes.append(hole)
        
        return holes
    
    def _get_inconsistent_actions(self, trait: str, actions: List[str]) -> List[str]:
        """Get actions inconsistent with a trait."""
        # Simplified inconsistency mapping
        inconsistency_map = {
            'brave': ['flee', 'hide', 'cower', 'retreat'],
            'honest': ['lie', 'deceive', 'cheat', 'steal'],
            'kind': ['hurt', 'harm', 'insult', 'attack'],
            'intelligent': ['forget', 'ignore', 'overlook', 'misunderstand'],
            'cautious': ['rush', 'risk', 'gamble', 'dare']
        }
        
        trait_lower = trait.lower()
        inconsistent = []
        
        for mapped_trait, bad_actions in inconsistency_map.items():
            if mapped_trait in trait_lower:
                for action in actions:
                    if action in bad_actions:
                        inconsistent.append(action)
        
        return inconsistent
    
    def _check_timeline_consistency(self, text: str) -> List[PlotHole]:
        """Check for timeline inconsistencies."""
        holes = []
        
        # Extract temporal expressions
        time_expressions = self._extract_time_expressions(text)
        
        # Check for contradictions
        for i, time1 in enumerate(time_expressions):
            for j, time2 in enumerate(time_expressions[i+1:], i+1):
                if self._are_times_contradictory(time1, time2, text):
                    hole = PlotHole(
                        id=f"timeline_{len(holes)}",
                        hole_type=PlotHoleType.TIMELINE,
                        description="Timeline inconsistency detected",
                        location=(time1['start'], time2['end']),
                        severity='high',
                        evidence=[
                            f"Time 1: {time1['text']}",
                            f"Time 2: {time2['text']}"
                        ],
                        characters_involved=[],
                        suggested_fixes=[
                            "Adjust timing of events",
                            "Add transitional text",
                            "Clarify temporal relationships"
                        ],
                        confidence=0.8
                    )
                    holes.append(hole)
        
        return holes
    
    def _extract_time_expressions(self, text: str) -> List[Dict]:
        """Extract time expressions from text."""
        time_expressions = []
        
        # Simple time pattern matching
        time_patterns = [
            r'\d{1,2}:\d{2}',
            r'\d{1,2} (?:am|pm|AM|PM)',
            r'(?:in the )?(morning|afternoon|evening|night)',
            r'(?:the )?(next|following|previous|earlier) (?:day|week|month|year)',
            r'(?:a|an) (?:hour|day|week|month|year) (?:later|earlier|before|after)'
        ]
        
        for pattern in time_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                time_expressions.append({
                    'text': match.group(),
                    'start': match.start(),
                    'end': match.end()
                })
        
        return time_expressions
    
    def _are_times_contradictory(self, time1: Dict, time2: Dict, 
                               text: str) -> bool:
        """Check if two time expressions are contradictory."""
        # Simplified check: if they refer to same period but are incompatible
        text_between = text[time1['end']:time2['start']]
        
        # Check for sequence markers that might resolve contradiction
        sequence_markers = ['then', 'next', 'after', 'later', 'subsequently',
                          'meanwhile', 'simultaneously', 'at the same time']
        
        has_sequence_marker = any(marker in text_between.lower() 
                                 for marker in sequence_markers)
        
        if has_sequence_marker:
            return False
        
        # Check if times are clearly contradictory
        time1_text = time1['text'].lower()
        time2_text = time2['text'].lower()
        
        # Simple contradictions
        contradictions = [
            ('morning', 'night'),
            ('day', 'night'),
            ('am', 'pm'),
            ('earlier', 'later'),
            ('before', 'after')
        ]
        
        for contra1, contra2 in contradictions:
            if (contra1 in time1_text and contra2 in time2_text) or \
               (contra2 in time1_text and contra1 in time2_text):
                return True
        
        return False
    
    def _check_causal_chains(self, text: str) -> List[PlotHole]:
        """Check for broken causal chains."""
        holes = []
        
        # Extract cause-effect relationships
        causal_pairs = self._extract_causal_pairs(text)
        
        # Check for effects without causes
        for effect, causes in causal_pairs.items():
            if not causes:
                hole = PlotHole(
                    id=f"causal_{len(holes)}",
                    hole_type=PlotHoleType.CAUSALITY,
                    description=f"Effect without clear cause: {effect}",
                    location=(0, 100),  # Simplified
                    severity='medium',
                    evidence=[f"Effect mentioned: {effect}"],
                    characters_involved=[],
                    suggested_fixes=[
                        "Add cause for this event",
                        "Establish preceding conditions",
                        "Connect to existing plot elements"
                    ],
                    confidence=0.65
                )
                holes.append(hole)
        
        return holes
    
    def _extract_causal_pairs(self, text: str) -> Dict[str, List[str]]:
        """Extract cause-effect pairs from text."""
        causal_pairs = defaultdict(list)
        doc = self.nlp(text)
        
        # Look for causal markers
        causal_markers = ['because', 'since', 'as', 'due to', 'owing to',
                         'therefore', 'thus', 'consequently', 'as a result']
        
        for sent in doc.sents:
            sent_text = sent.text.lower()
            
            for marker in causal_markers:
                if marker in sent_text:
                    # Simplified: split by marker
                    parts = sent_text.split(marker)
                    if len(parts) >= 2:
                        effect = parts[0].strip()
                        cause = parts[1].strip().split('.')[0]
                        
                        if effect and cause:
                            causal_pairs[effect].append(cause)
        
        return dict(causal_pairs)
    
    def _check_knowledge_distribution(self, text: str) -> List[PlotHole]:
        """Check for knowledge inconsistencies."""
        holes = []
        
        if not self.characters:
            return holes
        
        # Track what each character knows
        character_knowledge = defaultdict(set)
        
        doc = self.nlp(text)
        sentences = list(doc.sents)
        
        for i, sent in enumerate(sentences):
            # Who is present in this scene?
            present_characters = [ent.text for ent in sent.ents 
                                 if ent.label_ == 'PERSON']
            
            # What information is revealed in this sentence?
            information = self._extract_information(sent.text)
            
            # Update knowledge for present characters
            for char in present_characters:
                character_knowledge[char].update(information)
            
            # Check if characters act on knowledge they shouldn't have
            for char in present_characters:
                actions = [token.lemma_ for token in sent 
                          if token.head.text == char and token.pos_ == 'VERB']
                
                for action in actions:
                    # Does this action require knowledge they don't have?
                    required_knowledge = self._get_required_knowledge(action)
                    missing_knowledge = [k for k in required_knowledge 
                                        if k not in character_knowledge[char]]
                    
                    if missing_knowledge:
                        hole = PlotHole(
                            id=f"knowledge_{len(holes)}",
                            hole_type=PlotHoleType.KNOWLEDGE,
                            description=f"Character '{char}' acts on knowledge they shouldn't have",
                            location=(sent.start_char, sent.end_char),
                            severity='medium',
                            evidence=[
                                f"Action: {action}",
                                f"Missing knowledge: {missing_knowledge}"
                            ],
                            characters_involved=[char],
                            suggested_fixes=[
                                "Establish how character gained this knowledge",
                                "Adjust action to match character's knowledge",
                                "Add scene where knowledge is acquired"
                            ],
                            confidence=0.7
                        )
                        holes.append(hole)
        
        return holes
    
    def _extract_information(self, sentence: str) -> Set[str]:
        """Extract information from a sentence."""
        info = set()
        doc = self.nlp(sentence)
        
        # Extract facts (subject-verb-object tuples)
        for token in doc:
            if token.dep_ == 'nsubj' and token.head.pos_ == 'VERB':
                # Simple fact: subject does verb
                fact = f"{token.text} {token.head.lemma_}"
                info.add(fact.lower())
        
        return info
    
    def _get_required_knowledge(self, action: str) -> List[str]:
        """Get knowledge required for an action."""
        # Simplified mapping
        knowledge_requirements = {
            'solve': ['clue', 'evidence', 'information'],
            'find': ['location', 'description', 'clue'],
            'avoid': ['danger', 'threat', 'trap'],
            'use': ['function', 'purpose', 'method'],
            'repair': ['problem', 'solution', 'method']
        }
        
        return knowledge_requirements.get(action, [])
    
    def _run_comprehensive_checks(self, text: str) -> List[PlotHole]:
        """Run comprehensive plot hole checks."""
        holes = []
        
        # Check for deus ex machina (unexplained solutions)
        deus_ex = self._check_deus_ex_machina(text)
        holes.extend(deus_ex)
        
        # Check for plot armor (characters surviving improbably)
        plot_armor = self._check_plot_armor(text)
        holes.extend(plot_armor)
        
        # Check for coincidences
        coincidences = self._check_coincidences(text)
        holes.extend(coincidences)
        
        return holes
    
    def _check_deus_ex_machina(self, text: str) -> List[PlotHole]:
        """Check for deus ex machina (unexplained solutions)."""
        holes = []
        doc = self.nlp(text)
        
        problem_solution_patterns = [
            (r'problem was', r'solved by'),
            (r'dilemma', r'resolved when'),
            (r'crisis', r'averted by'),
            (r'danger', r'avoided because')
        ]
        
        for sent in doc.sents:
            sent_text = sent.text.lower()
            
            for problem_pattern, solution_pattern in problem_solution_patterns:
                if re.search(problem_pattern, sent_text) and re.search(solution_pattern, sent_text):
                    # Check if solution was previously established
                    if not self._solution_was_established(sent_text, text):
                        hole = PlotHole(
                            id=f"deus_ex_{len(holes)}",
                            hole_type=PlotHoleType.LOGIC,
                            description="Potential deus ex machina: unexplained solution",
                            location=(sent.start_char, sent.end_char),
                            severity='high',
                            evidence=[sent.text],
                            characters_involved=[],
                            suggested_fixes=[
                                "Foreshadow the solution earlier",
                                "Establish capabilities or resources beforehand",
                                "Make solution more logical based on established rules"
                            ],
                            confidence=0.75
                        )
                        holes.append(hole)
        
        return holes
    
    def _solution_was_established(self, solution_sentence: str, 
                                full_text: str) -> bool:
        """Check if solution was previously established."""
        # Look for elements of the solution earlier in text
        solution_words = set(solution_sentence.split())
        
        # Simplified: check if key solution words appear earlier
        sentences_before = full_text[:full_text.find(solution_sentence)]
        
        for word in solution_words:
            if len(word) > 5:  # Longer words more significant
                if word in sentences_before.lower():
                    return True
        
        return False
    
    def _check_plot_armor(self, text: str) -> List[PlotHole]:
        """Check for plot armor (characters surviving improbably)."""
        holes = []
        doc = self.nlp(text)
        
        danger_patterns = [
            r'narrowly escaped',
            r'miraculously survived',
            r'somehow avoided',
            r'incredibly lucky'
        ]
        
        for sent in doc.sents:
            sent_text = sent.text.lower()
            
            for pattern in danger_patterns:
                if re.search(pattern, sent_text):
                    hole = PlotHole(
                        id=f"plot_armor_{len(holes)}",
                        hole_type=PlotHoleType.LOGIC,
                        description="Potential plot armor: character survives improbably",
                        location=(sent.start_char, sent.end_char),
                        severity='medium',
                        evidence=[sent.text],
                        characters_involved=self._extract_characters_from_sentence(sent.text),
                        suggested_fixes=[
                            "Make danger less extreme",
                            "Establish character's skills or resources",
                            "Show consequences of near-death experience"
                        ],
                        confidence=0.6
                    )
                    holes.append(hole)
        
        return holes
    
    def _extract_characters_from_sentence(self, sentence: str) -> List[str]:
        """Extract character names from sentence."""
        doc = self.nlp(sentence)
        return [ent.text for ent in doc.ents if ent.label_ == 'PERSON']
    
    def _check_coincidences(self, text: str) -> List[PlotHole]:
        """Check for unlikely coincidences."""
        holes = []
        doc = self.nlp(text)
        
        coincidence_indicators = [
            r'by coincidence',
            r'as luck would have it',
            r'by chance',
            r'just happened to',
            r'coincidentally'
        ]
        
        for sent in doc.sents:
            sent_text = sent.text.lower()
            
            for indicator in coincidence_indicators:
                if re.search(indicator, sent_text):
                    hole = PlotHole(
                        id=f"coincidence_{len(holes)}",
                        hole_type=PlotHoleType.LOGIC,
                        description="Reliance on coincidence in plot",
                        location=(sent.start_char, sent.end_char),
                        severity='low',
                        evidence=[sent.text],
                        characters_involved=[],
                        suggested_fixes=[
                            "Establish reason for coincidence",
                            "Remove coincidence and add causal connection",
                            "Make coincidence more believable with setup"
                        ],
                        confidence=0.8
                    )
                    holes.append(hole)
        
        return holes
    
    def _calculate_plot_health(self, plot_holes: List[PlotHole], 
                             text: str) -> float:
        """Calculate overall plot health score."""
        if not plot_holes:
            return 1.0
        
        # Base score
        base_score = 0.7
        
        # Adjust based on severity
        severity_weights = {
            'critical': 0.4,
            'high': 0.2,
            'medium': 0.1,
            'low': 0.05
        }
        
        penalty = 0
        for hole in plot_holes:
            penalty += severity_weights.get(hole.severity, 0.05)
        
        # Adjust for text length (more holes in longer text less severe)
        word_count = len(text.split())
        length_factor = min(1.0, word_count / 10000)  # Normalize
        
        final_score = base_score - (penalty * length_factor)
        
        return max(0.0, min(1.0, final_score))
    
    def _generate_summary(self, plot_holes: List[PlotHole], 
                        health_score: float) -> str:
        """Generate summary of plot analysis."""
        if not plot_holes:
            return "Plot analysis: No major plot holes detected. Good structural integrity."
        
        # Count by severity
        severity_counts = defaultdict(int)
        type_counts = defaultdict(int)
        
        for hole in plot_holes:
            severity_counts[hole.severity] += 1
            type_counts[hole.hole_type.value] += 1
        
        # Generate summary
        parts = []
        parts.append(f"Plot analysis: {len(plot_holes)} potential plot holes detected.")
        
        if severity_counts:
            severity_str = ', '.join(f"{count} {severity}" 
                                   for severity, count in severity_counts.items())
            parts.append(f"Severity breakdown: {severity_str}.")
        
        if health_score >= 0.7:
            parts.append("Overall plot health: Good.")
        elif health_score >= 0.5:
            parts.append("Overall plot health: Acceptable, with some issues.")
        else:
            parts.append("Overall plot health: Needs improvement.")
        
        # Most common issue
        if type_counts:
            most_common = max(type_counts.items(), key=lambda x: x[1])
            parts.append(f"Most common issue: {most_common[0]} ({most_common[1]} instances).")
        
        return ' '.join(parts)
    
    def generate_detailed_report(self, text: str) -> Dict[str, Any]:
        """Generate detailed plot analysis report."""
        analysis = self.analyze_plot(text)
        
        report = {
            'overview': {
                'health_score': analysis['health_score'],
                'total_holes': len(analysis['plot_holes']),
                'character_count': analysis['character_count'],
                'location_count': analysis['location_count']
            },
            'holes_by_severity': defaultdict(list),
            'holes_by_type': defaultdict(list),
            'recommendations': [],
            'key_issues': []
        }
        
        # Organize holes
        for hole in analysis['plot_holes']:
            report['holes_by_severity'][hole.severity].append(hole)
            report['holes_by_type'][hole.hole_type.value].append(hole)
        
        # Generate recommendations
        if analysis['plot_holes']:
            # Prioritize critical issues
            critical_holes = [h for h in analysis['plot_holes'] 
                            if h.severity == 'critical']
            
            if critical_holes:
                report['recommendations'].append(
                    f"Address {len(critical_holes)} critical plot holes first."
                )
            
            # Most common type recommendation
            type_counts = defaultdict(int)
            for hole in analysis['plot_holes']:
                type_counts[hole.hole_type.value] += 1
            
            if type_counts:
                most_common_type = max(type_counts.items(), key=lambda x: x[1])
                report['recommendations'].append(
                    f"Focus on fixing {most_common_type[0]} issues ({most_common_type[1]} instances)."
                )
        
        # Identify key issues (top 5 by severity/confidence)
        sorted_holes = sorted(analysis['plot_holes'], 
                            key=lambda x: (x.severity, x.confidence), 
                            reverse=True)
        
        report['key_issues'] = sorted_holes[:5]
        
        return report
    
    def detect(self, text: str) -> List[PlotHole]:
        """
        Detect plot holes in text.
        
        Args:
            text: Narrative text to analyze
            
        Returns:
            List of detected plot holes
        """
        analysis = self.analyze_plot(text)
        return analysis.get('plot_holes', [])
    
    def analyze_full(self, text: str) -> Dict[str, Any]:
        """
        Perform full analysis of plot structure.
        
        Args:
            text: Narrative text to analyze
            
        Returns:
            Comprehensive analysis results
        """
        return self.analyze_plot(text)