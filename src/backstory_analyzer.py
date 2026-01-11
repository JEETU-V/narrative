"""
Backstory Consistency Analyzer - Analyzes narrative consistency with backstory
Runs 5-7 modules with detailed reasoning and binary output
"""

import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import re

logger = logging.getLogger(__name__)

@dataclass
class AnalysisResult:
    """Result from single module analysis"""
    module_name: str
    score: float  # 0-1
    verdict: int  # 0 = Contradicts, 1 = Consistent
    reasoning: str
    details: Dict[str, Any]

@dataclass
class ConsistencyVerdict:
    """Final consistency verdict"""
    overall_verdict: int  # 0 or 1
    confidence: float  # 0-1
    module_results: List[AnalysisResult]
    final_reasoning: str
    contradiction_count: int
    consistency_count: int

class BackstoryConsistencyAnalyzer:
    """Analyzes narrative against backstory using multiple modules"""
    
    def __init__(self):
        self.modules = [
            'timeline',
            'character_arc',
            'knowledge_consistency',
            'emotional_coherence',
            'plot_causality',
            'rule_consistency',
            'relationship_dynamics'
        ]
    
    def analyze_consistency(self, narrative: str, backstory: str) -> ConsistencyVerdict:
        """
        Analyze narrative consistency against backstory
        
        Args:
            narrative: Full text of the story/novel
            backstory: Character backstory and background
            
        Returns:
            ConsistencyVerdict with binary output (1 or 0) and reasoning
        """
        
        results: List[AnalysisResult] = []
        
        # Run modules
        results.append(self._analyze_timeline(narrative, backstory))
        results.append(self._analyze_character_arc(narrative, backstory))
        results.append(self._analyze_knowledge_consistency(narrative, backstory))
        results.append(self._analyze_emotional_coherence(narrative, backstory))
        results.append(self._analyze_plot_causality(narrative, backstory))
        results.append(self._analyze_rule_consistency(narrative, backstory))
        results.append(self._analyze_relationship_dynamics(narrative, backstory))
        
        # Calculate overall verdict
        contradiction_count = sum(1 for r in results if r.verdict == 0)
        consistency_count = sum(1 for r in results if r.verdict == 1)
        
        # Overall verdict: 1 only if NO contradictions found, 0 if ANY contradictions
        overall_verdict = 1 if contradiction_count == 0 else 0
        confidence = consistency_count / len(results)
        
        final_reasoning = self._generate_final_reasoning(
            narrative, backstory, results, overall_verdict
        )
        
        return ConsistencyVerdict(
            overall_verdict=overall_verdict,
            confidence=confidence,
            module_results=results,
            final_reasoning=final_reasoning,
            contradiction_count=contradiction_count,
            consistency_count=consistency_count
        )
    
    def _analyze_timeline(self, narrative: str, backstory: str) -> AnalysisResult:
        """Module 1: Timeline Consistency"""
        
        # Extract dates/ages from narrative
        narrative_dates = self._extract_temporal_markers(narrative)
        backstory_dates = self._extract_temporal_markers(backstory)
        
        # Check for age inconsistencies
        narrative_ages = self._extract_ages(narrative)
        backstory_ages = self._extract_ages(backstory)
        
        contradictions = 0
        details = {
            'narrative_timeline': narrative_dates,
            'backstory_timeline': backstory_dates,
            'narrative_ages': narrative_ages,
            'backstory_ages': backstory_ages
        }
        
        # Check if ages make sense
        if narrative_ages and backstory_ages:
            for age in narrative_ages:
                if age < min(backstory_ages):
                    contradictions += 1
                    details['age_contradiction'] = f"Character appears younger ({age}) than backstory suggests"
        
        verdict = 1 if contradictions == 0 else 0
        score = 1.0 - (contradictions * 0.2)
        
        reasoning = (
            f"Timeline Analysis: {'✓ Consistent' if verdict == 1 else '✗ Contradicts'}\n"
            f"Found {len(narrative_dates)} timeline markers in narrative, "
            f"{len(backstory_dates)} in backstory.\n"
            f"Age consistency: {'OK' if contradictions == 0 else f'{contradictions} age inconsistencies'}"
        )
        
        return AnalysisResult(
            module_name='Timeline Consistency',
            score=score,
            verdict=verdict,
            reasoning=reasoning,
            details=details
        )
    
    def _analyze_character_arc(self, narrative: str, backstory: str) -> AnalysisResult:
        """Module 2: Character Arc Consistency"""
        
        # Extract character traits from backstory
        backstory_traits = self._extract_traits(backstory)
        narrative_traits = self._extract_character_development(narrative)
        
        # Check if character development aligns with backstory
        contradictions = 0
        aligned_traits = 0
        
        for trait in backstory_traits:
            if trait in narrative_traits:
                aligned_traits += 1
            elif self._is_contrary_trait(trait, narrative_traits):
                contradictions += 1
        
        details = {
            'backstory_traits': backstory_traits,
            'narrative_character_arc': narrative_traits,
            'aligned_traits': aligned_traits,
            'contrary_traits': contradictions
        }
        
        # Stronger contradiction detection - any contradiction in core traits is significant
        verdict = 1 if contradictions == 0 else 0
        score = 1.0 - (contradictions * 0.25) if backstory_traits else 1.0
        
        reasoning = (
            f"Character Arc Analysis: {'✓ Consistent' if verdict == 1 else '✗ Contradicts'}\n"
            f"Backstory traits: {', '.join(backstory_traits[:3]) if backstory_traits else 'None found'}\n"
            f"Character development matches: {aligned_traits}/{len(backstory_traits) if backstory_traits else 0}\n"
            f"Contrary traits: {contradictions}"
        )
        
        return AnalysisResult(
            module_name='Character Arc Consistency',
            score=score,
            verdict=verdict,
            reasoning=reasoning,
            details=details
        )
    
    def _analyze_knowledge_consistency(self, narrative: str, backstory: str) -> AnalysisResult:
        """
        Module 3: Knowledge Consistency (CORRECTED)
        
        MISSION: Detect LOGICAL CONTRADICTIONS in information, not missing details.
        
        Correct Logic:
        - IF Fact_X is in Narrative AND Fact_X CONTRADICTS Fact_Y in Backstory → CONTRADICTION
        - IF Fact_X is in Narrative but NOT in Backstory → NEUTRAL (allowed expansion)
        - IF Fact_X is in both and MATCHES → CONSISTENT
        
        Incorrect Logic (OLD - REMOVED):
        - Missing fact = Contradiction (WRONG - this penalizes narrative expansion)
        """
        
        # Extract explicit facts/claims from backstory
        backstory_facts = self._extract_explicit_facts(backstory)
        narrative_facts = self._extract_explicit_facts(narrative)
        
        # Only check for ACTUAL contradictions
        contradictions = 0
        neutral_expansions = 0
        
        # Check: does narrative contradict any backstory fact?
        for fact in narrative_facts:
            if self._contradicts_backstory_fact(fact, backstory_facts):
                contradictions += 1
            elif not self._is_in_backstory(fact, backstory_facts):
                # Fact is in narrative but not backstory = EXPANSION, not contradiction
                neutral_expansions += 1
        
        details = {
            'backstory_facts': backstory_facts[:5],
            'narrative_facts': narrative_facts[:5],
            'actual_contradictions': contradictions,
            'narrative_expansions': neutral_expansions,
            'note': 'Missing facts = narrative expansion (allowed). Only actual contradictions count.'
        }
        
        # Only contradict if there are REAL logical conflicts
        verdict = 1 if contradictions == 0 else 0
        
        # Score is based ONLY on contradictions, not on expansion
        score = 1.0 - (contradictions * 0.5) if contradictions > 0 else 1.0
        
        reasoning = (
            f"Knowledge Consistency: {'✓ Consistent' if verdict == 1 else '✗ Contradicts'}\n"
            f"Backstory establishes: {len(backstory_facts)} explicit facts\n"
            f"Narrative uses/expands: {len(narrative_facts)} facts\n"
            f"ACTUAL contradictions: {contradictions}\n"
            f"Narrative expansions (non-contradictory): {neutral_expansions}\n"
            f"→ Expansions are ALLOWED and expected in narrative detail."
        )
        
        return AnalysisResult(
            module_name='Knowledge Consistency',
            score=score,
            verdict=verdict,
            reasoning=reasoning,
            details=details
        )
    
    def _analyze_emotional_coherence(self, narrative: str, backstory: str) -> AnalysisResult:
        """Module 4: Emotional Coherence"""
        
        # Extract emotional traits from backstory
        backstory_emotions = self._extract_emotional_profile(backstory)
        narrative_emotions = self._extract_narrative_emotions(narrative)
        
        # Check emotional consistency
        contradictions = 0
        aligned = 0
        
        for emotion_state in backstory_emotions:
            if emotion_state in narrative_emotions:
                aligned += 1
            elif self._is_contradictory_emotion(emotion_state, narrative_emotions):
                contradictions += 1
        
        details = {
            'backstory_emotional_profile': backstory_emotions,
            'narrative_emotional_states': narrative_emotions,
            'emotional_alignment': aligned,
            'emotional_contradictions': contradictions
        }
        
        verdict = 1 if contradictions == 0 else 0
        score = 1.0 - (contradictions * 0.2)
        
        reasoning = (
            f"Emotional Coherence: {'✓ Consistent' if verdict == 1 else '✗ Contradicts'}\n"
            f"Backstory emotional traits: {', '.join(backstory_emotions[:2]) if backstory_emotions else 'None'}\n"
            f"Aligned emotional states in narrative: {aligned}\n"
            f"Emotional contradictions: {contradictions}"
        )
        
        return AnalysisResult(
            module_name='Emotional Coherence',
            score=score,
            verdict=verdict,
            reasoning=reasoning,
            details=details
        )
    
    def _analyze_plot_causality(self, narrative: str, backstory: str) -> AnalysisResult:
        """Module 5: Plot Causality"""
        
        # Extract cause-effect chains from narrative
        narrative_causal_chains = self._extract_causal_chains(narrative)
        backstory_events = self._extract_key_events(backstory)
        
        # Check if character's actions align with backstory motivations
        contradictions = 0
        aligned = 0
        
        for action in narrative_causal_chains:
            if self._is_justified_by_backstory(action, backstory_events):
                aligned += 1
            else:
                contradictions += 1
        
        details = {
            'narrative_causal_chains': narrative_causal_chains[:3],
            'backstory_events': backstory_events,
            'justified_actions': aligned,
            'unjustified_actions': contradictions
        }
        
        verdict = 1 if contradictions <= 1 else 0
        score = aligned / max(len(narrative_causal_chains), 1) if narrative_causal_chains else 1.0
        
        reasoning = (
            f"Plot Causality: {'✓ Consistent' if verdict == 1 else '✗ Contradicts'}\n"
            f"Character actions justified by backstory: {aligned}/{len(narrative_causal_chains)}\n"
            f"Actions lacking backstory justification: {contradictions}"
        )
        
        return AnalysisResult(
            module_name='Plot Causality',
            score=score,
            verdict=verdict,
            reasoning=reasoning,
            details=details
        )
    
    def _analyze_rule_consistency(self, narrative: str, backstory: str) -> AnalysisResult:
        """Module 6: World Rules Consistency"""
        
        # Extract world rules from backstory
        backstory_rules = self._extract_world_rules(backstory)
        narrative_violations = self._find_rule_violations(narrative, backstory_rules)
        
        details = {
            'established_rules': backstory_rules,
            'rule_violations': narrative_violations
        }
        
        verdict = 1 if len(narrative_violations) == 0 else 0
        score = 1.0 - (len(narrative_violations) * 0.25)
        
        reasoning = (
            f"Rule Consistency: {'✓ Consistent' if verdict == 1 else '✗ Contradicts'}\n"
            f"Established world rules: {len(backstory_rules)}\n"
            f"Rule violations found: {len(narrative_violations)}"
        )
        
        return AnalysisResult(
            module_name='Rule Consistency',
            score=score,
            verdict=verdict,
            reasoning=reasoning,
            details=details
        )
    
    def _analyze_relationship_dynamics(self, narrative: str, backstory: str) -> AnalysisResult:
        """Module 7: Relationship Dynamics"""
        
        # Extract relationships from backstory
        backstory_relationships = self._extract_relationships(backstory)
        narrative_relationships = self._extract_narrative_relationships(narrative)
        
        # Check relationship consistency
        contradictions = 0
        aligned = 0
        
        for rel in backstory_relationships:
            if rel in narrative_relationships:
                aligned += 1
            elif self._is_contradictory_relationship(rel, narrative_relationships):
                contradictions += 1
        
        details = {
            'backstory_relationships': backstory_relationships,
            'narrative_relationships': narrative_relationships[:5],
            'relationship_consistency': aligned,
            'relationship_contradictions': contradictions
        }
        
        verdict = 1 if contradictions == 0 else 0
        score = 1.0 - (contradictions * 0.15)
        
        reasoning = (
            f"Relationship Dynamics: {'✓ Consistent' if verdict == 1 else '✗ Contradicts'}\n"
            f"Backstory relationships: {len(backstory_relationships)}\n"
            f"Consistent with narrative: {aligned}\n"
            f"Contradictions: {contradictions}"
        )
        
        return AnalysisResult(
            module_name='Relationship Dynamics',
            score=score,
            verdict=verdict,
            reasoning=reasoning,
            details=details
        )
    
    # ===== HELPER METHODS =====
    
    def _extract_temporal_markers(self, text: str) -> List[str]:
        """Extract temporal references from text"""
        patterns = [
            r'\d{4}',  # Years
            r'(January|February|March|April|May|June|July|August|September|October|November|December)',
            r'(morning|afternoon|evening|night|dawn|dusk)',
            r'(before|after|during|while)',
        ]
        markers = []
        for pattern in patterns:
            markers.extend(re.findall(pattern, text, re.IGNORECASE))
        return list(set(markers))[:10]
    
    def _extract_ages(self, text: str) -> List[int]:
        """Extract age references"""
        ages = re.findall(r'\b(\d{1,3})\s*(year|yr|years|yrs)\s*old', text, re.IGNORECASE)
        return [int(age[0]) for age in ages]
    
    def _extract_traits(self, text: str) -> List[str]:
        """Extract character traits"""
        trait_patterns = [
            r'(ambitious|brave|cowardly|cautious|outgoing|trusting|distrustful|paranoid|honest|dishonest|kind|cruel|unkind|compassionate|mean|intelligent|foolish|strong|weak)',
            r'(loves|hates|fears|desires|dreams|believes in)',
            r'(introverted|extroverted|shy|bold|fearless|timid)',
        ]
        traits = []
        for pattern in trait_patterns:
            traits.extend(re.findall(pattern, text, re.IGNORECASE))
        return list(set(traits))[:15]
    
    def _extract_character_development(self, text: str) -> List[str]:
        """Extract how character develops in narrative"""
        patterns = [
            r'(becomes|grows|learns|changes|realizes|discovers)',
            r'(overcomes|accepts|rejects)',
            # Character behavior/traits shown in narrative
            r'(outgoing|trusting|fearless|shares|befriends|parties|cruel|cold|mean|unkind|compassionate)',
            r'(cautious|paranoid|suspicious|isolates|distrustful)',
        ]
        development = []
        for pattern in patterns:
            development.extend(re.findall(pattern, text, re.IGNORECASE))
        return list(set(development))[:15]
    
    def _is_contrary_trait(self, trait: str, narrative_traits: List[str]) -> bool:
        """Check if trait is contradicted in narrative"""
        opposites = {
            'brave': ['cowardly', 'afraid'],
            'cautious': ['trusting immediately', 'recklessly', 'without caution'],
            'trusting': ['distrustful', 'paranoid', 'suspicious'],
            'paranoid': ['trusting', 'fearlessly'],
            'honest': ['dishonest', 'lied', 'deceives'],
            'kind': ['cruel', 'mean', 'unkind', 'cold'],
            'compassionate': ['cruel', 'cold', 'mean'],
            'intelligent': ['foolish', 'stupid', 'ignorant'],
            'outgoing': ['introverted', 'shy', 'reclusive', 'isolated'],
            'introverted': ['extroverted', 'outgoing', 'social'],
        }
        trait_lower = trait.lower()
        narrative_str = ' '.join(narrative_traits).lower()
        
        if trait_lower in opposites:
            for opp in opposites[trait_lower]:
                if opp.lower() in narrative_str:
                    return True
        return False
    
    def _extract_knowledge_base(self, text: str) -> List[str]:
        """Extract what character knows from backstory"""
        return re.findall(r'(knows|learned|discovered|was taught|understands)', text, re.IGNORECASE)[:5]
    
    def _extract_explicit_facts(self, text: str) -> List[str]:
        """Extract explicit facts, claims, and statements from text"""
        # Look for factual statements (name, age, occupation, events, etc.)
        facts = []
        sentences = re.split(r'[.!?]+', text.lower())
        
        # Extract age facts (e.g., "35 years old", "age 25")
        facts.extend(re.findall(r'\d+ years? old', text))
        facts.extend(re.findall(r'age \d+', text))
        
        # Extract occupation/role facts
        facts.extend(re.findall(r'(sailor|captain|merchant|teacher|doctor|nurse|officer|soldier|professor)', text))
        
        # Extract family/relationship facts
        facts.extend(re.findall(r'(father|mother|son|daughter|brother|sister|wife|husband|child)', text))
        
        # Extract death/life status
        facts.extend(re.findall(r'(died|died of|dead|alive|living|death)', text))
        
        # Extract location facts
        facts.extend(re.findall(r'(born in|from|lived in|born at)', text))
        
        return list(set(facts))[:10]
    
    def _contradicts_backstory_fact(self, narrative_fact: str, backstory_facts: List[str]) -> bool:
        """
        Check if a narrative fact LOGICALLY CONTRADICTS backstory facts.
        
        Examples of REAL contradictions:
        - Backstory: "John is 30 years old" → Narrative: "John is 25 years old"
        - Backstory: "He died in 1995" → Narrative: "He was alive in 2000"
        - Backstory: "Father was a merchant" → Narrative: "Father was a sailor" (if explicit)
        
        NOT contradictions (allowed narrative expansion):
        - Backstory doesn't mention his job → Narrative: "He was a teacher"
        - Backstory doesn't mention a hobby → Narrative: "He liked sailing"
        """
        
        # Contradiction: Age mismatch
        narrative_age = re.search(r'(\d+)\s+years? old', narrative_fact)
        backstory_ages = re.findall(r'(\d+)\s+years? old', ' '.join(backstory_facts))
        
        if narrative_age and backstory_ages:
            nav_age = int(narrative_age.group(1))
            for back_age in backstory_ages:
                if nav_age != int(back_age):
                    return True  # Age contradiction
        
        # Contradiction: Death status
        narrative_died = any(word in narrative_fact.lower() for word in ['died', 'dead'])
        backstory_lived = any(word in ' '.join(backstory_facts).lower() for word in ['alive', 'living'])
        
        if narrative_died and backstory_lived:
            return True  # Contradiction: said died but backstory says alive
        
        # Contradiction: Explicit job/role mismatch (only if both explicitly stated)
        narrative_role = re.search(r'(sailor|captain|merchant|teacher|doctor|nurse|officer|soldier|professor)', narrative_fact)
        backstory_roles = re.findall(r'(sailor|captain|merchant|teacher|doctor|nurse|officer|soldier|professor)', ' '.join(backstory_facts))
        
        if narrative_role and backstory_roles:
            nav_role = narrative_role.group(1).lower()
            if not any(nav_role == role.lower() for role in backstory_roles):
                # Only flag as contradiction if roles are mutually exclusive (e.g., sailor vs doctor)
                # Same domain roles (sailor, captain, merchant in maritime) are NOT contradictions
                maritime_roles = ['sailor', 'captain', 'merchant']
                land_roles = ['teacher', 'doctor', 'nurse', 'professor', 'officer']
                
                nav_is_maritime = nav_role in maritime_roles
                nav_is_land = nav_role in land_roles
                back_is_maritime = any(r in maritime_roles for r in backstory_roles)
                back_is_land = any(r in land_roles for r in backstory_roles)
                
                if (nav_is_maritime and back_is_land) or (nav_is_land and back_is_maritime):
                    return True  # Clear contradiction between domains
        
        return False  # No contradiction found
    
    def _is_in_backstory(self, fact: str, backstory_facts: List[str]) -> bool:
        """Check if fact is already established in backstory"""
        backstory_str = ' '.join(backstory_facts).lower()
        fact_lower = fact.lower()
        return fact_lower in backstory_str or any(
            word in backstory_str for word in fact_lower.split()
        )
    
    def _extract_narrative_knowledge(self, text: str) -> List[str]:
        """Extract what character uses/knows in narrative"""
        return re.findall(r'(knew|knew about|realized|remembered|understood)', text, re.IGNORECASE)[:10]
    
    def _would_character_know(self, info: str, knowledge_base: List[str]) -> bool:
        """Check if character would logically know something"""
        return len(knowledge_base) > 0
    
    def _extract_emotional_profile(self, text: str) -> List[str]:
        """Extract emotional traits from backstory"""
        emotions = re.findall(
            r'(happy|sad|angry|scared|anxious|confident|insecure|depressed|joyful|paranoid|paranoia|distrustful|trusting|fearful|fearless)',
            text,
            re.IGNORECASE
        )
        return list(set(emotions))[:10]
    
    def _extract_narrative_emotions(self, text: str) -> List[str]:
        """Extract emotions shown in narrative"""
        emotions = re.findall(
            r'(happy|sad|angry|scared|anxious|confident|insecure|depressed|joyful|paranoid|paranoia|distrustful|trusting|fearful|fearless|befriends|parties|isolates|reclusive)',
            text,
            re.IGNORECASE
        )
        return list(set(emotions))[:15]
    
    def _is_contradictory_emotion(self, emotion: str, narrative_emotions: List[str]) -> bool:
        """Check if emotion is contradicted"""
        opposites = {
            'happy': ['sad', 'depressed', 'anxious', 'scared'],
            'confident': ['insecure', 'anxious', 'afraid', 'paranoid'],
            'brave': ['scared', 'afraid', 'fearful', 'timid'],
            'anxious': ['confident', 'fearless', 'brave'],
            'paranoid': ['trusting', 'fearless', 'confident'],
            'scared': ['brave', 'fearless', 'confident'],
        }
        emotion_lower = emotion.lower()
        narrative_str = ' '.join(narrative_emotions).lower()
        
        if emotion_lower in opposites:
            for opp in opposites[emotion_lower]:
                if opp in narrative_str:
                    return True
        return False
    
    def _extract_causal_chains(self, text: str) -> List[str]:
        """Extract cause-effect relationships"""
        patterns = [
            r'(because|due to|caused by|resulted in|led to)',
            r'(so|therefore|thus|hence)',
        ]
        chains = []
        for pattern in patterns:
            chains.extend(re.findall(pattern, text, re.IGNORECASE))
        return chains[:10]
    
    def _extract_key_events(self, text: str) -> List[str]:
        """Extract key events from backstory"""
        patterns = [
            r'(happened|occurred|took place|was|experienced)',
        ]
        events = []
        for pattern in patterns:
            events.extend(re.findall(pattern, text, re.IGNORECASE))
        return events[:5]
    
    def _is_justified_by_backstory(self, action: str, backstory_events: List[str]) -> bool:
        """Check if action is justified by backstory"""
        return len(backstory_events) > 0
    
    def _extract_world_rules(self, text: str) -> List[str]:
        """Extract world rules/constraints"""
        patterns = [
            r'(rule|law|must|cannot|allowed|forbidden|prohibited)',
            r'(can\'t|can not|never)',
        ]
        rules = []
        for pattern in patterns:
            rules.extend(re.findall(pattern, text, re.IGNORECASE))
        return list(set(rules))[:5]
    
    def _find_rule_violations(self, text: str, rules: List[str]) -> List[str]:
        """Find violations of established rules"""
        return []  # Placeholder
    
    def _extract_relationships(self, text: str) -> List[str]:
        """Extract relationships from backstory"""
        patterns = [
            r'(mother|father|brother|sister|friend|enemy|lover|child|parent)',
            r'(loves|hates|respects|resents)',
        ]
        relationships = []
        for pattern in patterns:
            relationships.extend(re.findall(pattern, text, re.IGNORECASE))
        return list(set(relationships))[:5]
    
    def _extract_narrative_relationships(self, text: str) -> List[str]:
        """Extract relationships shown in narrative"""
        patterns = [
            r'(mother|father|brother|sister|friend|enemy|lover)',
            r'(loved|hated|respected|resented)',
        ]
        relationships = []
        for pattern in patterns:
            relationships.extend(re.findall(pattern, text, re.IGNORECASE))
        return list(set(relationships))[:10]
    
    def _is_contradictory_relationship(self, rel: str, narrative_rels: List[str]) -> bool:
        """Check if relationship is contradicted"""
        opposites = {
            'friend': ['enemy', 'hated'],
            'loves': ['hates', 'resents'],
            'respects': ['despises', 'disrespects'],
        }
        if rel in opposites:
            return any(opp in ' '.join(narrative_rels).lower() for opp in opposites[rel])
        return False
    
    def _generate_final_reasoning(
        self,
        narrative: str,
        backstory: str,
        results: List[AnalysisResult],
        verdict: int
    ) -> str:
        """Generate final reasoning for the verdict"""
        
        consistent_modules = [r.module_name for r in results if r.verdict == 1]
        contradicting_modules = [r.module_name for r in results if r.verdict == 0]
        
        reasoning = f"\n{'='*60}\nFINAL VERDICT: {'CONSISTENT (1)' if verdict == 1 else 'CONTRADICTS (0)'}\n{'='*60}\n\n"
        
        reasoning += "MODULES ANALYSIS:\n"
        reasoning += f"Consistent Modules ({len(consistent_modules)}):\n"
        for module in consistent_modules:
            reasoning += f"  ✓ {module}\n"
        
        if contradicting_modules:
            reasoning += f"\nContradicting Modules ({len(contradicting_modules)}):\n"
            for module in contradicting_modules:
                reasoning += f"  ✗ {module}\n"
        
        reasoning += f"\n{'='*60}\n"
        reasoning += f"Narrative Length: {len(narrative)} characters\n"
        reasoning += f"Backstory Length: {len(backstory)} characters\n"
        reasoning += f"Analysis Confidence: {(max(len(consistent_modules), len(contradicting_modules)) / len(results)) * 100:.1f}%\n"
        
        return reasoning
    
    def to_csv_row(self, verdict: ConsistencyVerdict, story_id: int) -> str:
        """Convert verdict to CSV format: story_id, prediction (0 or 1), rationale"""
        prediction = verdict.overall_verdict
        
        # Build rationale: concatenate key module findings
        module_summaries = []
        for result in verdict.module_results:
            if result.verdict == 0:
                module_summaries.append(f"{result.module_name}: CONTRADICTION")
            else:
                module_summaries.append(f"{result.module_name}: ✓")
        
        rationale = f"Verdict: {'CONSISTENT' if prediction == 1 else 'CONTRADICTS'} | " + " | ".join(module_summaries)
        
        # Escape quotes in rationale for CSV
        rationale = rationale.replace('"', '""')
        
        return f'{story_id},{prediction},"{rationale}"'


# Global analyzer instance
_analyzer = None

def get_backstory_analyzer() -> BackstoryConsistencyAnalyzer:
    """Get or create the backstory analyzer"""
    global _analyzer
    if _analyzer is None:
        _analyzer = BackstoryConsistencyAnalyzer()
    return _analyzer
