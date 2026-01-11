"""Temporal reasoning for narrative consistency"""
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
import logging
from dataclasses import dataclass, field
from collections import defaultdict, deque
from enum import Enum
import re
from datetime import datetime, timedelta
import networkx as nx

from config.paths import paths
from config.settings import config
from config.constants import ContradictionType
from src.retrieval.temporal_indexer import TemporalIndexer, TemporalEvent

logger = logging.getLogger(__name__)

class TemporalRelation(Enum):
    BEFORE = "before"
    AFTER = "after"
    DURING = "during"
    OVERLAPS = "overlaps"
    MEETS = "meets"
    STARTS = "starts"
    FINISHES = "finishes"
    EQUAL = "equal"
    UNKNOWN = "unknown"

class TemporalConstraintType(Enum):
    ABSOLUTE = "absolute"
    RELATIVE = "relative"
    DURATION = "duration"
    SEQUENCE = "sequence"
    SIMULTANEITY = "simultaneity"

@dataclass
class TemporalInterval:
    """Temporal interval representation"""
    interval_id: str
    start_time: Optional[float]
    end_time: Optional[float]
    duration: Optional[float]
    confidence: float
    description: str
    events: List[str] = field(default_factory=list)
    constraints: List[Dict[str, Any]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class TemporalConstraint:
    """Temporal constraint between intervals"""
    constraint_id: str
    interval1_id: str
    interval2_id: str
    relation: TemporalRelation
    constraint_type: TemporalConstraintType
    confidence: float
    evidence: List[Dict[str, Any]]
    conditions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

class TemporalReasoner:
    """Temporal reasoning engine for narrative consistency"""
    
    def __init__(self, config):
        self.config = config
        
        # Temporal intervals
        self.intervals: Dict[str, TemporalInterval] = {}
        
        # Temporal constraints
        self.constraints: Dict[str, TemporalConstraint] = {}
        
        # Temporal indexer
        self.temporal_indexer = TemporalIndexer(config)
        
        # Allen's interval algebra relations
        self.allen_relations = self._define_allen_relations()
        
        # Temporal consistency checker
        self.consistency_cache = {}
        
        logger.info("TemporalReasoner initialized")
    
    def _define_allen_relations(self) -> Dict[TemporalRelation, Tuple[str, callable]]:
        """Define Allen's interval algebra relations"""
        # Each relation is defined by its inverse and a consistency check function
        relations = {
            TemporalRelation.BEFORE: ("after", lambda i1, i2: i1.end_time < i2.start_time),
            TemporalRelation.AFTER: ("before", lambda i1, i2: i1.start_time > i2.end_time),
            TemporalRelation.DURING: ("contains", lambda i1, i2: i1.start_time > i2.start_time and i1.end_time < i2.end_time),
            TemporalRelation.OVERLAPS: ("overlapped_by", lambda i1, i2: i1.start_time < i2.start_time < i1.end_time < i2.end_time),
            TemporalRelation.MEETS: ("met_by", lambda i1, i2: i1.end_time == i2.start_time),
            TemporalRelation.STARTS: ("started_by", lambda i1, i2: i1.start_time == i2.start_time and i1.end_time < i2.end_time),
            TemporalRelation.FINISHES: ("finished_by", lambda i1, i2: i1.end_time == i2.end_time and i1.start_time > i2.start_time),
            TemporalRelation.EQUAL: ("equal", lambda i1, i2: i1.start_time == i2.start_time and i1.end_time == i2.end_time),
        }
        
        return relations
    
    async def reason_async(self,
                          evidence: List[Dict[str, Any]],
                          backstory: str,
                          character_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform temporal reasoning asynchronously
        
        Args:
            evidence: Retrieved evidence
            backstory: Backstory text
            character_analysis: Character analysis results
            
        Returns:
            Temporal reasoning results
        """
        logger.info("Starting temporal reasoning...")
        
        # Index temporal information
        chunks = []
        for i, ev in enumerate(evidence):
            if hasattr(ev, 'text'):
                chunk = {
                    'text': ev.text,
                    'chunk_id': ev.chunk_id if hasattr(ev, 'chunk_id') else f'evidence_{i}',
                    'start_pos': ev.position[0] if hasattr(ev, 'position') and isinstance(ev.position, tuple) else i * 1000,
                    'end_pos': ev.position[1] if hasattr(ev, 'position') and isinstance(ev.position, tuple) else i * 1000 + len(ev.text)
                }
                chunks.append(chunk)
        
        # Add backstory as a chunk
        chunks.append({
            'text': backstory,
            'chunk_id': 'backstory',
            'start_pos': 0,
            'end_pos': len(backstory)
        })
        
        # Index temporal information
        index_stats = self.temporal_indexer.index_chunks(chunks)
        
        # Extract temporal events
        temporal_events = self.temporal_indexer.events
        
        # Create temporal intervals from events
        intervals = await self._create_temporal_intervals(temporal_events, evidence, backstory)
        
        # Extract temporal constraints
        constraints = await self._extract_temporal_constraints(intervals, evidence, backstory)
        
        # Check temporal consistency
        consistency_results = await self._check_temporal_consistency(intervals, constraints)
        
        # Perform timeline reconstruction
        timeline = await self._reconstruct_timeline(intervals, constraints)
        
        # Find temporal contradictions
        contradictions = await self._find_temporal_contradictions(consistency_results, intervals, constraints)
        
        # Calculate temporal metrics
        temporal_metrics = self._calculate_temporal_metrics(intervals, constraints, contradictions)
        
        result = {
            "temporal_events_extracted": len(temporal_events),
            "temporal_intervals_created": len(intervals),
            "temporal_constraints_found": len(constraints),
            "temporal_consistency": consistency_results,
            "timeline_reconstructed": timeline is not None,
            "temporal_contradictions": len(contradictions),
            "contradictions": contradictions[:10],  # Top 10 contradictions
            "temporal_metrics": temporal_metrics,
            "timeline_summary": self._summarize_timeline(timeline) if timeline else None,
            "key_temporal_relationships": self._get_key_temporal_relationships(constraints)
        }
        
        logger.info(f"Temporal reasoning complete: {len(contradictions)} contradictions found")
        return result
    
    async def _create_temporal_intervals(self,
                                       temporal_events: Dict[str, TemporalEvent],
                                       evidence: List[Dict[str, Any]],
                                       backstory: str) -> Dict[str, TemporalInterval]:
        """Create temporal intervals from events"""
        intervals = {}
        
        if not temporal_events:
            return intervals
        
        # Group events by time proximity
        events_by_time = defaultdict(list)
        for event_id, event in temporal_events.items():
            if event.normalized_time is not None:
                # Round time to create time buckets
                time_bucket = round(event.normalized_time / 10) * 10
                events_by_time[time_bucket].append(event)
        
        # Create intervals from time buckets
        for time_bucket, bucket_events in events_by_time.items():
            if not bucket_events:
                continue
            
            # Calculate interval bounds
            times = [e.normalized_time for e in bucket_events if e.normalized_time is not None]
            if not times:
                continue
            
            min_time = min(times)
            max_time = max(times)
            duration = max_time - min_time
            
            # Adjust bounds to include event durations
            # Simple heuristic: expand by 20% of duration or fixed amount
            expansion = max(duration * 0.2, 5.0)
            start_time = min_time - expansion
            end_time = max_time + expansion
            
            interval_id = f"interval_{time_bucket}_{hash(str(bucket_events)) % 10000}"
            
            # Create description from event texts
            event_descriptions = [e.text[:50] for e in bucket_events[:3]]
            description = f"Events around time {time_bucket}: " + "; ".join(event_descriptions)
            
            interval = TemporalInterval(
                interval_id=interval_id,
                start_time=start_time,
                end_time=end_time,
                duration=duration + 2 * expansion,
                confidence=np.mean([e.confidence for e in bucket_events]),
                description=description,
                events=[e.event_id for e in bucket_events],
                metadata={
                    "time_bucket": time_bucket,
                    "event_count": len(bucket_events),
                    "min_event_time": min_time,
                    "max_event_time": max_time
                }
            )
            
            intervals[interval_id] = interval
        
        # Create intervals for events without normalized times
        events_without_time = [e for e in temporal_events.values() if e.normalized_time is None]
        if events_without_time:
            # Group by position in narrative
            events_by_position = defaultdict(list)
            for event in events_without_time:
                position_bucket = round(event.position / 1000) * 1000
                events_by_position[position_bucket].append(event)
            
            for position_bucket, bucket_events in events_by_position.items():
                interval_id = f"interval_pos_{position_bucket}_{hash(str(bucket_events)) % 10000}"
                
                event_descriptions = [e.text[:50] for e in bucket_events[:3]]
                description = f"Events around position {position_bucket}: " + "; ".join(event_descriptions)
                
                interval = TemporalInterval(
                    interval_id=interval_id,
                    start_time=None,
                    end_time=None,
                    duration=None,
                    confidence=np.mean([e.confidence for e in bucket_events]),
                    description=description,
                    events=[e.event_id for e in bucket_events],
                    metadata={
                        "position_bucket": position_bucket,
                        "event_count": len(bucket_events),
                        "has_normalized_time": False
                    }
                )
                
                intervals[interval_id] = interval
        
        # Store intervals
        self.intervals.update(intervals)
        
        logger.info(f"Created {len(intervals)} temporal intervals")
        return intervals
    
    async def _extract_temporal_constraints(self,
                                          intervals: Dict[str, TemporalInterval],
                                          evidence: List[Dict[str, Any]],
                                          backstory: str) -> Dict[str, TemporalConstraint]:
        """Extract temporal constraints"""
        constraints = {}
        
        if len(intervals) < 2:
            return constraints
        
        # Extract constraints from evidence
        for ev in evidence:
            if hasattr(ev, 'text'):
                text = ev.text
            elif isinstance(ev, dict) and 'text' in ev:
                text = ev['text']
            else:
                continue
            
            text_constraints = await self._extract_constraints_from_text(
                text, intervals, f"evidence_{hash(text) % 10000}"
            )
            constraints.update(text_constraints)
        
        # Extract constraints from backstory
        backstory_constraints = await self._extract_constraints_from_text(
            backstory, intervals, "backstory"
        )
        constraints.update(backstory_constraints)
        
        # Infer constraints from interval relationships
        inferred_constraints = await self._infer_constraints_from_intervals(intervals)
        constraints.update(inferred_constraints)
        
        # Store constraints
        self.constraints.update(constraints)
        
        logger.info(f"Extracted {len(constraints)} temporal constraints")
        return constraints
    
    async def _extract_constraints_from_text(self,
                                           text: str,
                                           intervals: Dict[str, TemporalInterval],
                                           source: str) -> Dict[str, TemporalConstraint]:
        """Extract temporal constraints from text"""
        constraints = {}
        
        if not text.strip():
            return constraints
        
        import re
        
        # Temporal relation patterns
        patterns = [
            # Before/after patterns
            (r'(\w+) (?:before|prior to|earlier than) (\w+)', TemporalRelation.BEFORE, TemporalConstraintType.SEQUENCE),
            (r'(\w+) (?:after|later than|following) (\w+)', TemporalRelation.AFTER, TemporalConstraintType.SEQUENCE),
            
            # During patterns
            (r'(\w+) (?:during|while|whilst) (\w+)', TemporalRelation.DURING, TemporalConstraintType.SIMULTANEITY),
            (r'(\w+) (?:at the same time as|simultaneously with) (\w+)', TemporalRelation.EQUAL, TemporalConstraintType.SIMULTANEITY),
            
            # Overlap patterns
            (r'(\w+) (?:overlaps|overlapping with) (\w+)', TemporalRelation.OVERLAPS, TemporalConstraintType.SIMULTANEITY),
            
            # Meet patterns
            (r'(\w+) (?:immediately before|right before) (\w+)', TemporalRelation.MEETS, TemporalConstraintType.SEQUENCE),
            (r'(\w+) (?:immediately after|right after) (\w+)', TemporalRelation.MEETS, TemporalConstraintType.SEQUENCE),
            
            # Start/finish patterns
            (r'(\w+) (?:starts|begins) (?:with|at the same time as) (\w+)', TemporalRelation.STARTS, TemporalConstraintType.SEQUENCE),
            (r'(\w+) (?:ends|finishes) (?:with|at the same time as) (\w+)', TemporalRelation.FINISHES, TemporalConstraintType.SEQUENCE),
            
            # Duration patterns
            (r'(\w+) (?:takes|lasts) (\d+) (?:hours|days|weeks|months|years)', None, TemporalConstraintType.DURATION),
            (r'(\w+) (?:for|over) (\d+) (?:hours|days|weeks|months|years)', None, TemporalConstraintType.DURATION),
        ]
        
        for pattern, relation, constraint_type in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            
            for match in matches:
                groups = match.groups()
                if len(groups) >= 2:
                    interval1_text = groups[0]
                    interval2_text = groups[1]
                    
                    # Find intervals matching the text
                    matching_intervals1 = self._find_intervals_matching_text(intervals, interval1_text)
                    matching_intervals2 = self._find_intervals_matching_text(intervals, interval2_text)
                    
                    if matching_intervals1 and matching_intervals2:
                        # Create constraint between matching intervals
                        for interval1 in matching_intervals1[:2]:  # Limit to 2 matches
                            for interval2 in matching_intervals2[:2]:
                                constraint_id = f"{source}_constraint_{hash(match.group(0)) % 10000}"
                                
                                # For duration constraints, extract duration
                                duration = None
                                if constraint_type == TemporalConstraintType.DURATION and len(groups) >= 3:
                                    try:
                                        duration = float(groups[1])
                                        # Convert based on unit
                                        unit = groups[2] if len(groups) > 2 else 'days'
                                        duration = self._convert_duration_to_days(duration, unit)
                                    except:
                                        duration = None
                                
                                # Determine confidence
                                confidence = self._determine_constraint_confidence(
                                    text, relation, constraint_type, interval1, interval2
                                )
                                
                                constraint = TemporalConstraint(
                                    constraint_id=constraint_id,
                                    interval1_id=interval1.interval_id,
                                    interval2_id=interval2.interval_id,
                                    relation=relation if relation else TemporalRelation.UNKNOWN,
                                    constraint_type=constraint_type,
                                    confidence=confidence,
                                    evidence=[{
                                        "text": match.group(0),
                                        "source": source,
                                        "context": text[max(0, match.start()-50):min(len(text), match.end()+50)]
                                    }],
                                    metadata={
                                        "match_text": match.group(0),
                                        "source": source,
                                        "extracted_duration": duration,
                                        "interval1_text": interval1_text,
                                        "interval2_text": interval2_text
                                    }
                                )
                                
                                constraints[constraint_id] = constraint
        
        return constraints
    
    def _find_intervals_matching_text(self, 
                                     intervals: Dict[str, TemporalInterval], 
                                     text: str) -> List[TemporalInterval]:
        """Find intervals matching text"""
        matching_intervals = []
        text_lower = text.lower()
        
        for interval in intervals.values():
            # Check if text appears in interval description
            if text_lower in interval.description.lower():
                matching_intervals.append(interval)
            
            # Check if text matches event descriptions in interval
            for event_id in interval.events:
                # In production, get event description from temporal indexer
                if text_lower in event_id.lower():
                    matching_intervals.append(interval)
                    break
        
        return matching_intervals
    
    def _convert_duration_to_days(self, duration: float, unit: str) -> float:
        """Convert duration to days"""
        unit_lower = unit.lower()
        
        if 'hour' in unit_lower:
            return duration / 24
        elif 'day' in unit_lower:
            return duration
        elif 'week' in unit_lower:
            return duration * 7
        elif 'month' in unit_lower:
            return duration * 30
        elif 'year' in unit_lower:
            return duration * 365
        else:
            return duration  # Assume days
    
    def _determine_constraint_confidence(self,
                                       text: str,
                                       relation: Optional[TemporalRelation],
                                       constraint_type: TemporalConstraintType,
                                       interval1: TemporalInterval,
                                       interval2: TemporalInterval) -> float:
        """Determine confidence in temporal constraint"""
        confidence = 0.7  # Base confidence
        
        # Adjust based on constraint type
        type_confidence = {
            TemporalConstraintType.ABSOLUTE: 0.9,
            TemporalConstraintType.RELATIVE: 0.8,
            TemporalConstraintType.SEQUENCE: 0.7,
            TemporalConstraintType.SIMULTANEITY: 0.6,
            TemporalConstraintType.DURATION: 0.5
        }
        
        confidence *= type_confidence.get(constraint_type, 0.5)
        
        # Adjust based on interval confidence
        confidence *= (interval1.confidence + interval2.confidence) / 2
        
        # Adjust based on text clarity
        text_lower = text.lower()
        clear_indicators = ['always', 'never', 'exactly', 'precisely']
        if any(indicator in text_lower for indicator in clear_indicators):
            confidence *= 1.2
        
        vague_indicators = ['maybe', 'perhaps', 'about', 'approximately']
        if any(indicator in text_lower for indicator in vague_indicators):
            confidence *= 0.8
        
        return min(max(confidence, 0.1), 1.0)
    
    async def _infer_constraints_from_intervals(self, 
                                              intervals: Dict[str, TemporalInterval]) -> Dict[str, TemporalConstraint]:
        """Infer temporal constraints from interval relationships"""
        constraints = {}
        
        if len(intervals) < 2:
            return constraints
        
        # Convert to list for easier iteration
        interval_list = list(intervals.values())
        
        # Compare each pair of intervals
        for i in range(len(interval_list)):
            for j in range(i + 1, len(interval_list)):
                interval1 = interval_list[i]
                interval2 = interval_list[j]
                
                # Skip intervals without time information
                if (interval1.start_time is None or interval1.end_time is None or
                    interval2.start_time is None or interval2.end_time is None):
                    continue
                
                # Determine temporal relation based on times
                relation = self._determine_interval_relation(interval1, interval2)
                
                if relation != TemporalRelation.UNKNOWN:
                    constraint_id = f"inferred_constraint_{interval1.interval_id}_{interval2.interval_id}"
                    
                    confidence = self._calculate_inferred_constraint_confidence(interval1, interval2, relation)
                    
                    constraint = TemporalConstraint(
                        constraint_id=constraint_id,
                        interval1_id=interval1.interval_id,
                        interval2_id=interval2.interval_id,
                        relation=relation,
                        constraint_type=TemporalConstraintType.RELATIVE,
                        confidence=confidence,
                        evidence=[{
                            "type": "inferred_from_times",
                            "interval1_times": (interval1.start_time, interval1.end_time),
                            "interval2_times": (interval2.start_time, interval2.end_time),
                            "inferred_relation": relation.value
                        }],
                        metadata={
                            "inference_method": "interval_comparison",
                            "interval1_description": interval1.description[:50],
                            "interval2_description": interval2.description[:50]
                        }
                    )
                    
                    constraints[constraint_id] = constraint
        
        return constraints
    
    def _determine_interval_relation(self, interval1: TemporalInterval, interval2: TemporalInterval) -> TemporalRelation:
        """Determine temporal relation between two intervals"""
        # Allen's interval algebra relations
        i1_start = interval1.start_time
        i1_end = interval1.end_time
        i2_start = interval2.start_time
        i2_end = interval2.end_time
        
        # Check with small epsilon for floating point comparisons
        epsilon = 1e-9
        
        if i1_end + epsilon < i2_start:
            return TemporalRelation.BEFORE
        elif i1_start - epsilon > i2_end:
            return TemporalRelation.AFTER
        elif abs(i1_start - i2_start) < epsilon and abs(i1_end - i2_end) < epsilon:
            return TemporalRelation.EQUAL
        elif i1_start - epsilon > i2_start and i1_end + epsilon < i2_end:
            return TemporalRelation.DURING
        elif i2_start - epsilon > i1_start and i2_end + epsilon < i1_end:
            return TemporalRelation.DURING  # interval2 during interval1 (inverse)
        elif i1_start < i2_start < i1_end < i2_end:
            return TemporalRelation.OVERLAPS
        elif i2_start < i1_start < i2_end < i1_end:
            return TemporalRelation.OVERLAPS  # inverse
        elif abs(i1_end - i2_start) < epsilon:
            return TemporalRelation.MEETS
        elif abs(i1_start - i2_end) < epsilon:
            return TemporalRelation.MEETS  # inverse
        elif abs(i1_start - i2_start) < epsilon and i1_end < i2_end:
            return TemporalRelation.STARTS
        elif abs(i1_start - i2_start) < epsilon and i1_end > i2_end:
            return TemporalRelation.STARTS  # inverse (started_by)
        elif abs(i1_end - i2_end) < epsilon and i1_start > i2_start:
            return TemporalRelation.FINISHES
        elif abs(i1_end - i2_end) < epsilon and i1_start < i2_start:
            return TemporalRelation.FINISHES  # inverse (finished_by)
        else:
            return TemporalRelation.UNKNOWN
    
    def _calculate_inferred_constraint_confidence(self,
                                                interval1: TemporalInterval,
                                                interval2: TemporalInterval,
                                                relation: TemporalRelation) -> float:
        """Calculate confidence for inferred constraint"""
        confidence = 0.6  # Base confidence for inferences
        
        # Adjust based on interval confidence
        confidence *= (interval1.confidence + interval2.confidence) / 2
        
        # Adjust based on relation specificity
        relation_specificity = {
            TemporalRelation.BEFORE: 0.9,
            TemporalRelation.AFTER: 0.9,
            TemporalRelation.EQUAL: 0.8,
            TemporalRelation.DURING: 0.7,
            TemporalRelation.OVERLAPS: 0.6,
            TemporalRelation.MEETS: 0.5,
            TemporalRelation.STARTS: 0.5,
            TemporalRelation.FINISHES: 0.5,
            TemporalRelation.UNKNOWN: 0.1
        }
        
        confidence *= relation_specificity.get(relation, 0.5)
        
        return min(max(confidence, 0.1), 1.0)
    
    async def _check_temporal_consistency(self,
                                        intervals: Dict[str, TemporalInterval],
                                        constraints: Dict[str, TemporalConstraint]) -> Dict[str, Any]:
        """Check temporal consistency"""
        if not constraints:
            return {
                "consistent": True,
                "consistency_score": 1.0,
                "inconsistent_constraints": [],
                "consistency_check_method": "no_constraints"
            }
        
        # Build constraint graph
        constraint_graph = self._build_constraint_graph(constraints)
        
        # Check for contradictions
        inconsistent_constraints = []
        consistency_score = 1.0
        
        # Check each constraint against inferred relations
        for constraint_id, constraint in constraints.items():
            interval1 = intervals.get(constraint.interval1_id)
            interval2 = intervals.get(constraint.interval2_id)
            
            if not interval1 or not interval2:
                continue
            
            # Skip if intervals don't have time information
            if (interval1.start_time is None or interval1.end_time is None or
                interval2.start_time is None or interval2.end_time is None):
                continue
            
            # Get inferred relation from times
            inferred_relation = self._determine_interval_relation(interval1, interval2)
            
            # Check if constraint relation is consistent with inferred relation
            if not self._relations_are_consistent(constraint.relation, inferred_relation):
                inconsistent_constraints.append({
                    "constraint_id": constraint_id,
                    "constraint_relation": constraint.relation.value,
                    "inferred_relation": inferred_relation.value,
                    "interval1": interval1.interval_id,
                    "interval2": interval2.interval_id,
                    "confidence": constraint.confidence,
                    "evidence": constraint.evidence[0]["text"] if constraint.evidence else "No evidence"
                })
        
        # Calculate consistency score
        if constraints:
            consistency_score = 1.0 - (len(inconsistent_constraints) / len(constraints))
            consistency_score = max(0.0, min(1.0, consistency_score))
        
        consistent = len(inconsistent_constraints) == 0
        
        return {
            "consistent": consistent,
            "consistency_score": consistency_score,
            "inconsistent_constraints": inconsistent_constraints,
            "inconsistent_count": len(inconsistent_constraints),
            "total_constraints": len(constraints),
            "check_method": "interval_comparison"
        }
    
    def _build_constraint_graph(self, constraints: Dict[str, TemporalConstraint]) -> nx.DiGraph:
        """Build graph of temporal constraints"""
        graph = nx.DiGraph()
        
        for constraint in constraints.values():
            graph.add_edge(
                constraint.interval1_id,
                constraint.interval2_id,
                relation=constraint.relation,
                confidence=constraint.confidence,
                constraint_id=constraint.constraint_id
            )
            
            # Add inverse relation
            inverse_relation = self._get_inverse_relation(constraint.relation)
            graph.add_edge(
                constraint.interval2_id,
                constraint.interval1_id,
                relation=inverse_relation,
                confidence=constraint.confidence,
                constraint_id=constraint.constraint_id + "_inverse"
            )
        
        return graph
    
    def _get_inverse_relation(self, relation: TemporalRelation) -> TemporalRelation:
        """Get inverse of a temporal relation"""
        inverses = {
            TemporalRelation.BEFORE: TemporalRelation.AFTER,
            TemporalRelation.AFTER: TemporalRelation.BEFORE,
            TemporalRelation.DURING: TemporalRelation.CONTAINS,
            TemporalRelation.OVERLAPS: TemporalRelation.OVERLAPPED_BY,
            TemporalRelation.MEETS: TemporalRelation.MET_BY,
            TemporalRelation.STARTS: TemporalRelation.STARTED_BY,
            TemporalRelation.FINISHES: TemporalRelation.FINISHED_BY,
            TemporalRelation.EQUAL: TemporalRelation.EQUAL,
            TemporalRelation.UNKNOWN: TemporalRelation.UNKNOWN
        }
        
        # Define inverse relations not in enum
        class ExtendedTemporalRelation(Enum):
            CONTAINS = "contains"
            OVERLAPPED_BY = "overlapped_by"
            MET_BY = "met_by"
            STARTED_BY = "started_by"
            FINISHED_BY = "finished_by"
        
        if relation == TemporalRelation.DURING:
            return TemporalRelation.UNKNOWN  # Would be CONTAINS
        elif relation == TemporalRelation.OVERLAPS:
            return TemporalRelation.UNKNOWN  # Would be OVERLAPPED_BY
        elif relation == TemporalRelation.MEETS:
            return TemporalRelation.UNKNOWN  # Would be MET_BY
        elif relation == TemporalRelation.STARTS:
            return TemporalRelation.UNKNOWN  # Would be STARTED_BY
        elif relation == TemporalRelation.FINISHES:
            return TemporalRelation.UNKNOWN  # Would be FINISHED_BY
        else:
            return inverses.get(relation, TemporalRelation.UNKNOWN)
    
    def _relations_are_consistent(self, 
                                 constraint_relation: TemporalRelation, 
                                 inferred_relation: TemporalRelation) -> bool:
        """Check if two temporal relations are consistent"""
        if constraint_relation == TemporalRelation.UNKNOWN or inferred_relation == TemporalRelation.UNKNOWN:
            return True  # Unknown relations don't contradict
        
        # Define consistent relation pairs
        consistent_pairs = [
            # Before/After consistency
            (TemporalRelation.BEFORE, TemporalRelation.BEFORE),
            (TemporalRelation.AFTER, TemporalRelation.AFTER),
            
            # Equality consistency
            (TemporalRelation.EQUAL, TemporalRelation.EQUAL),
            
            # During consistency (during implies before end and after start)
            (TemporalRelation.DURING, TemporalRelation.BEFORE),
            (TemporalRelation.DURING, TemporalRelation.AFTER),
            (TemporalRelation.DURING, TemporalRelation.DURING),
            
            # Overlap consistency
            (TemporalRelation.OVERLAPS, TemporalRelation.BEFORE),
            (TemporalRelation.OVERLAPS, TemporalRelation.AFTER),
            (TemporalRelation.OVERLAPS, TemporalRelation.OVERLAPS),
            
            # Temporal ordering consistency
            # If constraint says A before B, inferred can't say A after B
        ]
        
        # Check for direct contradictions
        contradictions = [
            (TemporalRelation.BEFORE, TemporalRelation.AFTER),
            (TemporalRelation.AFTER, TemporalRelation.BEFORE),
            (TemporalRelation.DURING, TemporalRelation.EQUAL),  # During is not equal
            (TemporalRelation.EQUAL, TemporalRelation.DURING),  # Equal is not during
        ]
        
        if (constraint_relation, inferred_relation) in contradictions:
            return False
        
        # Check if relations are in consistent pairs
        if (constraint_relation, inferred_relation) in consistent_pairs:
            return True
        
        # Default: assume consistent unless proven otherwise
        return True
    
    async def _reconstruct_timeline(self,
                                   intervals: Dict[str, TemporalInterval],
                                   constraints: Dict[str, TemporalConstraint]) -> Optional[List[Dict[str, Any]]]:
        """Reconstruct timeline from intervals and constraints"""
        if not intervals:
            return None
        
        # Get intervals with time information
        timed_intervals = [i for i in intervals.values() 
                          if i.start_time is not None and i.end_time is not None]
        
        if not timed_intervals:
            return None
        
        # Sort intervals by start time
        timed_intervals.sort(key=lambda x: x.start_time)
        
        # Create timeline segments
        timeline = []
        current_segment = []
        current_end = None
        
        for interval in timed_intervals:
            if not current_segment:
                current_segment.append(interval)
                current_end = interval.end_time
            elif interval.start_time <= current_end + 10:  # 10-day threshold for grouping
                # Add to current segment
                current_segment.append(interval)
                current_end = max(current_end, interval.end_time)
            else:
                # Start new segment
                if current_segment:
                    timeline.append(self._create_timeline_segment(current_segment))
                current_segment = [interval]
                current_end = interval.end_time
        
        # Add last segment
        if current_segment:
            timeline.append(self._create_timeline_segment(current_segment))
        
        # Sort timeline segments by time
        timeline.sort(key=lambda x: x.get('start_time', 0))
        
        return timeline
    
    def _create_timeline_segment(self, intervals: List[TemporalInterval]) -> Dict[str, Any]:
        """Create timeline segment from intervals"""
        if not intervals:
            return {}
        
        # Calculate segment bounds
        start_times = [i.start_time for i in intervals if i.start_time is not None]
        end_times = [i.end_time for i in intervals if i.end_time is not None]
        
        if not start_times or not end_times:
            return {}
        
        segment_start = min(start_times)
        segment_end = max(end_times)
        segment_duration = segment_end - segment_start
        
        # Get event descriptions
        event_descriptions = []
        for interval in intervals[:5]:  # Limit to 5 intervals
            event_descriptions.append(interval.description[:100])
        
        return {
            "segment_id": f"segment_{hash(str(intervals)) % 10000}",
            "start_time": segment_start,
            "end_time": segment_end,
            "duration": segment_duration,
            "interval_count": len(intervals),
            "event_descriptions": event_descriptions,
            "confidence": np.mean([i.confidence for i in intervals]),
            "intervals": [i.interval_id for i in intervals]
        }
    
    async def _find_temporal_contradictions(self,
                                           consistency_results: Dict[str, Any],
                                           intervals: Dict[str, TemporalInterval],
                                           constraints: Dict[str, TemporalConstraint]) -> List[Dict[str, Any]]:
        """Find temporal contradictions"""
        contradictions = []
        
        # Add inconsistent constraints from consistency check
        inconsistent_constraints = consistency_results.get("inconsistent_constraints", [])
        contradictions.extend(inconsistent_constraints)
        
        # Check for timeline gaps
        timeline_gaps = await self._find_timeline_gaps(intervals)
        contradictions.extend(timeline_gaps)
        
        # Check for duration violations
        duration_violations = await self._find_duration_violations(constraints, intervals)
        contradictions.extend(duration_violations)
        
        # Check for impossible sequences
        impossible_sequences = await self._find_impossible_sequences(constraints, intervals)
        contradictions.extend(impossible_sequences)
        
        # Add contradiction metadata
        for i, contradiction in enumerate(contradictions):
            if "contradiction_id" not in contradiction:
                contradiction["contradiction_id"] = f"temp_contradiction_{i}"
            if "contradiction_type" not in contradiction:
                contradiction["contradiction_type"] = ContradictionType.TEMPORAL.value
            if "severity" not in contradiction:
                contradiction["severity"] = "medium"
            if "repair_suggestions" not in contradiction:
                contradiction["repair_suggestions"] = [
                    "Review temporal relationships between events",
                    "Adjust event timing to resolve contradictions",
                    "Add explicit time markers to clarify sequence"
                ]
        
        return contradictions
    
    async def _find_timeline_gaps(self, intervals: Dict[str, TemporalInterval]) -> List[Dict[str, Any]]:
        """Find gaps in timeline"""
        gaps = []
        
        # Get timed intervals
        timed_intervals = [i for i in intervals.values() 
                          if i.start_time is not None and i.end_time is not None]
        
        if len(timed_intervals) < 2:
            return gaps
        
        # Sort by start time
        timed_intervals.sort(key=lambda x: x.start_time)
        
        # Find gaps between consecutive intervals
        for i in range(len(timed_intervals) - 1):
            interval1 = timed_intervals[i]
            interval2 = timed_intervals[i + 1]
            
            gap = interval2.start_time - interval1.end_time
            
            if gap > 365:  # More than a year gap
                gap_info = {
                    "type": "timeline_gap",
                    "description": f"Large temporal gap of {gap:.1f} days between events",
                    "interval1": interval1.interval_id,
                    "interval2": interval2.interval_id,
                    "gap_duration": gap,
                    "interval1_description": interval1.description[:100],
                    "interval2_description": interval2.description[:100],
                    "confidence": (interval1.confidence + interval2.confidence) / 2,
                    "severity": "medium" if gap > 365 else "low"
                }
                
                gaps.append(gap_info)
        
        return gaps
    
    async def _find_duration_violations(self,
                                       constraints: Dict[str, TemporalConstraint],
                                       intervals: Dict[str, TemporalInterval]) -> List[Dict[str, Any]]:
        """Find duration violations"""
        violations = []
        
        # Check duration constraints
        for constraint in constraints.values():
            if constraint.constraint_type == TemporalConstraintType.DURATION:
                interval = intervals.get(constraint.interval1_id)
                if not interval or interval.duration is None:
                    continue
                
                # Get extracted duration from constraint metadata
                extracted_duration = constraint.metadata.get("extracted_duration")
                if extracted_duration is None:
                    continue
                
                # Check if interval duration matches constraint
                duration_ratio = interval.duration / extracted_duration if extracted_duration > 0 else 1.0
                
                # Allow some tolerance (e.g., 50% difference)
                if duration_ratio < 0.5 or duration_ratio > 2.0:
                    violation = {
                        "type": "duration_violation",
                        "description": f"Interval duration ({interval.duration:.1f} days) doesn't match constraint ({extracted_duration:.1f} days)",
                        "constraint_id": constraint.constraint_id,
                        "interval_id": interval.interval_id,
                        "actual_duration": interval.duration,
                        "expected_duration": extracted_duration,
                        "duration_ratio": duration_ratio,
                        "confidence": constraint.confidence * interval.confidence,
                        "severity": "medium"
                    }
                    
                    violations.append(violation)
        
        return violations
    
    async def _find_impossible_sequences(self,
                                        constraints: Dict[str, TemporalConstraint],
                                        intervals: Dict[str, TemporalInterval]) -> List[Dict[str, Any]]:
        """Find impossible temporal sequences"""
        violations = []
        
        # Check for circular constraints (A before B, B before C, C before A)
        constraint_graph = self._build_constraint_graph(constraints)
        
        try:
            # Find cycles in constraint graph
            cycles = list(nx.simple_cycles(constraint_graph))
            
            for cycle in cycles[:5]:  # Limit to 5 cycles
                if len(cycle) >= 3:  # Meaningful cycle needs at least 3 nodes
                    cycle_description = " -> ".join(cycle)
                    
                    violation = {
                        "type": "temporal_cycle",
                        "description": f"Circular temporal constraints detected: {cycle_description}",
                        "cycle": cycle,
                        "cycle_length": len(cycle),
                        "confidence": 0.8,
                        "severity": "high"
                    }
                    
                    violations.append(violation)
        except Exception as e:
            logger.debug(f"Error finding cycles: {e}")
        
        return violations
    
    def _calculate_temporal_metrics(self,
                                  intervals: Dict[str, TemporalInterval],
                                  constraints: Dict[str, TemporalConstraint],
                                  contradictions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate temporal metrics"""
        if not intervals:
            return {
                "temporal_coverage": 0.0,
                "constraint_density": 0.0,
                "timeline_completeness": 0.0,
                "temporal_consistency": 1.0
            }
        
        # Calculate temporal coverage
        timed_intervals = [i for i in intervals.values() 
                          if i.start_time is not None and i.end_time is not None]
        
        temporal_coverage = len(timed_intervals) / len(intervals) if intervals else 0.0
        
        # Calculate constraint density
        possible_constraints = len(intervals) * (len(intervals) - 1) / 2
        constraint_density = len(constraints) / possible_constraints if possible_constraints > 0 else 0.0
        
        # Calculate timeline completeness
        timeline_completeness = 0.0
        if timed_intervals:
            # Check if we have constraints covering different time periods
            unique_time_periods = len(set((i.start_time, i.end_time) for i in timed_intervals))
            timeline_completeness = unique_time_periods / len(timed_intervals)
        
        # Calculate temporal consistency
        temporal_consistency = 1.0 - (len(contradictions) / max(len(constraints), 1))
        temporal_consistency = max(0.0, min(1.0, temporal_consistency))
        
        return {
            "temporal_coverage": temporal_coverage,
            "constraint_density": constraint_density,
            "timeline_completeness": timeline_completeness,
            "temporal_consistency": temporal_consistency,
            "timed_intervals": len(timed_intervals),
            "untimed_intervals": len(intervals) - len(timed_intervals),
            "total_constraints": len(constraints),
            "contradictions": len(contradictions)
        }
    
    def _summarize_timeline(self, timeline: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Summarize timeline"""
        if not timeline:
            return {"empty": True}
        
        # Calculate overall timeline metrics
        start_times = [s.get('start_time', 0) for s in timeline]
        end_times = [s.get('end_time', 0) for s in timeline]
        durations = [s.get('duration', 0) for s in timeline]
        
        if not start_times or not end_times:
            return {"empty": True}
        
        total_start = min(start_times)
        total_end = max(end_times)
        total_duration = total_end - total_start
        average_segment_duration = np.mean(durations) if durations else 0
        
        # Count events in timeline
        total_intervals = sum(s.get('interval_count', 0) for s in timeline)
        
        summary = {
            "segment_count": len(timeline),
            "total_intervals": total_intervals,
            "timeline_start": total_start,
            "timeline_end": total_end,
            "total_duration": total_duration,
            "average_segment_duration": average_segment_duration,
            "segments": [
                {
                    "segment_id": s.get('segment_id', 'unknown'),
                    "interval_count": s.get('interval_count', 0),
                    "duration": s.get('duration', 0),
                    "start_time": s.get('start_time', 0),
                    "end_time": s.get('end_time', 0)
                }
                for s in timeline[:5]  # First 5 segments
            ]
        }
        
        return summary
    
    def _get_key_temporal_relationships(self, constraints: Dict[str, TemporalConstraint]) -> List[Dict[str, Any]]:
        """Get key temporal relationships"""
        if not constraints:
            return []
        
        # Sort by confidence
        sorted_constraints = sorted(
            constraints.values(),
            key=lambda c: c.confidence,
            reverse=True
        )
        
        key_relationships = []
        for constraint in sorted_constraints[:10]:  # Top 10
            relationship = {
                "constraint_id": constraint.constraint_id,
                "interval1": constraint.interval1_id,
                "interval2": constraint.interval2_id,
                "relation": constraint.relation.value,
                "constraint_type": constraint.constraint_type.value,
                "confidence": constraint.confidence,
                "evidence": constraint.evidence[0]["text"][:100] if constraint.evidence else "No evidence"
            }
            
            key_relationships.append(relationship)
        
        return key_relationships
    
    def visualize_timeline(self,
                          timeline: List[Dict[str, Any]],
                          output_path: Optional[Path] = None):
        """Visualize timeline"""
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        from datetime import datetime, timedelta
        
        if not timeline:
            logger.warning("No timeline to visualize")
            return
        
        fig, ax = plt.subplots(figsize=(15, 8))
        
        # Convert times to datetime for visualization
        base_date = datetime(2000, 1, 1)
        
        # Create bars for each segment
        for i, segment in enumerate(timeline):
            start_time = segment.get('start_time', 0)
            end_time = segment.get('end_time', 0)
            duration = segment.get('duration', 0)
            
            if duration <= 0:
                continue
            
            # Convert to datetime
            start_date = base_date + timedelta(days=start_time)
            end_date = base_date + timedelta(days=end_time)
            
            # Create bar
            bar_height = 1.0
            bar_bottom = i * 1.5
            
            ax.barh(
                bar_bottom,
                width=duration,
                left=start_time,
                height=bar_height,
                alpha=0.7,
                color=plt.cm.viridis(i / len(timeline))
            )
            
            # Add label
            label = f"Segment {i+1}: {segment.get('interval_count', 0)} events"
            ax.text(
                start_time + duration/2,
                bar_bottom,
                label,
                ha='center',
                va='center',
                fontsize=8,
                color='white'
            )
        
        # Formatting
        ax.set_xlabel('Time (days since reference)')
        ax.set_ylabel('Timeline Segments')
        ax.set_title('Narrative Timeline')
        ax.set_yticks([])
        
        # Add grid
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved timeline visualization to {output_path}")
        else:
            plt.show()
    
    def get_reasoning_summary(self) -> Dict[str, Any]:
        """Get summary of temporal reasoning"""
        return {
            "total_intervals": len(self.intervals),
            "total_constraints": len(self.constraints),
            "timed_intervals": len([i for i in self.intervals.values() 
                                   if i.start_time is not None and i.end_time is not None]),
            "constraint_types": self._count_constraint_types(),
            "most_common_relation": max(
                self._count_relation_types().items(),
                key=lambda x: x[1]
            )[0] if self.constraints else "none"
        }
    
    def _count_constraint_types(self) -> Dict[str, int]:
        """Count constraints by type"""
        counts = defaultdict(int)
        
        for constraint in self.constraints.values():
            counts[constraint.constraint_type.value] += 1
        
        return dict(counts)
    
    def _count_relation_types(self) -> Dict[str, int]:
        """Count relations by type"""
        counts = defaultdict(int)
        
        for constraint in self.constraints.values():
            counts[constraint.relation.value] += 1
        
        return dict(counts)
    
    def clear_reasoning(self):
        """Clear all temporal reasoning data"""
        self.intervals.clear()
        self.constraints.clear()
        self.temporal_indexer = TemporalIndexer(self.config)
        self.consistency_cache.clear()
        logger.info("All temporal reasoning data cleared")