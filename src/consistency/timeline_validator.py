"""
Advanced timeline validation for narrative sequences.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass
import re
import numpy as np
from collections import defaultdict
import networkx as nx
from enum import Enum

class TemporalRelation(Enum):
    """Temporal relations between events."""
    BEFORE = "before"
    AFTER = "after"
    DURING = "during"
    OVERLAPS = "overlaps"
    MEETS = "meets"
    STARTS = "starts"
    FINISHES = "finishes"
    EQUALS = "equals"
    CONTAINS = "contains"

@dataclass
class TimePoint:
    """A point in the narrative timeline."""
    value: Optional[datetime] = None
    relative_position: Optional[str] = None  # e.g., "beginning", "middle", "end"
    uncertainty: float = 0.0  # 0-1, where 0 is certain
    
    def __str__(self):
        if self.value:
            return self.value.isoformat()
        elif self.relative_position:
            return f"relative:{self.relative_position}"
        else:
            return "unknown"

@dataclass
class TimeInterval:
    """An interval in the narrative timeline."""
    start: TimePoint
    end: TimePoint
    duration: Optional[timedelta] = None
    description: str = ""
    
    def __post_init__(self):
        if self.duration is None and self.start.value and self.end.value:
            self.duration = self.end.value - self.start.value

@dataclass
class NarrativeEvent:
    """An event in the narrative."""
    id: str
    description: str
    time_interval: TimeInterval
    characters: List[str]
    location: Optional[str] = None
    importance: float = 0.5  # 0-1 scale
    certainty: float = 0.8  # 0-1 scale
    
    def __str__(self):
        return f"{self.id}: {self.description}"

class TimelineValidator:
    """Validates temporal consistency in narratives."""
    
    def __init__(self):
        self.events: Dict[str, NarrativeEvent] = {}
        self.temporal_constraints: List[Tuple[str, str, TemporalRelation]] = []
        self.timeline_graph = nx.DiGraph()
        
        # Temporal expression patterns
        self.date_patterns = [
            (r'\d{4}-\d{2}-\d{2}', '%Y-%m-%d'),
            (r'\d{2}/\d{2}/\d{4}', '%d/%m/%Y'),
            (r'\d{1,2} (January|February|March|April|May|June|July|August|September|October|November|December) \d{4}', '%d %B %Y')
        ]
        
        self.time_patterns = [
            (r'\d{1,2}:\d{2}(:\d{2})?', '%H:%M'),
            (r'\d{1,2}:\d{2} (AM|PM)', '%I:%M %p')
        ]
        
        self.duration_patterns = [
            (r'(\d+) (seconds?|minutes?|hours?|days?|weeks?|months?|years?)', 1),
            (r'a (second|minute|hour|day|week|month|year)', 1),
            (r'several (seconds?|minutes?|hours?|days?|weeks?|months?|years?)', 3),
            (r'many (seconds?|minutes?|hours?|days?|weeks?|months?|years?)', 5)
        ]
        
        self.relative_time_patterns = [
            (r'(the )?(next|following|subsequent)', 1, 'after'),
            (r'(the )?(previous|prior|earlier)', -1, 'before'),
            (r'later that (day|night|morning|afternoon|evening)', 0, 'same_day'),
            (r'the (day|week|month|year) (before|after)', 1, 'relative')
        ]
    
    def add_event(self, event: NarrativeEvent):
        """Add an event to the timeline."""
        self.events[event.id] = event
        self.timeline_graph.add_node(event.id, event=event)
    
    def extract_temporal_expressions(self, text: str) -> Dict[str, List[Dict]]:
        """
        Extract temporal expressions from text.
        
        Returns:
            Dictionary with 'dates', 'times', 'durations', 'relative_times'
        """
        results = {
            'dates': [],
            'times': [],
            'durations': [],
            'relative_times': []
        }
        
        # Extract dates
        for pattern, date_format in self.date_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                try:
                    date = datetime.strptime(match.group(), date_format)
                    results['dates'].append({
                        'text': match.group(),
                        'value': date,
                        'span': match.span()
                    })
                except ValueError:
                    continue
        
        # Extract times
        for pattern, time_format in self.time_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    time_str = match.group()
                    time = datetime.strptime(time_str, time_format)
                    results['times'].append({
                        'text': match.group(),
                        'value': time,
                        'span': match.span()
                    })
                except ValueError:
                    continue
        
        # Extract durations
        for pattern, multiplier in self.duration_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                if match.group(1).isdigit():
                    amount = int(match.group(1))
                else:
                    amount = multiplier
                
                unit = match.group(2) if len(match.groups()) > 1 else match.group(1)
                
                # Convert to timedelta
                duration = self._parse_duration(amount, unit)
                if duration:
                    results['durations'].append({
                        'text': match.group(),
                        'value': duration,
                        'amount': amount,
                        'unit': unit,
                        'span': match.span()
                    })
        
        # Extract relative times
        for pattern, direction, rel_type in self.relative_time_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                results['relative_times'].append({
                    'text': match.group(),
                    'direction': direction,
                    'type': rel_type,
                    'span': match.span()
                })
        
        return results
    
    def _parse_duration(self, amount: int, unit: str) -> Optional[timedelta]:
        """Convert duration description to timedelta."""
        unit = unit.lower().rstrip('s')  # Remove plural
        
        conversions = {
            'second': timedelta(seconds=1),
            'minute': timedelta(minutes=1),
            'hour': timedelta(hours=1),
            'day': timedelta(days=1),
            'week': timedelta(weeks=1),
            'month': timedelta(days=30),  # Approximation
            'year': timedelta(days=365)   # Approximation
        }
        
        if unit in conversions:
            return amount * conversions[unit]
        return None
    
    def infer_temporal_relations(self, event1: NarrativeEvent, 
                               event2: NarrativeEvent) -> List[TemporalRelation]:
        """Infer temporal relations between two events."""
        relations = []
        
        # Compare time intervals
        t1 = event1.time_interval
        t2 = event2.time_interval
        
        # If we have exact times
        if (t1.start.value and t1.end.value and 
            t2.start.value and t2.end.value):
            
            if t1.end.value < t2.start.value:
                relations.append(TemporalRelation.BEFORE)
            elif t2.end.value < t1.start.value:
                relations.append(TemporalRelation.AFTER)
            elif t1.start.value <= t2.start.value and t1.end.value >= t2.end.value:
                relations.append(TemporalRelation.CONTAINS)
            elif t2.start.value <= t1.start.value and t2.end.value >= t1.end.value:
                relations.append(TemporalRelation.DURING)
            elif t1.start.value == t2.start.value and t1.end.value == t2.end.value:
                relations.append(TemporalRelation.EQUALS)
            elif t1.end.value == t2.start.value:
                relations.append(TemporalRelation.MEETS)
            elif (t1.start.value < t2.start.value < t1.end.value and 
                  t1.end.value < t2.end.value):
                relations.append(TemporalRelation.OVERLAPS)
        
        # If we have relative positions
        elif (t1.start.relative_position and t2.start.relative_position):
            positions = ['beginning', 'middle', 'end']
            pos1 = positions.index(t1.start.relative_position)
            pos2 = positions.index(t2.start.relative_position)
            
            if pos1 < pos2:
                relations.append(TemporalRelation.BEFORE)
            elif pos1 > pos2:
                relations.append(TemporalRelation.AFTER)
            else:
                relations.append(TemporalRelation.EQUALS)
        
        return relations
    
    def add_temporal_constraint(self, event1_id: str, event2_id: str, 
                              relation: TemporalRelation):
        """Add a temporal constraint between events."""
        if event1_id not in self.events or event2_id not in self.events:
            raise ValueError("Event not found")
        
        self.temporal_constraints.append((event1_id, event2_id, relation))
        
        # Add to graph
        if relation == TemporalRelation.BEFORE:
            self.timeline_graph.add_edge(event1_id, event2_id, relation='before')
        elif relation == TemporalRelation.AFTER:
            self.timeline_graph.add_edge(event2_id, event1_id, relation='before')
        elif relation == TemporalRelation.EQUALS:
            # For equality, we could create a special node or use equivalence class
            pass
    
    def check_consistency(self) -> Dict[str, Any]:
        """
        Check consistency of the timeline.
        
        Returns:
            Dictionary with consistency results and any conflicts
        """
        results = {
            'is_consistent': True,
            'conflicts': [],
            'violations': [],
            'suggestions': []
        }
        
        # Check for cycles in the timeline graph (temporal paradoxes)
        try:
            cycles = list(nx.find_cycle(self.timeline_graph))
            if cycles:
                results['is_consistent'] = False
                results['conflicts'].append({
                    'type': 'temporal_cycle',
                    'description': f"Found temporal cycle: {cycles}",
                    'severity': 'high'
                })
        except nx.NetworkXNoCycle:
            pass  # No cycles found
        
        # Check individual constraints for consistency
        for i, (e1_id, e2_id, relation) in enumerate(self.temporal_constraints):
            event1 = self.events[e1_id]
            event2 = self.events[e2_id]
            
            # Get inferred relations
            inferred_relations = self.infer_temporal_relations(event1, event2)
            
            # Check if constraint matches inferred relations
            if inferred_relations and relation not in inferred_relations:
                results['violations'].append({
                    'constraint_index': i,
                    'event1': e1_id,
                    'event2': e2_id,
                    'expected_relation': relation.value,
                    'inferred_relations': [r.value for r in inferred_relations],
                    'severity': 'medium'
                })
        
        # Check for gaps in timeline
        gaps = self._find_timeline_gaps()
        if gaps:
            results['suggestions'].append({
                'type': 'timeline_gaps',
                'gaps': gaps,
                'description': f"Found {len(gaps)} potential gaps in timeline"
            })
        
        # Check event durations for plausibility
        implausible = self._check_duration_plausibility()
        if implausible:
            results['suggestions'].extend(implausible)
        
        return results
    
    def _find_timeline_gaps(self) -> List[Dict]:
        """Find gaps in the timeline where no events are known."""
        if len(self.events) < 2:
            return []
        
        # Get events with known times
        timed_events = []
        for event in self.events.values():
            if (event.time_interval.start.value and 
                event.time_interval.end.value):
                timed_events.append(event)
        
        if len(timed_events) < 2:
            return []
        
        # Sort by start time
        timed_events.sort(key=lambda e: e.time_interval.start.value)
        
        gaps = []
        for i in range(len(timed_events) - 1):
            current_end = timed_events[i].time_interval.end.value
            next_start = timed_events[i + 1].time_interval.start.value
            
            if next_start - current_end > timedelta(days=1):  # Threshold
                gap_duration = next_start - current_end
                gaps.append({
                    'between': (timed_events[i].id, timed_events[i + 1].id),
                    'duration': gap_duration,
                    'start': current_end,
                    'end': next_start
                })
        
        return gaps
    
    def _check_duration_plausibility(self) -> List[Dict]:
        """Check if event durations are plausible."""
        suggestions = []
        
        for event in self.events.values():
            duration = event.time_interval.duration
            
            if duration:
                # Check based on event type/description
                event_lower = event.description.lower()
                
                # Heuristic checks
                if 'conversation' in event_lower and duration > timedelta(hours=2):
                    suggestions.append({
                        'type': 'implausible_duration',
                        'event': event.id,
                        'description': event.description,
                        'duration': duration,
                        'issue': 'Conversation seems unusually long',
                        'suggestion': 'Consider breaking into multiple shorter conversations'
                    })
                
                if 'travel' in event_lower:
                    # Check if travel time matches plausible speeds
                    pass
                
                if 'battle' in event_lower and duration > timedelta(days=30):
                    suggestions.append({
                        'type': 'implausible_duration',
                        'event': event.id,
                        'description': event.description,
                        'duration': duration,
                        'issue': 'Battle seems unusually long',
                        'suggestion': 'Historical battles rarely lasted this long'
                    })
        
        return suggestions
    
    def resolve_conflict(self, conflict: Dict) -> List[Dict]:
        """Generate suggestions to resolve a temporal conflict."""
        suggestions = []
        
        if conflict['type'] == 'temporal_cycle':
            cycle = conflict.get('cycle', [])
            if cycle:
                # Suggest removing one constraint in the cycle
                for edge in cycle:
                    suggestions.append({
                        'action': 'remove_constraint',
                        'from': edge[0],
                        'to': edge[1],
                        'reason': f'Breaks cycle: {cycle}',
                        'impact': 'low'
                    })
        
        elif conflict['type'] == 'constraint_violation':
            # Suggest adjusting event times
            event1 = self.events[conflict['event1']]
            event2 = self.events[conflict['event2']]
            
            suggestions.append({
                'action': 'adjust_event_time',
                'event': conflict['event1'],
                'adjustment': 'move earlier',
                'reason': f'To satisfy {conflict["expected_relation"]} relation with {conflict["event2"]}'
            })
            
            suggestions.append({
                'action': 'adjust_event_time',
                'event': conflict['event2'],
                'adjustment': 'move later',
                'reason': f'To satisfy {conflict["expected_relation"]} relation with {conflict["event1"]}'
            })
        
        return suggestions
    
    def create_timeline_visualization(self) -> Dict:
        """Create a structured timeline for visualization."""
        timeline = {
            'events': [],
            'segments': [],
            'timescale': 'relative'  # or 'absolute'
        }
        
        # Sort events by inferred order
        if nx.is_directed_acyclic_graph(self.timeline_graph):
            try:
                topological_order = list(nx.topological_sort(self.timeline_graph))
                
                for i, event_id in enumerate(topological_order):
                    event = self.events[event_id]
                    timeline['events'].append({
                        'id': event_id,
                        'description': event.description,
                        'order': i,
                        'time': str(event.time_interval.start),
                        'duration': str(event.time_interval.duration) if event.time_interval.duration else None,
                        'characters': event.characters,
                        'location': event.location,
                        'importance': event.importance
                    })
            except nx.NetworkXError:
                # Graph has cycles, can't do topological sort
                pass
        
        # Create timeline segments (grouped events)
        timeline['segments'] = self._create_timeline_segments()
        
        return timeline
    
    def _create_timeline_segments(self) -> List[Dict]:
        """Group events into timeline segments."""
        segments = []
        
        # Group by location or time proximity
        location_groups = defaultdict(list)
        for event in self.events.values():
            if event.location:
                location_groups[event.location].append(event.id)
        
        for location, event_ids in location_groups.items():
            if len(event_ids) > 1:
                segments.append({
                    'type': 'location',
                    'name': f"Events at {location}",
                    'events': event_ids,
                    'duration': self._calculate_segment_duration(event_ids)
                })
        
        # Group by character involvement
        character_groups = defaultdict(list)
        for event in self.events.values():
            for char in event.characters:
                character_groups[char].append(event.id)
        
        for character, event_ids in character_groups.items():
            if len(event_ids) > 1:
                segments.append({
                    'type': 'character',
                    'name': f"{character}'s storyline",
                    'events': event_ids,
                    'duration': self._calculate_segment_duration(event_ids)
                })
        
        return segments
    
    def _calculate_segment_duration(self, event_ids: List[str]) -> Optional[timedelta]:
        """Calculate total duration of events in a segment."""
        total_duration = timedelta()
        for event_id in event_ids:
            event = self.events[event_id]
            if event.time_interval.duration:
                total_duration += event.time_interval.duration
        
        return total_duration if total_duration > timedelta() else None
    
    def export_timeline(self, format: str = 'json') -> Dict:
        """Export timeline in specified format."""
        timeline_data = {
            'events': {},
            'constraints': [],
            'metadata': {
                'total_events': len(self.events),
                'generated_at': datetime.now().isoformat()
            }
        }
        
        # Export events
        for event_id, event in self.events.items():
            timeline_data['events'][event_id] = {
                'description': event.description,
                'start': str(event.time_interval.start),
                'end': str(event.time_interval.end),
                'duration': str(event.time_interval.duration) if event.time_interval.duration else None,
                'characters': event.characters,
                'location': event.location,
                'importance': event.importance,
                'certainty': event.certainty
            }
        
        # Export constraints
        for e1_id, e2_id, relation in self.temporal_constraints:
            timeline_data['constraints'].append({
                'event1': e1_id,
                'event2': e2_id,
                'relation': relation.value
            })
        
        # Add consistency check results
        consistency = self.check_consistency()
        timeline_data['consistency'] = {
            'is_consistent': consistency['is_consistent'],
            'has_conflicts': len(consistency['conflicts']) > 0,
            'conflict_count': len(consistency['conflicts'])
        }
        
        return timeline_data
    
    def validate(self) -> Dict[str, Any]:
        """
        Validate the timeline for consistency.
        
        Returns:
            Validation results with conflicts and consistency status
        """
        return self.check_consistency()
    
    def extract_timeline(self, text: str) -> Dict[str, Any]:
        """
        Extract timeline information from text.
        
        Args:
            text: Narrative text to analyze
            
        Returns:
            Extracted timeline information
        """
        # Extract temporal expressions
        temporal_data = self.extract_temporal_expressions(text)
        
        # Create timeline structure
        timeline_info = {
            'temporal_expressions': temporal_data,
            'events': [
                {
                    'id': event.id,
                    'date': event.date.isoformat() if event.date else None,
                    'description': event.description,
                    'characters': event.characters
                }
                for event in self.events
            ],
            'consistency': self.check_consistency()
        }
        
        return timeline_info
        return timeline_data