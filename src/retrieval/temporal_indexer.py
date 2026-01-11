"""Temporal indexing and retrieval for narrative timelines"""
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
import logging
from dataclasses import dataclass, field
import re
from datetime import datetime, timedelta
from collections import defaultdict, deque
import networkx as nx

from config.paths import paths
from config.settings import config

logger = logging.getLogger(__name__)

@dataclass
class TemporalEvent:
    """Temporal event representation"""
    event_id: str
    text: str
    chunk_id: str
    position: int
    temporal_expressions: List[str]
    normalized_time: Optional[float] = None
    time_type: str = "relative"  # relative, absolute, ordinal
    confidence: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "event_id": self.event_id,
            "text": self.text,
            "chunk_id": self.chunk_id,
            "position": self.position,
            "temporal_expressions": self.temporal_expressions,
            "normalized_time": self.normalized_time,
            "time_type": self.time_type,
            "confidence": self.confidence,
            "metadata": self.metadata
        }

@dataclass
class TimelineSegment:
    """Segment of narrative timeline"""
    segment_id: str
    events: List[TemporalEvent]
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    duration: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

class TemporalIndexer:
    """Temporal indexer for narrative timelines"""
    
    def __init__(self, config):
        self.config = config
        
        # Temporal data structures
        self.events: Dict[str, TemporalEvent] = {}
        self.timeline_segments: Dict[str, TimelineSegment] = {}
        self.temporal_graph = nx.DiGraph()  # Directed graph for temporal relationships
        self.time_references = defaultdict(list)
        
        # Temporal expression patterns
        self._compile_patterns()
        
        # Time normalization parameters
        self.time_anchor = 0.0  # Anchor point for relative times
        self.time_scale = 1.0
        
        logger.info("TemporalIndexer initialized")
    
    def _compile_patterns(self):
        """Compile regex patterns for temporal expressions"""
        self.patterns = {
            # Absolute dates
            'absolute_date': re.compile(r'\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b'),
            'year': re.compile(r'\b(?:in )?(\d{4})\b'),
            'month_year': re.compile(r'\b(?:January|February|March|April|May|June|July|'
                                   r'August|September|October|November|December)[, ]+(\d{4})\b', 
                                   re.IGNORECASE),
            
            # Relative times
            'days_ago': re.compile(r'\b(\d+) days? ago\b', re.IGNORECASE),
            'weeks_ago': re.compile(r'\b(\d+) weeks? ago\b', re.IGNORECASE),
            'months_ago': re.compile(r'\b(\d+) months? ago\b', re.IGNORECASE),
            'years_ago': re.compile(r'\b(\d+) years? ago\b', re.IGNORECASE),
            
            'in_days': re.compile(r'\bin (\d+) days?\b', re.IGNORECASE),
            'in_weeks': re.compile(r'\bin (\d+) weeks?\b', re.IGNORECASE),
            'in_months': re.compile(r'\bin (\d+) months?\b', re.IGNORECASE),
            'in_years': re.compile(r'\bin (\d+) years?\b', re.IGNORECASE),
            
            # Time of day
            'time_of_day': re.compile(r'\b(\d{1,2}):(\d{2})\s*(?:am|pm)?\b', re.IGNORECASE),
            'am_pm': re.compile(r'\b(\d{1,2})\s*(am|pm)\b', re.IGNORECASE),
            
            # Ordinal sequences
            'first': re.compile(r'\b(first|1st)\b', re.IGNORECASE),
            'second': re.compile(r'\b(second|2nd)\b', re.IGNORECASE),
            'third': re.compile(r'\b(third|3rd)\b', re.IGNORECASE),
            'fourth': re.compile(r'\b(fourth|4th)\b', re.IGNORECASE),
            'fifth': re.compile(r'\b(fifth|5th)\b', re.IGNORECASE),
            'last': re.compile(r'\blast\b', re.IGNORECASE),
            'next': re.compile(r'\bnext\b', re.IGNORECASE),
            'previous': re.compile(r'\bprevious\b', re.IGNORECASE),
            
            # Temporal adverbs
            'now': re.compile(r'\bnow\b', re.IGNORECASE),
            'today': re.compile(r'\btoday\b', re.IGNORECASE),
            'tomorrow': re.compile(r'\btomorrow\b', re.IGNORECASE),
            'yesterday': re.compile(r'\byesterday\b', re.IGNORECASE),
            'soon': re.compile(r'\bsoon\b', re.IGNORECASE),
            'later': re.compile(r'\blater\b', re.IGNORECASE),
            'earlier': re.compile(r'\bearlier\b', re.IGNORECASE),
            
            # Seasons
            'spring': re.compile(r'\bspring\b', re.IGNORECASE),
            'summer': re.compile(r'\bsummer\b', re.IGNORECASE),
            'autumn': re.compile(r'\bautumn|fall\b', re.IGNORECASE),
            'winter': re.compile(r'\bwinter\b', re.IGNORECASE),
            
            # Temporal relationships
            'after': re.compile(r'\bafter\b', re.IGNORECASE),
            'before': re.compile(r'\bbefore\b', re.IGNORECASE),
            'during': re.compile(r'\bduring\b', re.IGNORECASE),
            'while': re.compile(r'\bwhile\b', re.IGNORECASE),
            'when': re.compile(r'\bwhen\b', re.IGNORECASE),
            'then': re.compile(r'\bthen\b', re.IGNORECASE),
            'meanwhile': re.compile(r'\bmeanwhile\b', re.IGNORECASE),
        }
        
        # Month mapping
        self.month_map = {
            'january': 1, 'february': 2, 'march': 3, 'april': 4,
            'may': 5, 'june': 6, 'july': 7, 'august': 8,
            'september': 9, 'october': 10, 'november': 11, 'december': 12
        }
        
        # Season mapping
        self.season_map = {
            'spring': 0.25, 'summer': 0.5, 'autumn': 0.75, 'fall': 0.75, 'winter': 1.0
        }
    
    def index_chunks(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Index temporal information from chunks
        
        Args:
            chunks: List of text chunks
            
        Returns:
            Temporal index statistics
        """
        logger.info(f"Indexing temporal information from {len(chunks)} chunks")
        
        total_events = 0
        for i, chunk in enumerate(chunks):
            chunk_text = chunk.get('text', '')
            chunk_id = chunk.get('chunk_id', f'chunk_{i}')
            position = chunk.get('start_pos', i * 1000)
            
            # Extract temporal events from chunk
            events = self._extract_temporal_events(chunk_text, chunk_id, position)
            
            # Add events to index
            for event in events:
                self.events[event.event_id] = event
                self.time_references[event.time_type].append(event)
                
                # Add to temporal graph
                self.temporal_graph.add_node(
                    event.event_id,
                    time=event.normalized_time,
                    text=event.text,
                    chunk_id=chunk_id,
                    position=position
                )
            
            total_events += len(events)
        
        # Build temporal relationships
        self._build_temporal_relationships()
        
        # Create timeline segments
        self._create_timeline_segments()
        
        stats = {
            "total_events": total_events,
            "unique_events": len(self.events),
            "temporal_graph_nodes": self.temporal_graph.number_of_nodes(),
            "temporal_graph_edges": self.temporal_graph.number_of_edges(),
            "timeline_segments": len(self.timeline_segments),
            "time_references": {k: len(v) for k, v in self.time_references.items()}
        }
        
        logger.info(f"Temporal indexing complete: {stats}")
        return stats
    
    def _extract_temporal_events(self, 
                                text: str, 
                                chunk_id: str, 
                                position: int) -> List[TemporalEvent]:
        """Extract temporal events from text"""
        events = []
        
        # Split text into sentences for better event detection
        sentences = re.split(r'[.!?]+', text)
        sentence_start = 0
        
        for sent_idx, sentence in enumerate(sentences):
            if not sentence.strip():
                continue
            
            # Extract temporal expressions
            temporal_exprs = self._extract_temporal_expressions(sentence)
            
            if temporal_exprs:
                # Create event for this sentence
                event_id = f"event_{chunk_id}_{sent_idx}_{hash(sentence) % 10000}"
                
                # Normalize time expressions
                normalized_time = self._normalize_temporal_expressions(temporal_exprs)
                
                # Determine time type
                time_type = self._determine_time_type(temporal_exprs)
                
                event = TemporalEvent(
                    event_id=event_id,
                    text=sentence.strip(),
                    chunk_id=chunk_id,
                    position=position + sentence_start,
                    temporal_expressions=temporal_exprs,
                    normalized_time=normalized_time,
                    time_type=time_type,
                    confidence=self._calculate_temporal_confidence(temporal_exprs),
                    metadata={
                        "sentence_index": sent_idx,
                        "sentence_length": len(sentence),
                        "temporal_expr_count": len(temporal_exprs)
                    }
                )
                
                events.append(event)
            
            sentence_start += len(sentence) + 1
        
        return events
    
    def _extract_temporal_expressions(self, text: str) -> List[str]:
        """Extract temporal expressions from text"""
        expressions = []
        
        for pattern_name, pattern in self.patterns.items():
            matches = pattern.findall(text)
            for match in matches:
                if isinstance(match, tuple):
                    # Handle tuple matches
                    expr = ' '.join(str(m) for m in match if m)
                else:
                    expr = str(match)
                
                if expr and expr not in expressions:
                    expressions.append(expr)
        
        # Also look for temporal phrases
        temporal_phrases = self._extract_temporal_phrases(text)
        expressions.extend(temporal_phrases)
        
        return expressions
    
    def _extract_temporal_phrases(self, text: str) -> List[str]:
        """Extract complex temporal phrases"""
        phrases = []
        
        # Patterns for temporal phrases
        phrase_patterns = [
            r'\ba few (?:days|weeks|months|years) (?:ago|later)\b',
            r'\bthe next (?:day|week|month|year)\b',
            r'\bthe previous (?:day|week|month|year)\b',
            r'\bthe following (?:day|week|month|year)\b',
            r'\b(?:early|mid|late) (?:spring|summer|autumn|fall|winter)\b',
            r'\b(?:next|last) (?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b',
            r'\b(?:in the )?(?:morning|afternoon|evening|night)\b',
            r'\b(?:early|late) (?:morning|afternoon|evening|night)\b',
            r'\b(?:at )?(?:dawn|dusk|noon|midnight)\b',
            r'\b(?:once|twice|thrice) (?:a|per) (?:day|week|month|year)\b',
            r'\bevery (?:other )?(?:day|week|month|year)\b',
            r'\bfor (?:a|the) (?:while|moment|minute|hour|day|week|month|year)\b',
        ]
        
        for pattern_str in phrase_patterns:
            pattern = re.compile(pattern_str, re.IGNORECASE)
            matches = pattern.findall(text)
            phrases.extend(matches)
        
        return phrases
    
    def _normalize_temporal_expressions(self, expressions: List[str]) -> Optional[float]:
        """Normalize temporal expressions to numerical timeline"""
        if not expressions:
            return None
        
        normalized_values = []
        
        for expr in expressions:
            expr_lower = expr.lower()
            
            # Check for absolute dates
            if any(pattern_name in ['absolute_date', 'year', 'month_year'] 
                  for pattern_name in self.patterns.keys()):
                # Try to parse as date
                date_value = self._parse_date(expr)
                if date_value:
                    # Convert to numerical value (days since reference)
                    normalized_values.append(date_value)
                    continue
            
            # Check for relative times
            if 'ago' in expr_lower:
                value = self._parse_relative_time(expr_lower, direction=-1)
                if value:
                    normalized_values.append(value)
                    continue
            
            if 'in ' in expr_lower or 'later' in expr_lower:
                value = self._parse_relative_time(expr_lower, direction=1)
                if value:
                    normalized_values.append(value)
                    continue
            
            # Check for ordinal sequences
            ordinal_value = self._parse_ordinal(expr_lower)
            if ordinal_value:
                normalized_values.append(ordinal_value)
                continue
            
            # Check for temporal adverbs
            adverb_value = self._parse_temporal_adverb(expr_lower)
            if adverb_value:
                normalized_values.append(adverb_value)
                continue
        
        if normalized_values:
            # Return average normalized value
            return sum(normalized_values) / len(normalized_values)
        
        return None
    
    def _parse_date(self, expr: str) -> Optional[float]:
        """Parse date expression to numerical value"""
        try:
            # Try different date formats
            date_formats = [
                '%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y',
                '%B %d, %Y', '%b %d, %Y',
                '%d %B %Y', '%d %b %Y',
                '%Y'
            ]
            
            for fmt in date_formats:
                try:
                    dt = datetime.strptime(expr, fmt)
                    # Convert to days since 2000-01-01
                    reference = datetime(2000, 1, 1)
                    delta = dt - reference
                    return delta.days
                except ValueError:
                    continue
            
            # Check for month-year patterns
            month_year_match = self.patterns['month_year'].search(expr)
            if month_year_match:
                month_str = month_year_match.group(1)
                year = int(month_year_match.group(2))
                month = self.month_map.get(month_str.lower(), 1)
                dt = datetime(year, month, 1)
                reference = datetime(2000, 1, 1)
                delta = dt - reference
                return delta.days
            
            # Check for year only
            year_match = self.patterns['year'].search(expr)
            if year_match:
                year = int(year_match.group(1))
                dt = datetime(year, 1, 1)
                reference = datetime(2000, 1, 1)
                delta = dt - reference
                return delta.days
        
        except Exception as e:
            logger.debug(f"Failed to parse date '{expr}': {e}")
        
        return None
    
    def _parse_relative_time(self, expr: str, direction: int) -> Optional[float]:
        """Parse relative time expression"""
        try:
            # Days
            match = self.patterns['days_ago'].search(expr)
            if match:
                days = int(match.group(1))
                return direction * days
            
            # Weeks
            match = self.patterns['weeks_ago'].search(expr)
            if match:
                weeks = int(match.group(1))
                return direction * weeks * 7
            
            # Months
            match = self.patterns['months_ago'].search(expr)
            if match:
                months = int(match.group(1))
                return direction * months * 30
            
            # Years
            match = self.patterns['years_ago'].search(expr)
            if match:
                years = int(match.group(1))
                return direction * years * 365
            
            # In X days/weeks/months/years
            for pattern_name in ['in_days', 'in_weeks', 'in_months', 'in_years']:
                match = self.patterns[pattern_name].search(expr)
                if match:
                    value = int(match.group(1))
                    multipliers = {
                        'in_days': 1,
                        'in_weeks': 7,
                        'in_months': 30,
                        'in_years': 365
                    }
                    return direction * value * multipliers[pattern_name]
        
        except Exception as e:
            logger.debug(f"Failed to parse relative time '{expr}': {e}")
        
        return None
    
    def _parse_ordinal(self, expr: str) -> Optional[float]:
        """Parse ordinal expression"""
        ordinal_map = {
            'first': 1, '1st': 1,
            'second': 2, '2nd': 2,
            'third': 3, '3rd': 3,
            'fourth': 4, '4th': 4,
            'fifth': 5, '5th': 5,
            'last': -1,
            'next': 1,
            'previous': -1
        }
        
        for ordinal, value in ordinal_map.items():
            if ordinal in expr:
                return float(value)
        
        return None
    
    def _parse_temporal_adverb(self, expr: str) -> Optional[float]:
        """Parse temporal adverb"""
        adverb_map = {
            'now': 0,
            'today': 0,
            'tomorrow': 1,
            'yesterday': -1,
            'soon': 0.5,  # Near future
            'later': 2,   # Further future
            'earlier': -2, # Further past
        }
        
        for adverb, value in adverb_map.items():
            if adverb in expr:
                return float(value)
        
        # Check for seasons
        for season, value in self.season_map.items():
            if season in expr:
                return float(value)
        
        return None
    
    def _determine_time_type(self, expressions: List[str]) -> str:
        """Determine time type from expressions"""
        if not expressions:
            return "unknown"
        
        expr_str = ' '.join(expressions).lower()
        
        # Check for absolute time indicators
        absolute_indicators = ['19', '20', ':', 'am', 'pm', 'january', 'february']
        if any(indicator in expr_str for indicator in absolute_indicators):
            return "absolute"
        
        # Check for relative time indicators
        relative_indicators = ['ago', 'in', 'later', 'earlier', 'before', 'after']
        if any(indicator in expr_str for indicator in relative_indicators):
            return "relative"
        
        # Check for ordinal indicators
        ordinal_indicators = ['first', 'second', 'third', 'last', 'next', 'previous']
        if any(indicator in expr_str for indicator in ordinal_indicators):
            return "ordinal"
        
        return "relative"  # Default
    
    def _calculate_temporal_confidence(self, expressions: List[str]) -> float:
        """Calculate confidence in temporal extraction"""
        if not expressions:
            return 0.0
        
        confidence = 0.0
        
        for expr in expressions:
            expr_lower = expr.lower()
            
            # Higher confidence for specific temporal expressions
            if any(pattern_name in ['absolute_date', 'year', 'month_year'] 
                  for pattern_name in self.patterns.keys()):
                confidence += 0.3
            elif 'ago' in expr_lower or 'in ' in expr_lower:
                confidence += 0.2
            elif any(word in expr_lower for word in ['today', 'tomorrow', 'yesterday']):
                confidence += 0.25
            else:
                confidence += 0.1
        
        # Normalize and cap at 1.0
        confidence = min(confidence / len(expressions) * 2, 1.0)
        return confidence
    
    def _build_temporal_relationships(self):
        """Build temporal relationships between events"""
        logger.debug("Building temporal relationships...")
        
        # Get all events sorted by position
        sorted_events = sorted(
            self.events.values(),
            key=lambda e: e.position
        )
        
        # Add sequential relationships based on position
        for i in range(len(sorted_events) - 1):
            event1 = sorted_events[i]
            event2 = sorted_events[i + 1]
            
            # Add "follows" relationship
            self.temporal_graph.add_edge(
                event1.event_id,
                event2.event_id,
                relation='follows',
                confidence=0.7,
                distance=event2.position - event1.position
            )
            
            # Add "precedes" relationship (reverse)
            self.temporal_graph.add_edge(
                event2.event_id,
                event1.event_id,
                relation='precedes',
                confidence=0.7,
                distance=event1.position - event2.position
            )
        
        # Add relationships based on temporal expressions
        for event in self.events.values():
            if event.normalized_time is not None:
                # Find events with similar normalized times
                for other_event in self.events.values():
                    if (other_event.event_id != event.event_id and 
                        other_event.normalized_time is not None):
                        
                        time_diff = abs(event.normalized_time - other_event.normalized_time)
                        
                        if time_diff < 10:  # Events close in time
                            # Add "concurrent" relationship
                            self.temporal_graph.add_edge(
                                event.event_id,
                                other_event.event_id,
                                relation='concurrent',
                                confidence=0.8 - time_diff/100,
                                time_diff=time_diff
                            )
    
    def _create_timeline_segments(self):
        """Create timeline segments from events"""
        logger.debug("Creating timeline segments...")
        
        # Group events by time proximity
        events_with_time = [
            (event_id, event.normalized_time) 
            for event_id, event in self.events.items()
            if event.normalized_time is not None
        ]
        
        if not events_with_time:
            return
        
        # Sort by normalized time
        events_with_time.sort(key=lambda x: x[1])
        
        # Cluster events by time
        segments = []
        current_segment = []
        current_start = events_with_time[0][1]
        
        for event_id, time in events_with_time:
            if not current_segment or time - current_start <= 30:  # 30-day threshold
                current_segment.append(event_id)
            else:
                # Create new segment
                segment_id = f"segment_{len(segments)}"
                segment_events = [self.events[eid] for eid in current_segment]
                
                segment = TimelineSegment(
                    segment_id=segment_id,
                    events=segment_events,
                    start_time=current_start,
                    end_time=segment_events[-1].normalized_time,
                    duration=segment_events[-1].normalized_time - current_start,
                    metadata={
                        "event_count": len(current_segment),
                        "time_range": f"{current_start:.1f}-{segment_events[-1].normalized_time:.1f}"
                    }
                )
                
                segments.append(segment)
                self.timeline_segments[segment_id] = segment
                
                # Start new segment
                current_segment = [event_id]
                current_start = time
        
        # Add last segment
        if current_segment:
            segment_id = f"segment_{len(segments)}"
            segment_events = [self.events[eid] for eid in current_segment]
            
            segment = TimelineSegment(
                segment_id=segment_id,
                events=segment_events,
                start_time=current_start,
                end_time=segment_events[-1].normalized_time,
                duration=segment_events[-1].normalized_time - current_start,
                metadata={
                    "event_count": len(current_segment),
                    "time_range": f"{current_start:.1f}-{segment_events[-1].normalized_time:.1f}"
                }
            )
            
            segments.append(segment)
            self.timeline_segments[segment_id] = segment
        
        logger.info(f"Created {len(segments)} timeline segments")
    
    def query_timeline(self, 
                      query: str, 
                      time_window: Optional[Tuple[float, float]] = None) -> List[TemporalEvent]:
        """
        Query events from timeline
        
        Args:
            query: Text query (optional)
            time_window: (start_time, end_time) for filtering
            
        Returns:
            List of temporal events
        """
        results = []
        
        if query:
            # Simple text search in events
            query_lower = query.lower()
            for event in self.events.values():
                if query_lower in event.text.lower():
                    results.append(event)
        else:
            # Return all events
            results = list(self.events.values())
        
        # Filter by time window
        if time_window:
            start_time, end_time = time_window
            filtered_results = []
            for event in results:
                if (event.normalized_time is not None and 
                    start_time <= event.normalized_time <= end_time):
                    filtered_results.append(event)
            results = filtered_results
        
        # Sort by normalized time (or position if no time)
        results.sort(key=lambda e: (
            e.normalized_time if e.normalized_time is not None else float('inf'),
            e.position
        ))
        
        return results
    
    def get_temporal_consistency(self, 
                                events: List[TemporalEvent]) -> Dict[str, Any]:
        """
        Check temporal consistency of events
        
        Args:
            events: List of events to check
            
        Returns:
            Consistency analysis
        """
        if len(events) < 2:
            return {
                "consistent": True,
                "issues": [],
                "confidence": 1.0
            }
        
        issues = []
        
        # Check for temporal contradictions
        for i in range(len(events) - 1):
            event1 = events[i]
            event2 = events[i + 1]
            
            # Check if events have normalized times
            if (event1.normalized_time is not None and 
                event2.normalized_time is not None):
                
                # Event1 should come before event2 in narrative
                if event1.position > event2.position:
                    # Check if normalized times agree
                    if event1.normalized_time < event2.normalized_time:
                        # Narrative order doesn't match temporal order
                        issues.append({
                            "type": "temporal_order_mismatch",
                            "event1": event1.event_id,
                            "event2": event2.event_id,
                            "narrative_order": (event1.position, event2.position),
                            "temporal_order": (event1.normalized_time, event2.normalized_time)
                        })
        
        # Check for timeline gaps
        events_with_time = [e for e in events if e.normalized_time is not None]
        if len(events_with_time) >= 2:
            events_with_time.sort(key=lambda e: e.normalized_time)
            
            for i in range(len(events_with_time) - 1):
                time_gap = events_with_time[i + 1].normalized_time - events_with_time[i].normalized_time
                
                if time_gap > 365:  # More than a year gap
                    issues.append({
                        "type": "large_time_gap",
                        "event1": events_with_time[i].event_id,
                        "event2": events_with_time[i + 1].event_id,
                        "time_gap": time_gap,
                        "gap_in_days": time_gap
                    })
        
        consistent = len(issues) == 0
        confidence = 1.0 - min(len(issues) / len(events), 1.0)
        
        return {
            "consistent": consistent,
            "issues": issues,
            "confidence": confidence,
            "issue_count": len(issues)
        }
    
    def visualize_timeline(self, 
                          output_path: Optional[Path] = None,
                          events: Optional[List[TemporalEvent]] = None):
        """Visualize timeline of events"""
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        
        if events is None:
            events = list(self.events.values())
        
        # Filter events with normalized times
        events_with_time = [e for e in events if e.normalized_time is not None]
        if not events_with_time:
            logger.warning("No events with normalized times to visualize")
            return
        
        # Sort by normalized time
        events_with_time.sort(key=lambda e: e.normalized_time)
        
        # Create timeline visualization
        fig, ax = plt.subplots(figsize=(15, 8))
        
        # Plot events
        times = [e.normalized_time for e in events_with_time]
        positions = list(range(len(events_with_time)))
        
        # Create scatter plot
        scatter = ax.scatter(times, positions, 
                           c=[e.confidence for e in events_with_time],
                           cmap='viridis',
                           s=100,
                           alpha=0.7)
        
        # Add event labels
        for i, event in enumerate(events_with_time):
            # Truncate text for label
            label = event.text[:50] + "..." if len(event.text) > 50 else event.text
            ax.annotate(label,
                       xy=(event.normalized_time, i),
                       xytext=(5, 0),
                       textcoords='offset points',
                       fontsize=8,
                       alpha=0.7)
        
        # Add timeline
        ax.axhline(y=0, color='gray', alpha=0.3)
        
        # Formatting
        ax.set_xlabel('Normalized Time (days)')
        ax.set_ylabel('Event Sequence')
        ax.set_title('Narrative Timeline')
        
        # Add colorbar for confidence
        plt.colorbar(scatter, ax=ax, label='Confidence')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved timeline visualization to {output_path}")
        else:
            plt.show()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get temporal index statistics"""
        return {
            "total_events": len(self.events),
            "events_with_time": len([e for e in self.events.values() if e.normalized_time is not None]),
            "timeline_segments": len(self.timeline_segments),
            "temporal_graph_nodes": self.temporal_graph.number_of_nodes(),
            "temporal_graph_edges": self.temporal_graph.number_of_edges(),
            "time_reference_counts": {k: len(v) for k, v in self.time_references.items()}
        }