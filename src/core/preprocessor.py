"""Advanced narrative preprocessing with multiple chunking strategies"""
import re
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import logging
from collections import defaultdict
import hashlib
import numpy as np
from sentence_transformers import SentenceTransformer
import spacy
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
import nltk

from config.paths import paths
from config.settings import config
from config.constants import *

logger = logging.getLogger(__name__)

# Download NLTK data if needed
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

@dataclass
class TextChunk:
    """Data class for text chunks"""
    chunk_id: str
    text: str
    start_pos: int
    end_pos: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    embeddings: Optional[Dict[str, np.ndarray]] = None
    entities: Optional[List[Dict]] = None
    summary: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        result = {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "start_pos": self.start_pos,
            "end_pos": self.end_pos,
            "metadata": self.metadata
        }
        if self.embeddings:
            result["embeddings"] = {k: v.tolist() for k, v in self.embeddings.items()}
        if self.entities:
            result["entities"] = self.entities
        if self.summary:
            result["summary"] = self.summary
        return result

class AdvancedNarrativePreprocessor:
    """Advanced preprocessor with multiple chunking strategies and metadata extraction"""
    
    def __init__(self, config):
        self.config = config
        self.nlp = spacy.load("en_core_web_sm")
        self.stop_words = set(stopwords.words('english'))
        logger.info("AdvancedNarrativePreprocessor initialized")
    
    def intelligent_chunking(self, text: str, 
                           chunk_size: int = None,
                           chunk_overlap: int = None) -> List[TextChunk]:
        """
        Intelligent chunking that respects sentence boundaries and narrative structure
        
        Args:
            text: Input text
            chunk_size: Maximum chunk size in characters
            chunk_overlap: Overlap between chunks
            
        Returns:
            List of TextChunk objects
        """
        if chunk_size is None:
            chunk_size = self.config.CHUNK_SIZE
        if chunk_overlap is None:
            chunk_overlap = self.config.CHUNK_OVERLAP
        
        # Multiple chunking strategies
        chunks = []
        
        # Strategy 1: Try paragraph-based chunking first
        paragraphs = self._split_by_paragraphs(text)
        if paragraphs and max(len(p) for p in paragraphs) <= chunk_size * 1.5:
            chunks = self._chunk_paragraphs(paragraphs, chunk_size, chunk_overlap)
        else:
            # Strategy 2: Sentence-based chunking
            sentences = self._split_by_sentences(text)
            chunks = self._chunk_sentences(sentences, chunk_size, chunk_overlap)
        
        # Strategy 3: Fallback to fixed-size chunking
        if not chunks:
            chunks = self._fixed_size_chunking(text, chunk_size, chunk_overlap)
        
        # Add metadata to chunks
        chunks_with_metadata = []
        for i, chunk in enumerate(chunks):
            chunk_id = f"chunk_{i}_{hashlib.md5(chunk['text'].encode()).hexdigest()[:8]}"
            
            # Extract metadata
            metadata = self._extract_chunk_metadata(chunk['text'], i, len(chunks))
            
            chunks_with_metadata.append(TextChunk(
                chunk_id=chunk_id,
                text=chunk['text'],
                start_pos=chunk['start'],
                end_pos=chunk['end'],
                metadata=metadata
            ))
        
        logger.info(f"Created {len(chunks_with_metadata)} chunks from text of length {len(text)}")
        return chunks_with_metadata
    
    def _split_by_paragraphs(self, text: str) -> List[str]:
        """Split text by paragraphs"""
        paragraphs = re.split(r'\n\s*\n', text.strip())
        return [p.strip() for p in paragraphs if p.strip()]
    
    def _split_by_sentences(self, text: str) -> List[str]:
        """Split text by sentences using multiple methods"""
        # Try spaCy first for better accuracy
        try:
            doc = self.nlp(text)
            sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            if len(sentences) > 1:
                return sentences
        except:
            pass
        
        # Fallback to NLTK
        return sent_tokenize(text)
    
    def _chunk_paragraphs(self, paragraphs: List[str], 
                         chunk_size: int, 
                         overlap: int) -> List[Dict[str, Any]]:
        """Chunk paragraphs intelligently"""
        chunks = []
        current_chunk = []
        current_length = 0
        current_start = 0
        
        for i, paragraph in enumerate(paragraphs):
            para_length = len(paragraph)
            
            if current_length + para_length <= chunk_size:
                current_chunk.append(paragraph)
                current_length += para_length
            else:
                # Save current chunk
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    chunks.append({
                        'text': chunk_text,
                        'start': current_start,
                        'end': current_start + len(chunk_text)
                    })
                    current_start += len(chunk_text) - overlap
                
                # Start new chunk
                current_chunk = [paragraph]
                current_length = para_length
        
        # Add last chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'start': current_start,
                'end': current_start + len(chunk_text)
            })
        
        return chunks
    
    def _chunk_sentences(self, sentences: List[str], 
                        chunk_size: int, 
                        overlap: int) -> List[Dict[str, Any]]:
        """Chunk sentences intelligently"""
        chunks = []
        current_chunk = []
        current_length = 0
        current_start = 0
        overlap_sentences = []
        
        for i, sentence in enumerate(sentences):
            sent_length = len(sentence)
            
            if current_length + sent_length <= chunk_size:
                current_chunk.append(sentence)
                current_length += sent_length
            else:
                # Save current chunk
                if current_chunk:
                    chunk_text = ' '.join(current_chunk)
                    chunks.append({
                        'text': chunk_text,
                        'start': current_start,
                        'end': current_start + len(chunk_text)
                    })
                
                # Prepare overlap for next chunk
                overlap_sentences = current_chunk[-2:] if len(current_chunk) >= 2 else []
                overlap_length = sum(len(s) for s in overlap_sentences)
                
                # Start new chunk with overlap
                current_chunk = overlap_sentences + [sentence]
                current_length = overlap_length + sent_length
                current_start = chunks[-1]['end'] - overlap_length if chunks else 0
        
        # Add last chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'start': current_start,
                'end': current_start + len(chunk_text)
            })
        
        return chunks
    
    def _fixed_size_chunking(self, text: str, 
                           chunk_size: int, 
                           overlap: int) -> List[Dict[str, Any]]:
        """Fixed-size chunking as fallback"""
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = min(start + chunk_size, text_length)
            
            # Try to end at a sentence boundary
            if end < text_length:
                # Look for sentence end within the next 100 characters
                lookahead_end = min(end + 100, text_length)
                substring = text[end:lookahead_end]
                
                # Find sentence boundaries
                sentence_ends = [m.end() + end for m in re.finditer(r'[.!?]\s+', substring)]
                if sentence_ends:
                    end = sentence_ends[0]
                else:
                    # Try to end at word boundary
                    while end > start and text[end] not in ' \t\n':
                        end -= 1
            
            chunk_text = text[start:end].strip()
            if chunk_text:  # Only add non-empty chunks
                chunks.append({
                    'text': chunk_text,
                    'start': start,
                    'end': end
                })
            
            start = end - overlap
        
        return chunks
    
    def _extract_chunk_metadata(self, chunk_text: str, 
                              chunk_index: int, 
                              total_chunks: int) -> Dict[str, Any]:
        """Extract metadata from chunk"""
        # Basic statistics
        metadata = {
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
            "length": len(chunk_text),
            "word_count": len(chunk_text.split()),
            "sentence_count": len(sent_tokenize(chunk_text)),
            "avg_word_length": np.mean([len(word) for word in chunk_text.split()]) 
                              if chunk_text.split() else 0,
        }
        
        # Extract entities (basic)
        doc = self.nlp(chunk_text[:1000])  # Limit for speed
        entities = []
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char
            })
        metadata["entities"] = entities
        
        # Extract keywords
        keywords = self._extract_keywords(chunk_text)
        metadata["keywords"] = keywords
        
        # Detect dialogue
        metadata["has_dialogue"] = self._has_dialogue(chunk_text)
        
        # Detect narrative elements
        metadata["narrative_elements"] = self._detect_narrative_elements(chunk_text)
        
        return metadata
    
    def _extract_keywords(self, text: str, top_n: int = 10) -> List[str]:
        """Extract keywords from text"""
        # Simple TF-based keyword extraction
        words = word_tokenize(text.lower())
        words = [word for word in words if word.isalnum() and word not in self.stop_words]
        
        # Calculate frequencies
        freq_dist = nltk.FreqDist(words)
        keywords = [word for word, freq in freq_dist.most_common(top_n)]
        
        return keywords
    
    def _has_dialogue(self, text: str) -> bool:
        """Check if text contains dialogue"""
        dialogue_patterns = [
            r'"[^"]*"',
            r"'[^']*'",
            r'said\s+\w+',
            r'asked\s+\w+',
            r'replied\s+\w+',
            r'whispered\s+\w+'
        ]
        
        for pattern in dialogue_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False
    
    def _detect_narrative_elements(self, text: str) -> Dict[str, bool]:
        """Detect narrative elements in text"""
        elements = {
            "action": False,
            "description": False,
            "dialogue": False,
            "reflection": False,
            "exposition": False
        }
        
        # Simple pattern matching for narrative elements
        patterns = {
            "action": [r'\b(run|jump|fight|attack|move|throw)\b', 
                      r'\b(ing\s+\w+ly\b)',  # -ing words followed by adverbs
                      r'\b(quickly|suddenly|immediately)\b'],
            "description": [r'\b(was|were|is|are)\s+\w+',
                          r'\b(had|has)\s+\w+',
                          r'\b(beautiful|large|small|bright|dark)\b'],
            "dialogue": [r'"[^"]*"', r"'[^']*'", r'said\s+', r'asked\s+'],
            "reflection": [r'\b(thought|felt|wondered|considered)\b',
                          r'\b(if only|perhaps|maybe)\b',
                          r'\b(realized|understood|knew)\b'],
            "exposition": [r'\b(once upon a time|long ago|in the beginning)\b',
                          r'\b(meanwhile|later|afterwards)\b',
                          r'\b(for example|specifically|in particular)\b']
        }
        
        for element, element_patterns in patterns.items():
            for pattern in element_patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    elements[element] = True
                    break
        
        return elements
    
    def extract_metadata(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """Extract overall metadata from chunks"""
        if not chunks:
            return {}
        
        total_length = sum(len(chunk.text) for chunk in chunks)
        total_words = sum(chunk.metadata.get("word_count", 0) for chunk in chunks)
        
        # Collect all entities
        all_entities = []
        for chunk in chunks:
            if "entities" in chunk.metadata:
                all_entities.extend(chunk.metadata["entities"])
        
        # Count entity types
        entity_counts = defaultdict(int)
        for entity in all_entities:
            entity_counts[entity["label"]] += 1
        
        # Collect keywords across chunks
        all_keywords = []
        for chunk in chunks:
            if "keywords" in chunk.metadata:
                all_keywords.extend(chunk.metadata["keywords"])
        
        # Get most frequent keywords
        keyword_freq = nltk.FreqDist(all_keywords)
        top_keywords = [word for word, freq in keyword_freq.most_common(20)]
        
        # Detect narrative structure
        has_dialogue = any(chunk.metadata.get("has_dialogue", False) for chunk in chunks)
        
        metadata = {
            "total_chunks": len(chunks),
            "total_length": total_length,
            "total_words": total_words,
            "avg_chunk_length": total_length / len(chunks),
            "entity_counts": dict(entity_counts),
            "top_keywords": top_keywords,
            "has_dialogue": has_dialogue,
            "chunk_distribution": {
                "lengths": [len(chunk.text) for chunk in chunks],
                "word_counts": [chunk.metadata.get("word_count", 0) for chunk in chunks]
            }
        }
        
        return metadata
    
    def analyze_structure(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """Analyze narrative structure"""
        if not chunks:
            return {}
        
        # Track narrative elements across chunks
        narrative_elements = {
            "action": [],
            "description": [],
            "dialogue": [],
            "reflection": [],
            "exposition": []
        }
        
        for i, chunk in enumerate(chunks):
            elements = chunk.metadata.get("narrative_elements", {})
            for element, present in elements.items():
                if present and element in narrative_elements:
                    narrative_elements[element].append(i)
        
        # Calculate transitions between narrative elements
        transitions = []
        for i in range(len(chunks) - 1):
            current_elements = chunks[i].metadata.get("narrative_elements", {})
            next_elements = chunks[i + 1].metadata.get("narrative_elements", {})
            
            current_active = [e for e, p in current_elements.items() if p]
            next_active = [e for e, p in next_elements.items() if p]
            
            if current_active and next_active:
                transition = f"{current_active[0]}_to_{next_active[0]}"
                transitions.append(transition)
        
        # Calculate transition probabilities
        transition_counts = defaultdict(int)
        for transition in transitions:
            transition_counts[transition] += 1
        
        transition_probs = {}
        total_transitions = len(transitions)
        if total_transitions > 0:
            for transition, count in transition_counts.items():
                transition_probs[transition] = count / total_transitions
        
        structure = {
            "narrative_elements": {k: len(v) for k, v in narrative_elements.items()},
            "element_distribution": narrative_elements,
            "transitions": transitions,
            "transition_probabilities": transition_probs,
            "chunk_sequence": [chunk.chunk_id for chunk in chunks]
        }
        
        return structure
    
    def generate_chunk_summaries(self, chunks: List[TextChunk]) -> List[TextChunk]:
        """Generate summaries for each chunk"""
        # Simple extractive summarization
        for chunk in chunks:
            sentences = sent_tokenize(chunk.text)
            if len(sentences) <= 3:
                chunk.summary = chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text
            else:
                # Take first and last sentences
                summary_sentences = sentences[:1] + sentences[-1:]
                chunk.summary = " ".join(summary_sentences)
        
        return chunks
    
    def preprocess_text(self, text: str, 
                       remove_stopwords: bool = False,
                       lowercase: bool = False) -> str:
        """Preprocess text for analysis"""
        if lowercase:
            text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        if remove_stopwords:
            words = word_tokenize(text)
            words = [word for word in words if word.lower() not in self.stop_words]
            text = ' '.join(words)
        
        return text
    
    async def process_batch_async(self, texts: List[str]) -> List[List[TextChunk]]:
        """Process batch of texts asynchronously"""
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        
        with ThreadPoolExecutor(max_workers=self.config.MAX_WORKERS) as executor:
            loop = asyncio.get_event_loop()
            tasks = [
                loop.run_in_executor(executor, self.intelligent_chunking, text)
                for text in texts
            ]
            results = await asyncio.gather(*tasks)
        
        return results