"""Advanced character tracking with coreference resolution and relationship extraction"""
import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict, Counter
import numpy as np
import spacy
import networkx as nx
from transformers import pipeline
import torch
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt

from config.paths import paths
from config.settings import config
from config.constants import EntityType, RelationshipType

logger = logging.getLogger(__name__)

@dataclass
class CharacterMention:
    """Single mention of a character"""
    text: str
    start_pos: int
    end_pos: int
    context: str
    confidence: float
    entity_type: str
    chunk_id: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    relationships: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "text": self.text,
            "start_pos": self.start_pos,
            "end_pos": self.end_pos,
            "context": self.context,
            "confidence": self.confidence,
            "entity_type": self.entity_type,
            "chunk_id": self.chunk_id,
            "attributes": self.attributes,
            "relationships": self.relationships
        }

@dataclass
class Character:
    """Character representation"""
    id: str
    canonical_name: str
    aliases: Set[str]
    mentions: List[CharacterMention]
    attributes: Dict[str, List[str]]
    relationships: Dict[str, List[Tuple[str, float]]]  # relation -> [(character_id, strength)]
    development_timeline: List[Dict[str, Any]]
    coreference_chains: List[List[int]]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Initialize after dataclass creation"""
        if isinstance(self.aliases, list):
            self.aliases = set(self.aliases)
    
    def add_mention(self, mention: CharacterMention):
        """Add a new mention"""
        self.mentions.append(mention)
        self.aliases.add(mention.text)
    
    def update_attributes(self, new_attributes: Dict[str, List[str]]):
        """Update character attributes"""
        for attr_type, values in new_attributes.items():
            if attr_type not in self.attributes:
                self.attributes[attr_type] = []
            self.attributes[attr_type].extend(
                [v for v in values if v not in self.attributes[attr_type]]
            )
    
    def add_relationship(self, 
                        other_character_id: str, 
                        relation_type: str, 
                        strength: float = 1.0):
        """Add relationship with another character"""
        if relation_type not in self.relationships:
            self.relationships[relation_type] = []
        
        # Check if relationship already exists
        for i, (char_id, existing_strength) in enumerate(self.relationships[relation_type]):
            if char_id == other_character_id:
                # Update strength
                self.relationships[relation_type][i] = (char_id, max(strength, existing_strength))
                return
        
        # Add new relationship
        self.relationships[relation_type].append((other_character_id, strength))
    
    def get_timeline_entry(self, position: int) -> Optional[Dict[str, Any]]:
        """Get timeline entry at position"""
        for entry in self.development_timeline:
            if entry.get("position") == position:
                return entry
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "id": self.id,
            "canonical_name": self.canonical_name,
            "aliases": list(self.aliases),
            "mention_count": len(self.mentions),
            "attributes": self.attributes,
            "relationships": self.relationships,
            "development_stages": len(self.development_timeline),
            "metadata": self.metadata
        }

class AdvancedCharacterTracker:
    """Advanced character tracking with multiple NER models and coreference resolution"""
    
    def __init__(self, config=None):  # Make config optional
        self.config = config or {
            "models": {
                "use_coreference": False,
                "spacy_model": "en_core_web_sm"
            }
        }
        # Load NLP models
        self._load_models()
        
        # Character storage
        self.characters: Dict[str, Character] = {}
        self.character_graph = nx.Graph()
        self.character_embeddings = {}
        
        # Statistics
        self.stats = {
            "total_mentions": 0,
            "unique_characters": 0,
            "coreference_chains": 0,
            "relationships_extracted": 0
        }
        
        logger.info("AdvancedCharacterTracker initialized")
    
    def _load_models(self):
        """Load NLP models for character extraction"""
        logger.info("Loading NLP models for character tracking...")
        
        # spaCy for NER and dependency parsing
        try:
            self.nlp = spacy.load("en_core_web_trf")
            logger.info("Loaded spaCy en_core_web_trf")
        except:
            self.nlp = spacy.load("en_core_web_sm")
            logger.info("Loaded spaCy en_core_web_sm")
        
        # Transformers NER for better accuracy
        try:
            self.transformer_ner = pipeline(
                "ner",
                model="dslim/bert-base-NER",
                aggregation_strategy="simple",
                device=0 if torch.cuda.is_available() else -1
            )
            logger.info("Loaded transformer NER model")
        except Exception as e:
            logger.error(f"Failed to load transformer NER: {e}")
            self.transformer_ner = None
        
        # Coreference resolution (optional)
        self.coref_predictor = None
        try:
            from allennlp.predictors.predictor import Predictor
            self.coref_predictor = Predictor.from_path(
                "https://storage.googleapis.com/allennlp-public-models/coref-spanbert-large-2021.03.10.tar.gz"
            )
            logger.info("Loaded coreference resolution model")
        except Exception as e:
            logger.warning(f"Could not load coreference model: {e}")
        
        # Embedding model for clustering
        try:
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Loaded embedding model for clustering")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self.embedding_model = None
        
        logger.info("NLP models loaded successfully")
    
    def extract_characters(self, 
                          text: str, 
                          chunk_id: Optional[str] = None) -> List[Character]:
        """
        Extract characters from text with advanced NER and coreference resolution
        
        Args:
            text: Text to analyze
            chunk_id: Identifier for the text chunk
            
        Returns:
            List of Character objects
        """
        if not text.strip():
            return []
        
        logger.debug(f"Extracting characters from text of length {len(text)}")
        
        # Step 1: Extract entities using multiple methods
        all_entities = []
        
        # spaCy NER
        spacy_entities = self._extract_with_spacy(text)
        all_entities.extend(spacy_entities)
        
        # Transformer NER (if available)
        if self.transformer_ner:
            transformer_entities = self._extract_with_transformers(text)
            all_entities.extend(transformer_entities)
        
        # Coreference resolution (if available)
        if self.coref_predictor and len(text) < 2000:  # Coref has length limits
            coref_entities = self._extract_with_coreference(text)
            all_entities.extend(coref_entities)
        
        # Step 2: Cluster similar character mentions
        if self.embedding_model and len(all_entities) > 1:
            character_clusters = self._cluster_characters(all_entities)
        else:
            # Group by exact name match
            character_clusters = self._cluster_by_name(all_entities)
        
        # Step 3: Update character database
        characters = self._update_character_database(character_clusters, text, chunk_id)
        
        # Step 4: Extract attributes and relationships
        self._extract_attributes_and_relationships(characters, text)
        
        # Update statistics
        self.stats["total_mentions"] += len(all_entities)
        self.stats["unique_characters"] = len(self.characters)
        
        logger.info(f"Extracted {len(characters)} characters from text")
        return characters
    
    def _extract_with_spacy(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities using spaCy"""
        entities = []
        
        try:
            doc = self.nlp(text[:1000000])  # Limit for performance
            
            for ent in doc.ents:
                if ent.label_ in ["PERSON", "ORG"]:
                    # Get context window
                    start_context = max(0, ent.start_char - 100)
                    end_context = min(len(text), ent.end_char + 100)
                    context = text[start_context:end_context]
                    
                    entities.append({
                        "text": ent.text,
                        "label": ent.label_,
                        "start": ent.start_char,
                        "end": ent.end_char,
                        "confidence": ent._.score if hasattr(ent._, 'score') else 0.8,
                        "context": context,
                        "source": "spacy",
                        "dependency": self._extract_dependency_info(ent, doc)
                    })
        except Exception as e:
            logger.error(f"spaCy extraction failed: {e}")
        
        return entities
    
    def _extract_with_transformers(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities using transformers"""
        entities = []
        
        try:
            # Limit text length for transformers
            truncated_text = text[:2000]
            results = self.transformer_ner(truncated_text)
            
            for result in results:
                if result['entity_group'] == 'PER':
                    entities.append({
                        "text": result['word'],
                        "label": "PERSON",
                        "start": result['start'],
                        "end": result['end'],
                        "confidence": result['score'],
                        "context": truncated_text[max(0, result['start']-50):min(len(truncated_text), result['end']+50)],
                        "source": "transformer"
                    })
        except Exception as e:
            logger.error(f"Transformer extraction failed: {e}")
        
        return entities
    
    def _extract_with_coreference(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities using coreference resolution"""
        entities = []
        
        try:
            result = self.coref_predictor.predict(document=text)
            
            for cluster in result.get('clusters', []):
                for start, end in cluster:
                    mention_text = text[start:end].strip()
                    if mention_text and len(mention_text.split()) <= 5:  # Likely a name
                        entities.append({
                            "text": mention_text,
                            "label": "PERSON",
                            "start": start,
                            "end": end,
                            "confidence": 0.7,
                            "context": text[max(0, start-50):min(len(text), end+50)],
                            "source": "coreference",
                            "cluster_id": hash(str(cluster)) % 1000
                        })
        except Exception as e:
            logger.error(f"Coreference extraction failed: {e}")
        
        return entities
    
    def _extract_dependency_info(self, entity, doc) -> Dict[str, Any]:
        """Extract dependency information for entity"""
        deps = []
        
        # Get the span in tokens
        start_token = doc[entity.start]
        end_token = doc[entity.end - 1] if entity.end > entity.start else doc[entity.start]
        
        for token in doc[entity.start:entity.end]:
            deps.append({
                "text": token.text,
                "dep": token.dep_,
                "head": token.head.text,
                "head_pos": token.head.pos_,
                "children": [child.text for child in token.children]
            })
        
        return {
            "tokens": deps,
            "root": start_token.head.text if start_token.head else None
        }
    
    def _cluster_characters(self, entities: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """Cluster similar character mentions using embeddings"""
        if not entities or not self.embedding_model:
            return [entities] if entities else []
        
        # Generate embeddings for entity names
        entity_names = [e['text'] for e in entities]
        
        try:
            embeddings = self.embedding_model.encode(entity_names, show_progress_bar=False)
            
            # Cluster using DBSCAN
            clustering = DBSCAN(
                eps=0.3,  # Similarity threshold
                min_samples=2,  # Minimum mentions to form a cluster
                metric='cosine'
            ).fit(embeddings)
            
            # Group entities by cluster
            clusters = defaultdict(list)
            for idx, label in enumerate(clustering.labels_):
                if label != -1:  # Ignore noise points
                    clusters[label].append(entities[idx])
            
            # Also group noise points by name similarity
            noise_indices = np.where(clustering.labels_ == -1)[0]
            if len(noise_indices) > 0:
                noise_entities = [entities[i] for i in noise_indices]
                noise_clusters = self._cluster_by_name(noise_entities)
                for i, cluster in enumerate(noise_clusters, start=len(clusters)):
                    clusters[i] = cluster
            
            return list(clusters.values())
            
        except Exception as e:
            logger.error(f"Clustering failed: {e}")
            return self._cluster_by_name(entities)
    
    def _cluster_by_name(self, entities: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """Cluster entities by name similarity"""
        # Group by normalized name
        groups = defaultdict(list)
        
        for entity in entities:
            # Normalize name: lowercase, remove titles, etc.
            normalized = self._normalize_name(entity['text'])
            groups[normalized].append(entity)
        
        # Also try fuzzy matching for similar names
        merged_groups = []
        group_keys = list(groups.keys())
        
        while group_keys:
            key = group_keys.pop(0)
            current_group = groups[key]
            
            # Look for similar names
            similar_keys = []
            for other_key in group_keys[:]:
                if self._names_are_similar(key, other_key):
                    current_group.extend(groups[other_key])
                    similar_keys.append(other_key)
                    group_keys.remove(other_key)
            
            merged_groups.append(current_group)
        
        return merged_groups
    
    def _normalize_name(self, name: str) -> str:
        """Normalize character name"""
        # Convert to lowercase
        name = name.lower().strip()
        
        # Remove common titles
        titles = ['mr', 'mrs', 'ms', 'dr', 'prof', 'sir', 'lord', 'lady', 'captain', 'general']
        for title in titles:
            if name.startswith(title + ' '):
                name = name[len(title)+1:]
        
        # Remove punctuation
        name = re.sub(r'[^\w\s]', '', name)
        
        # Take only first two words (first and last name)
        parts = name.split()
        if len(parts) > 2:
            name = ' '.join(parts[:2])
        
        return name
    
    def _names_are_similar(self, name1: str, name2: str, threshold: float = 0.7) -> bool:
        """Check if two names are similar"""
        from difflib import SequenceMatcher
        
        # Exact match after normalization
        if name1 == name2:
            return True
        
        # Check if one is substring of another
        if name1 in name2 or name2 in name1:
            return True
        
        # Check similarity ratio
        similarity = SequenceMatcher(None, name1, name2).ratio()
        return similarity >= threshold
    
    def _update_character_database(self, 
                                 clusters: List[List[Dict[str, Any]]], 
                                 text: str, 
                                 chunk_id: str) -> List[Character]:
        """Update character database with new mentions"""
        characters = []
        
        for cluster in clusters:
            if not cluster:
                continue
            
            # Find canonical name (most frequent mention in cluster)
            names = [e['text'] for e in cluster]
            name_counts = Counter(names)
            canonical_name = name_counts.most_common(1)[0][0]
            
            # Generate character ID
            char_id = self._generate_character_id(canonical_name)
            
            # Create or update character
            if char_id not in self.characters:
                self.characters[char_id] = Character(
                    id=char_id,
                    canonical_name=canonical_name,
                    aliases=set([canonical_name]),
                    mentions=[],
                    attributes={},
                    relationships={},
                    development_timeline=[],
                    coreference_chains=[],
                    metadata={
                        "first_seen": chunk_id,
                        "mention_count": 0,
                        "chunks_seen": set()
                    }
                )
            
            character = self.characters[char_id]
            
            # Add new mentions
            for entity in cluster:
                mention = CharacterMention(
                    text=entity['text'],
                    start_pos=entity['start'],
                    end_pos=entity['end'],
                    context=entity['context'],
                    confidence=entity.get('confidence', 0.5),
                    entity_type=entity['label'],
                    chunk_id=chunk_id,
                    attributes=entity.get('dependency', {})
                )
                
                character.add_mention(mention)
                
                # Update metadata
                character.metadata["mention_count"] += 1
                if chunk_id:
                    character.metadata["chunks_seen"].add(chunk_id)
            
            characters.append(character)
        
        return characters
    
    def _generate_character_id(self, name: str) -> str:
        """Generate unique character ID"""
        # Normalize name for ID
        normalized = re.sub(r'[^a-z0-9]', '', name.lower())
        
        # Check if character with similar name already exists
        for char_id, character in self.characters.items():
            if self._names_are_similar(name, character.canonical_name):
                return char_id
        
        # Generate new ID
        char_id = f"char_{normalized[:10]}_{hash(name) % 10000}"
        return char_id
    
    def _extract_attributes_and_relationships(self, characters: List[Character], text: str):
        """Extract character attributes and relationships from text"""
        if not text or not characters:
            return
        
        try:
            doc = self.nlp(text[:5000])  # Limit for performance
            
            # Extract attributes from context
            for character in characters:
                self._extract_character_attributes(character, doc)
            
            # Extract relationships between characters
            self._extract_character_relationships(characters, doc)
            
        except Exception as e:
            logger.error(f"Attribute/relationship extraction failed: {e}")
    
    def _extract_character_attributes(self, character: Character, doc):
        """Extract attributes for a character"""
        # Look for character mentions in the document
        for mention in character.mentions[-5:]:  # Recent mentions
            mention_text = mention.text
            
            # Find sentences containing the mention
            for sent in doc.sents:
                if mention_text in sent.text:
                    # Extract attributes using patterns
                    patterns = [
                        (r'(?i)' + re.escape(mention_text) + r' was (\w+)', 'trait'),
                        (r'(?i)' + re.escape(mention_text) + r' had (\w+)', 'possession'),
                        (r'(?i)' + re.escape(mention_text) + r' wanted to (\w+)', 'desire'),
                        (r'(?i)' + re.escape(mention_text) + r' felt (\w+)', 'emotion'),
                        (r'(?i)' + re.escape(mention_text) + r' was (\w+) years old', 'age'),
                        (r'(?i)' + re.escape(mention_text) + r' from (\w+)', 'origin'),
                    ]
                    
                    for pattern, attr_type in patterns:
                        matches = re.findall(pattern, sent.text)
                        for match in matches:
                            if attr_type not in character.attributes:
                                character.attributes[attr_type] = []
                            
                            if match not in character.attributes[attr_type]:
                                character.attributes[attr_type].append(match)
    
    def _extract_character_relationships(self, characters: List[Character], doc):
        """Extract relationships between characters"""
        # Build name to character mapping
        name_to_char = {}
        for character in characters:
            for alias in character.aliases:
                name_to_char[alias.lower()] = character.id
        
        # Analyze sentences for interactions
        for sent in doc.sents:
            # Find verbs and their arguments
            for token in sent:
                if token.pos_ == 'VERB':
                    # Find subjects and objects
                    subjects = []
                    objects = []
                    
                    # Check dependencies
                    for child in token.children:
                        if child.dep_ in ['nsubj', 'nsubjpass']:
                            subjects.append(child)
                        elif child.dep_ in ['dobj', 'iobj', 'pobj']:
                            objects.append(child)
                    
                    # Check for character interactions
                    for subj in subjects:
                        for obj in objects:
                            subj_name = subj.text
                            obj_name = obj.text
                            
                            subj_char_id = name_to_char.get(subj_name.lower())
                            obj_char_id = name_to_char.get(obj_name.lower())
                            
                            if subj_char_id and obj_char_id and subj_char_id != obj_char_id:
                                # Classify relationship type based on verb
                                relation_type = self._classify_relationship(token.text)
                                
                                # Calculate relationship strength
                                strength = self._calculate_relationship_strength(token, sent)
                                
                                # Add relationship
                                subj_char = self.characters[subj_char_id]
                                obj_char = self.characters[obj_char_id]
                                
                                subj_char.add_relationship(obj_char_id, relation_type, strength)
                                obj_char.add_relationship(subj_char_id, self._inverse_relation(relation_type), strength)
                                
                                # Update graph
                                self.character_graph.add_edge(
                                    subj_char_id, 
                                    obj_char_id,
                                    relation=relation_type,
                                    strength=strength,
                                    context=sent.text
                                )
                                
                                self.stats["relationships_extracted"] += 1
    
    def _classify_relationship(self, verb: str) -> str:
        """Classify relationship type based on verb"""
        verb = verb.lower()
        
        # Positive relationships
        positive_verbs = ['love', 'like', 'help', 'protect', 'save', 'support', 'trust']
        negative_verbs = ['hate', 'kill', 'betray', 'attack', 'hurt', 'blame', 'fear']
        family_verbs = ['marry', 'birth', 'parent', 'child', 'brother', 'sister']
        professional_verbs = ['employ', 'work', 'command', 'lead', 'follow', 'teach']
        
        if any(pv in verb for pv in positive_verbs):
            return RelationshipType.FRIENDSHIP.value
        elif any(nv in verb for nv in negative_verbs):
            return RelationshipType.ADVERSARIAL.value
        elif any(fv in verb for fv in family_verbs):
            return RelationshipType.FAMILY.value
        elif any(profv in verb for profv in professional_verbs):
            return RelationshipType.PROFESSIONAL.value
        else:
            return 'neutral'
    
    def _inverse_relation(self, relation: str) -> str:
        """Get inverse of a relationship"""
        inverses = {
            RelationshipType.FRIENDSHIP.value: RelationshipType.FRIENDSHIP.value,
            RelationshipType.ADVERSARIAL.value: RelationshipType.ADVERSARIAL.value,
            RelationshipType.FAMILY.value: RelationshipType.FAMILY.value,
            RelationshipType.PROFESSIONAL.value: RelationshipType.PROFESSIONAL.value,
            RelationshipType.ROMANTIC.value: RelationshipType.ROMANTIC.value,
            'neutral': 'neutral'
        }
        return inverses.get(relation, 'neutral')
    
    def _calculate_relationship_strength(self, verb_token, sent) -> float:
        """Calculate strength of relationship"""
        strength = 0.5  # Default
        
        # Adjust based on verb intensity
        intense_verbs = ['love', 'hate', 'kill', 'protect']
        mild_verbs = ['like', 'dislike', 'help', 'ignore']
        
        verb_text = verb_token.text.lower()
        
        if any(iv in verb_text for iv in intense_verbs):
            strength = 0.9
        elif any(mv in verb_text for mv in mild_verbs):
            strength = 0.7
        
        # Adjust based on modifiers
        for child in verb_token.children:
            if child.dep_ == 'advmod':  # Adverbial modifier
                if child.text.lower() in ['deeply', 'truly', 'completely']:
                    strength = min(strength + 0.1, 1.0)
                elif child.text.lower() in ['slightly', 'barely']:
                    strength = max(strength - 0.1, 0.1)
        
        return strength
    
    def get_character_development(self, character_id: str) -> List[Dict[str, Any]]:
        """Get character development timeline"""
        character = self.characters.get(character_id)
        if not character:
            return []
        
        # Group mentions by position
        positions = sorted(set(m.start_pos for m in character.mentions))
        timeline = []
        
        for i, position in enumerate(positions):
            if i % 5 == 0:  # Sample every 5th position
                # Get mentions at this position
                position_mentions = [m for m in character.mentions if m.start_pos == position]
                
                if position_mentions:
                    # Extract attributes from context
                    attributes = {}
                    for mention in position_mentions:
                        # Simple attribute extraction from context
                        context = mention.context.lower()
                        
                        # Check for emotional states
                        emotions = ['happy', 'sad', 'angry', 'afraid', 'excited', 'calm']
                        for emotion in emotions:
                            if emotion in context:
                                if 'emotion' not in attributes:
                                    attributes['emotion'] = []
                                attributes['emotion'].append(emotion)
                    
                    timeline.append({
                        'position': position,
                        'mentions': [m.to_dict() for m in position_mentions],
                        'attributes': attributes,
                        'relationships': character.relationships
                    })
        
        return timeline
    
    def visualize_character_network(self, 
                                  output_path: Optional[Path] = None,
                                  show_labels: bool = True):
        """Visualize character relationship network"""
        if not self.character_graph:
            logger.warning("No character relationships to visualize")
            return
        
        plt.figure(figsize=(14, 10))
        
        # Layout
        pos = nx.spring_layout(self.character_graph, k=1, iterations=50)
        
        # Draw nodes with size based on mention count
        node_sizes = []
        for node in self.character_graph.nodes():
            char = self.characters.get(node)
            size = char.metadata.get("mention_count", 1) * 50 if char else 50
            node_sizes.append(size)
        
        nx.draw_networkx_nodes(
            self.character_graph, pos,
            node_color='lightblue',
            node_size=node_sizes,
            alpha=0.8
        )
        
        # Draw edges with color based on relationship type
        edge_colors = []
        edge_widths = []
        
        for u, v, data in self.character_graph.edges(data=True):
            # Color by relationship type
            relation = data.get('relation', 'neutral')
            if relation == RelationshipType.FRIENDSHIP.value:
                edge_colors.append('green')
            elif relation == RelationshipType.ADVERSARIAL.value:
                edge_colors.append('red')
            elif relation == RelationshipType.FAMILY.value:
                edge_colors.append('purple')
            elif relation == RelationshipType.PROFESSIONAL.value:
                edge_colors.append('blue')
            else:
                edge_colors.append('gray')
            
            # Width based on strength
            strength = data.get('strength', 0.5)
            edge_widths.append(strength * 3)
        
        nx.draw_networkx_edges(
            self.character_graph, pos,
            edge_color=edge_colors,
            width=edge_widths,
            alpha=0.6,
            arrows=True,
            arrowsize=20
        )
        
        # Draw labels
        if show_labels:
            labels = {}
            for node in self.character_graph.nodes():
                char = self.characters.get(node)
                labels[node] = char.canonical_name if char else node
            
            nx.draw_networkx_labels(
                self.character_graph, pos,
                labels=labels,
                font_size=10,
                font_weight='bold'
            )
        
        plt.title("Character Relationship Network")
        plt.axis('off')
        
        # Add legend
        import matplotlib.patches as mpatches
        
        legend_patches = [
            mpatches.Patch(color='green', label='Friendship'),
            mpatches.Patch(color='red', label='Adversarial'),
            mpatches.Patch(color='purple', label='Family'),
            mpatches.Patch(color='blue', label='Professional'),
            mpatches.Patch(color='gray', label='Neutral')
        ]
        
        plt.legend(handles=legend_patches, loc='upper right')
        
        # Save or show
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved network visualization to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def get_character_summary(self, character_id: str) -> Dict[str, Any]:
        """Get summary for a character"""
        character = self.characters.get(character_id)
        if not character:
            return {}
        
        # Calculate importance metrics
        centrality = 0
        if character_id in self.character_graph:
            centrality = nx.degree_centrality(self.character_graph).get(character_id, 0)
        
        summary = {
            'id': character.id,
            'name': character.canonical_name,
            'aliases': list(character.aliases),
            'mention_count': len(character.mentions),
            'first_seen': character.metadata.get('first_seen'),
            'chunks_seen': len(character.metadata.get('chunks_seen', set())),
            'attributes': character.attributes,
            'relationship_count': sum(len(rels) for rels in character.relationships.values()),
            'centrality': centrality,
            'development_stages': len(character.development_timeline)
        }
        
        return summary
    
    def save_characters(self, file_path: Path):
        """Save characters to disk"""
        data = {
            'characters': {k: v.to_dict() for k, v in self.characters.items()},
            'graph_edges': list(self.character_graph.edges(data=True)),
            'stats': self.stats
        }
        
        import pickle
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"Saved {len(self.characters)} characters to {file_path}")
    
    def load_characters(self, file_path: Path):
        """Load characters from disk"""
        import pickle
        
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        # Reconstruct characters
        self.characters = {}
        for char_id, char_data in data.get('characters', {}).items():
            # Convert aliases back to set
            if 'aliases' in char_data:
                char_data['aliases'] = set(char_data['aliases'])
            
            # Reconstruct Character object
            character = Character(
                id=char_data['id'],
                canonical_name=char_data['canonical_name'],
                aliases=char_data['aliases'],
                mentions=[CharacterMention(**m) for m in char_data.get('mentions', [])],
                attributes=char_data.get('attributes', {}),
                relationships=char_data.get('relationships', {}),
                development_timeline=char_data.get('development_timeline', []),
                coreference_chains=char_data.get('coreference_chains', []),
                metadata=char_data.get('metadata', {})
            )
            
            self.characters[char_id] = character
        
        # Reconstruct graph
        self.character_graph = nx.Graph()
        for u, v, edge_data in data.get('graph_edges', []):
            self.character_graph.add_edge(u, v, **edge_data)
        
        # Load statistics
        self.stats = data.get('stats', self.stats)
        
        logger.info(f"Loaded {len(self.characters)} characters from {file_path}")
# Backwards-compatible alias expected by api_integration
CharacterTracker = AdvancedCharacterTracker
