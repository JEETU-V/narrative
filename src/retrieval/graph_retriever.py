"""Graph-based retrieval using narrative structure and relationships"""
import networkx as nx
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
import logging
from dataclasses import dataclass, field
from collections import defaultdict, deque
import heapq

from config.paths import paths
from config.settings import config
from src.ner.character_tracker import AdvancedCharacterTracker

logger = logging.getLogger(__name__)

@dataclass
class GraphNode:
    """Node in the narrative graph"""
    node_id: str
    node_type: str  # character, event, location, concept
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embeddings: Optional[np.ndarray] = None
    importance_score: float = 0.5

@dataclass
class GraphEdge:
    """Edge in the narrative graph"""
    source_id: str
    target_id: str
    relation_type: str
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class GraphRetrievalResult:
    """Result from graph-based retrieval"""
    node: GraphNode
    relevance_score: float
    path_to_query: List[Tuple[str, str, float]]  # List of (node_id, relation_type, weight)
    graph_metrics: Dict[str, float]
    metadata: Dict[str, Any] = field(default_factory=dict)

class GraphRetriever:
    """Graph-based retriever using narrative structure"""
    
    def __init__(self, config):
        self.config = config
        
        # Narrative graph
        self.graph = nx.MultiDiGraph()  # Directed multigraph for multiple relationship types
        
        # Node and edge stores
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: Dict[Tuple[str, str, int], GraphEdge] = {}  # (source, target, key) -> edge
        
        # Indexes
        self.type_index: Dict[str, Set[str]] = defaultdict(set)
        self.content_index: Dict[str, Set[str]] = defaultdict(set)
        
        # Graph metrics cache
        self.metrics_cache = {}
        
        logger.info("GraphRetriever initialized")
    
    def build_graph_from_narrative(self,
                                  chunks: List[Dict[str, Any]],
                                  character_analysis: Optional[Dict[str, Any]] = None,
                                  temporal_analysis: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Build narrative graph from chunks and analyses
        
        Args:
            chunks: List of text chunks
            character_analysis: Character analysis results
            temporal_analysis: Temporal analysis results
            
        Returns:
            Graph building statistics
        """
        logger.info(f"Building narrative graph from {len(chunks)} chunks")
        
        # Clear existing graph
        self.graph.clear()
        self.nodes.clear()
        self.edges.clear()
        self.type_index.clear()
        self.content_index.clear()
        
        # Add chunk nodes
        for i, chunk in enumerate(chunks):
            chunk_id = chunk.get('chunk_id', f'chunk_{i}')
            chunk_text = chunk.get('text', '')
            
            chunk_node = GraphNode(
                node_id=chunk_id,
                node_type='chunk',
                content=chunk_text,
                metadata={
                    'position': chunk.get('start_pos', i * 1000),
                    'length': len(chunk_text),
                    'chunk_index': i
                }
            )
            
            self.add_node(chunk_node)
        
        # Add character nodes if available
        if character_analysis and 'characters' in character_analysis:
            for character in character_analysis['characters']:
                if hasattr(character, 'id'):
                    char_id = character.id
                    char_name = character.canonical_name if hasattr(character, 'canonical_name') else str(character)
                elif isinstance(character, dict):
                    char_id = character.get('id', f'char_{hash(str(character)) % 10000}')
                    char_name = character.get('canonical_name', str(character))
                else:
                    continue
                
                char_node = GraphNode(
                    node_id=char_id,
                    node_type='character',
                    content=char_name,
                    metadata={
                        'mention_count': len(character.mentions) if hasattr(character, 'mentions') else 0,
                        'attributes': character.attributes if hasattr(character, 'attributes') else {}
                    }
                )
                
                self.add_node(char_node)
                
                # Connect characters to chunks where they appear
                if hasattr(character, 'mentions'):
                    for mention in character.mentions:
                        if hasattr(mention, 'chunk_id') and mention.chunk_id:
                            self.add_edge(
                                source_id=char_id,
                                target_id=mention.chunk_id,
                                relation_type='appears_in',
                                weight=0.8
                            )
        
        # Add temporal event nodes if available
        if temporal_analysis and 'events' in temporal_analysis:
            for event in temporal_analysis['events']:
                if hasattr(event, 'event_id'):
                    event_id = event.event_id
                    event_text = event.text
                    event_time = event.normalized_time
                elif isinstance(event, dict):
                    event_id = event.get('event_id', f'event_{hash(str(event)) % 10000}')
                    event_text = event.get('text', '')
                    event_time = event.get('normalized_time')
                else:
                    continue
                
                event_node = GraphNode(
                    node_id=event_id,
                    node_type='event',
                    content=event_text,
                    metadata={
                        'time': event_time,
                        'position': event.position if hasattr(event, 'position') else 0
                    }
                )
                
                self.add_node(event_node)
                
                # Connect events to chunks
                if hasattr(event, 'chunk_id') and event.chunk_id:
                    self.add_edge(
                        source_id=event_id,
                        target_id=event.chunk_id,
                        relation_type='described_in',
                        weight=0.9
                    )
        
        # Add relationships between characters
        if character_analysis and 'characters' in character_analysis:
            for character in character_analysis['characters']:
                if hasattr(character, 'relationships'):
                    for rel_type, rels in character.relationships.items():
                        for other_char_id, strength in rels:
                            self.add_edge(
                                source_id=character.id,
                                target_id=other_char_id,
                                relation_type=rel_type,
                                weight=strength
                            )
        
        # Add sequential relationships between chunks
        for i in range(len(chunks) - 1):
            chunk_id1 = chunks[i].get('chunk_id', f'chunk_{i}')
            chunk_id2 = chunks[i + 1].get('chunk_id', f'chunk_{i+1}')
            
            self.add_edge(
                source_id=chunk_id1,
                target_id=chunk_id2,
                relation_type='follows',
                weight=0.7
            )
        
        # Calculate node importance
        self._calculate_node_importance()
        
        stats = self.get_graph_stats()
        logger.info(f"Graph built: {stats}")
        
        return stats
    
    def add_node(self, node: GraphNode):
        """Add node to graph"""
        self.nodes[node.node_id] = node
        self.graph.add_node(node.node_id, **node.metadata)
        
        # Update indexes
        self.type_index[node.node_type].add(node.node_id)
        
        # Index content keywords
        if node.content:
            keywords = set(node.content.lower().split()[:10])  # First 10 words
            for keyword in keywords:
                self.content_index[keyword].add(node.node_id)
    
    def add_edge(self, 
                source_id: str, 
                target_id: str, 
                relation_type: str,
                weight: float = 1.0,
                metadata: Optional[Dict[str, Any]] = None):
        """Add edge to graph"""
        if source_id not in self.nodes or target_id not in self.nodes:
            logger.warning(f"Cannot add edge: node {source_id} or {target_id} not found")
            return
        
        edge = GraphEdge(
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            weight=weight,
            metadata=metadata or {}
        )
        
        # Add to graph
        edge_key = self.graph.add_edge(source_id, target_id, 
                                      relation=relation_type,
                                      weight=weight,
                                      **metadata or {})
        
        # Store edge
        self.edges[(source_id, target_id, edge_key)] = edge
    
    def _calculate_node_importance(self):
        """Calculate importance scores for nodes"""
        if not self.graph:
            return
        
        # Calculate centrality measures
        try:
            # Degree centrality
            degree_centrality = nx.degree_centrality(self.graph)
            
            # Betweenness centrality (sampled for large graphs)
            if len(self.graph) < 1000:
                betweenness = nx.betweenness_centrality(self.graph, normalized=True)
            else:
                betweenness = nx.betweenness_centrality(self.graph, k=100, normalized=True)
            
            # PageRank
            pagerank = nx.pagerank(self.graph, alpha=0.85)
            
            # Combine centrality measures
            for node_id in self.graph.nodes():
                degree = degree_centrality.get(node_id, 0)
                between = betweenness.get(node_id, 0)
                pr = pagerank.get(node_id, 0)
                
                # Weighted combination
                importance = 0.4 * degree + 0.3 * between + 0.3 * pr
                
                # Update node
                if node_id in self.nodes:
                    self.nodes[node_id].importance_score = importance
                    self.nodes[node_id].metadata['centrality_degree'] = degree
                    self.nodes[node_id].metadata['centrality_betweenness'] = between
                    self.nodes[node_id].metadata['centrality_pagerank'] = pr
        
        except Exception as e:
            logger.error(f"Error calculating node importance: {e}")
    
    def retrieve_from_graph(self,
                          query: str,
                          query_node_id: Optional[str] = None,
                          node_types: Optional[List[str]] = None,
                          max_distance: int = 3,
                          top_k: int = 10) -> List[GraphRetrievalResult]:
        """
        Retrieve from graph based on query
        
        Args:
            query: Text query
            query_node_id: Specific node to start from (optional)
            node_types: Filter by node types (optional)
            max_distance: Maximum graph distance
            top_k: Number of results to return
            
        Returns:
            List of graph retrieval results
        """
        logger.debug(f"Graph retrieval for query: {query[:50]}...")
        
        # Find starting nodes
        start_nodes = self._find_starting_nodes(query, query_node_id)
        if not start_nodes:
            return []
        
        # Perform graph traversal
        results = []
        visited = set()
        
        for start_node_id, start_relevance in start_nodes:
            # BFS traversal
            queue = deque([(start_node_id, 0, [], start_relevance)])  # (node_id, distance, path, cumulative_relevance)
            
            while queue:
                current_node_id, distance, path, cumulative_relevance = queue.popleft()
                
                if current_node_id in visited or distance > max_distance:
                    continue
                
                visited.add(current_node_id)
                
                # Get current node
                current_node = self.nodes.get(current_node_id)
                if not current_node:
                    continue
                
                # Check node type filter
                if node_types and current_node.node_type not in node_types:
                    continue
                
                # Skip starting node in results
                if current_node_id != start_node_id:
                    # Calculate relevance score
                    relevance_score = self._calculate_node_relevance(
                        current_node, query, start_relevance, distance, cumulative_relevance
                    )
                    
                    result = GraphRetrievalResult(
                        node=current_node,
                        relevance_score=relevance_score,
                        path_to_query=path.copy(),
                        graph_metrics=self._get_node_metrics(current_node_id),
                        metadata={
                            'distance_from_start': distance,
                            'start_node': start_node_id,
                            'path_length': len(path)
                        }
                    )
                    
                    results.append(result)
                
                # Expand to neighbors
                if distance < max_distance:
                    for neighbor in self.graph.neighbors(current_node_id):
                        if neighbor not in visited:
                            # Get edge information
                            edges_data = self.graph.get_edge_data(current_node_id, neighbor)
                            if edges_data:
                                for edge_key, edge_attrs in edges_data.items():
                                    relation_type = edge_attrs.get('relation', 'unknown')
                                    edge_weight = edge_attrs.get('weight', 0.5)
                                    
                                    # Update path
                                    new_path = path + [(current_node_id, relation_type, edge_weight)]
                                    
                                    # Update cumulative relevance
                                    new_cumulative_relevance = cumulative_relevance * edge_weight
                                    
                                    queue.append((neighbor, distance + 1, new_path, new_cumulative_relevance))
        
        # Sort and return top_k results
        results.sort(key=lambda x: x.relevance_score, reverse=True)
        
        # Apply diversity filter
        if len(results) > top_k:
            results = self._filter_for_diversity(results, top_k)
        
        return results[:top_k]
    
    def _find_starting_nodes(self, query: str, query_node_id: Optional[str] = None) -> List[Tuple[str, float]]:
        """Find starting nodes for graph traversal"""
        start_nodes = []
        
        # If specific node is provided, use it
        if query_node_id and query_node_id in self.nodes:
            start_nodes.append((query_node_id, 1.0))
            return start_nodes
        
        # Search for nodes relevant to query
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        # Score all nodes by relevance to query
        node_scores = []
        
        for node_id, node in self.nodes.items():
            score = 0.0
            
            # Content match
            if node.content:
                content_lower = node.content.lower()
                
                # Exact phrase match
                if query_lower in content_lower:
                    score += 0.8
                
                # Word overlap
                content_words = set(content_lower.split())
                overlap = len(query_words.intersection(content_words))
                if query_words:
                    score += 0.6 * (overlap / len(query_words))
            
            # Metadata match
            metadata_str = str(node.metadata).lower()
            if query_lower in metadata_str:
                score += 0.4
            
            # Boost important nodes
            score += node.importance_score * 0.3
            
            if score > 0.1:
                node_scores.append((node_id, score))
        
        # Sort by score
        node_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Take top 3 starting nodes
        for node_id, score in node_scores[:3]:
            start_nodes.append((node_id, score))
        
        return start_nodes
    
    def _calculate_node_relevance(self,
                                 node: GraphNode,
                                 query: str,
                                 start_relevance: float,
                                 distance: int,
                                 cumulative_relevance: float) -> float:
        """Calculate relevance score for a node"""
        base_relevance = 0.0
        
        # Content relevance
        if node.content and query:
            content_lower = node.content.lower()
            query_lower = query.lower()
            
            # Check for query in content
            if query_lower in content_lower:
                base_relevance += 0.5
            
            # Word overlap
            content_words = set(content_lower.split())
            query_words = set(query_lower.split())
            overlap = len(content_words.intersection(query_words))
            if query_words:
                base_relevance += 0.3 * (overlap / len(query_words))
        
        # Node importance
        base_relevance += node.importance_score * 0.2
        
        # Apply distance decay
        distance_decay = 0.8 ** distance  # Exponential decay
        
        # Combine factors
        relevance = (base_relevance * 0.6 + cumulative_relevance * 0.4) * distance_decay
        
        return min(relevance, 1.0)
    
    def _get_node_metrics(self, node_id: str) -> Dict[str, float]:
        """Get graph metrics for a node"""
        if node_id in self.metrics_cache:
            return self.metrics_cache[node_id]
        
        metrics = {
            'degree': self.graph.degree(node_id),
            'in_degree': self.graph.in_degree(node_id),
            'out_degree': self.graph.out_degree(node_id),
            'importance': self.nodes[node_id].importance_score if node_id in self.nodes else 0.0
        }
        
        # Calculate local clustering coefficient
        try:
            clustering = nx.clustering(self.graph.to_undirected(), nodes=[node_id])
            metrics['clustering_coefficient'] = clustering.get(node_id, 0.0)
        except:
            metrics['clustering_coefficient'] = 0.0
        
        self.metrics_cache[node_id] = metrics
        return metrics
    
    def _filter_for_diversity(self, results: List[GraphRetrievalResult], top_k: int) -> List[GraphRetrievalResult]:
        """Filter results for diversity"""
        if len(results) <= top_k:
            return results
        
        selected = []
        remaining = results.copy()
        
        # Start with highest relevance
        first = remaining.pop(0)
        selected.append(first)
        
        while remaining and len(selected) < top_k:
            best_idx = -1
            best_diversity = -1
            
            for i, candidate in enumerate(remaining):
                # Calculate minimum similarity with selected results
                min_similarity = 1.0
                for selected_result in selected:
                    similarity = self._calculate_result_similarity(candidate, selected_result)
                    min_similarity = min(min_similarity, similarity)
                
                diversity = 1.0 - min_similarity
                
                # Combine with relevance
                combined_score = 0.7 * candidate.relevance_score + 0.3 * diversity
                
                if combined_score > best_diversity:
                    best_diversity = combined_score
                    best_idx = i
            
            if best_idx >= 0:
                selected.append(remaining.pop(best_idx))
            else:
                break
        
        return selected
    
    def _calculate_result_similarity(self, result1: GraphRetrievalResult, result2: GraphRetrievalResult) -> float:
        """Calculate similarity between two results"""
        # Compare node content
        content1 = result1.node.content.lower() if result1.node.content else ""
        content2 = result2.node.content.lower() if result2.node.content else ""
        
        if not content1 or not content2:
            return 0.0
        
        # Jaccard similarity of words
        words1 = set(content1.split())
        words2 = set(content2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def find_shortest_path(self, 
                          source_id: str, 
                          target_id: str,
                          relation_filter: Optional[List[str]] = None) -> Optional[List[Tuple[str, str, str]]]:
        """Find shortest path between two nodes"""
        if source_id not in self.graph or target_id not in self.graph:
            return None
        
        try:
            if relation_filter:
                # Create subgraph with filtered edges
                subgraph_edges = []
                for u, v, data in self.graph.edges(data=True):
                    if data.get('relation') in relation_filter:
                        subgraph_edges.append((u, v, data.get('weight', 1.0)))
                
                subgraph = nx.DiGraph()
                subgraph.add_weighted_edges_from(subgraph_edges)
                
                if source_id in subgraph and target_id in subgraph:
                    path = nx.shortest_path(subgraph, source=source_id, target=target_id, weight='weight')
                else:
                    return None
            else:
                path = nx.shortest_path(self.graph, source=source_id, target=target_id, weight='weight')
            
            # Convert path to list of edges with relations
            path_with_relations = []
            for i in range(len(path) - 1):
                u = path[i]
                v = path[i + 1]
                
                # Get edge data
                edges_data = self.graph.get_edge_data(u, v)
                if edges_data:
                    # Take the first edge
                    edge_key = list(edges_data.keys())[0]
                    edge_data = edges_data[edge_key]
                    
                    relation = edge_data.get('relation', 'unknown')
                    weight = edge_data.get('weight', 1.0)
                    
                    path_with_relations.append((u, v, relation, weight))
            
            return path_with_relations
        
        except nx.NetworkXNoPath:
            return None
        except Exception as e:
            logger.error(f"Error finding shortest path: {e}")
            return None
    
    def get_subgraph(self, 
                    node_ids: List[str],
                    depth: int = 1) -> Dict[str, Any]:
        """Get subgraph around specified nodes"""
        subgraph_nodes = set(node_ids)
        subgraph_edges = []
        
        # Expand to specified depth
        current_frontier = set(node_ids)
        for _ in range(depth):
            next_frontier = set()
            
            for node in current_frontier:
                # Add neighbors
                for neighbor in self.graph.neighbors(node):
                    if neighbor not in subgraph_nodes:
                        subgraph_nodes.add(neighbor)
                        next_frontier.add(neighbor)
                
                # Add reverse neighbors
                for predecessor in self.graph.predecessors(node):
                    if predecessor not in subgraph_nodes:
                        subgraph_nodes.add(predecessor)
                        next_frontier.add(predecessor)
            
            current_frontier = next_frontier
        
        # Collect edges within subgraph
        for u, v, data in self.graph.edges(data=True):
            if u in subgraph_nodes and v in subgraph_nodes:
                subgraph_edges.append({
                    'source': u,
                    'target': v,
                    'relation': data.get('relation', 'unknown'),
                    'weight': data.get('weight', 1.0)
                })
        
        # Get node details
        nodes_details = []
        for node_id in subgraph_nodes:
            node = self.nodes.get(node_id)
            if node:
                nodes_details.append({
                    'id': node.node_id,
                    'type': node.node_type,
                    'content': node.content[:100] + "..." if len(node.content) > 100 else node.content,
                    'importance': node.importance_score,
                    'metadata': node.metadata
                })
        
        return {
            'nodes': nodes_details,
            'edges': subgraph_edges,
            'node_count': len(subgraph_nodes),
            'edge_count': len(subgraph_edges)
        }
    
    def get_graph_stats(self) -> Dict[str, Any]:
        """Get graph statistics"""
        if not self.graph:
            return {"empty": True}
        
        try:
            stats = {
                'node_count': self.graph.number_of_nodes(),
                'edge_count': self.graph.number_of_edges(),
                'node_types': defaultdict(int),
                'relation_types': defaultdict(int),
                'density': nx.density(self.graph),
                'is_connected': nx.is_weakly_connected(self.graph),
                'is_dag': nx.is_directed_acyclic_graph(self.graph)
            }
            
            # Count node types
            for node in self.nodes.values():
                stats['node_types'][node.node_type] += 1
            
            # Count relation types
            for _, _, data in self.graph.edges(data=True):
                relation = data.get('relation', 'unknown')
                stats['relation_types'][relation] += 1
            
            # Convert defaultdicts to regular dicts
            stats['node_types'] = dict(stats['node_types'])
            stats['relation_types'] = dict(stats['relation_types'])
            
            # Calculate component statistics
            if stats['node_count'] > 0:
                weakly_connected_components = list(nx.weakly_connected_components(self.graph))
                stats['weakly_connected_components'] = len(weakly_connected_components)
                stats['largest_component_size'] = max(len(c) for c in weakly_connected_components)
            
            return stats
        
        except Exception as e:
            logger.error(f"Error calculating graph stats: {e}")
            return {"error": str(e)}
    
    def visualize_graph(self,
                       output_path: Optional[Path] = None,
                       node_ids: Optional[List[str]] = None,
                       depth: int = 2):
        """Visualize graph or subgraph"""
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        
        # Get subgraph if specific nodes are provided
        if node_ids:
            subgraph_data = self.get_subgraph(node_ids, depth)
            if not subgraph_data or subgraph_data['node_count'] == 0:
                logger.warning("No nodes to visualize")
                return
            
            # Create temporary graph for visualization
            viz_graph = nx.DiGraph()
            
            for node in subgraph_data['nodes']:
                viz_graph.add_node(node['id'], 
                                 node_type=node['type'],
                                 content=node['content'][:50])
            
            for edge in subgraph_data['edges']:
                viz_graph.add_edge(edge['source'], edge['target'],
                                 relation=edge['relation'],
                                 weight=edge['weight'])
            
            graph_to_visualize = viz_graph
            title = f"Subgraph (depth={depth})"
        else:
            graph_to_visualize = self.graph
            title = "Complete Narrative Graph"
        
        if graph_to_visualize.number_of_nodes() == 0:
            logger.warning("Graph is empty")
            return
        
        plt.figure(figsize=(16, 12))
        
        # Layout
        pos = nx.spring_layout(graph_to_visualize, k=2, iterations=50)
        
        # Color nodes by type
        node_types = [data.get('node_type', 'unknown') 
                     for _, data in graph_to_visualize.nodes(data=True)]
        unique_types = list(set(node_types))
        
        # Create color map
        cmap = cm.get_cmap('tab20', len(unique_types))
        type_to_color = {t: cmap(i) for i, t in enumerate(unique_types)}
        node_colors = [type_to_color[t] for t in node_types]
        
        # Draw nodes
        nx.draw_networkx_nodes(
            graph_to_visualize, pos,
            node_color=node_colors,
            node_size=300,
            alpha=0.8
        )
        
        # Draw edges
        nx.draw_networkx_edges(
            graph_to_visualize, pos,
            edge_color='gray',
            alpha=0.5,
            arrows=True,
            arrowsize=15,
            width=1
        )
        
        # Draw labels
        labels = {}
        for node, data in graph_to_visualize.nodes(data=True):
            content = data.get('content', str(node))
            # Truncate long labels
            if len(content) > 30:
                content = content[:27] + "..."
            labels[node] = content
        
        nx.draw_networkx_labels(
            graph_to_visualize, pos,
            labels=labels,
            font_size=8,
            font_weight='bold'
        )
        
        # Add legend for node types
        import matplotlib.patches as mpatches
        legend_patches = [mpatches.Patch(color=type_to_color[t], label=t) 
                         for t in unique_types]
        plt.legend(handles=legend_patches, loc='upper right', fontsize=8)
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.axis('off')
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved graph visualization to {output_path}")
        else:
            plt.show()