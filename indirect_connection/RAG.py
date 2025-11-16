"""
Advanced RAG System with Indirect Connection Discovery and OpenAI Integration
Implements techniques for finding causal relationships and cross-domain influences in news articles.
"""

import asyncio
import json
import logging
import networkx as nx
import numpy as np
import spacy
import csv
import os
from dotenv import load_dotenv, find_dotenv
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Set, Tuple, Optional, Any
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import re
from pathlib import Path
import pickle
import chromadb
from chromadb.config import Settings

# OpenAI integration (Azure OpenAI)
import openai
from openai import AsyncAzureOpenAI

logger = logging.getLogger(__name__)

# Load environment variables from .env if present
try:
    _env_path = find_dotenv()
    if _env_path:
        load_dotenv(_env_path, override=False)
except Exception:
    # Safe to ignore .env loading issues; fallback to OS env vars
    pass

@dataclass
class NewsArticle:
    """Data class representing a news article from CSV."""
    title: str
    author: str
    date: str
    content: str
    source_file: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            'title': self.title,
            'author': self.author,
            'date': self.date,
            'content': self.content,
            'source_file': self.source_file
        }

@dataclass
class EntityMention:
    """Represents an entity mention in text."""
    text: str
    label: str  # PERSON, ORG, SECTOR, etc.
    start: int
    end: int
    confidence: float = 1.0

@dataclass  
class RelationshipEdge:
    """Represents a relationship between two entities."""
    source: str
    target: str
    relation_type: str
    confidence: float
    evidence_text: str
    article_id: str
    timestamp: datetime

@dataclass
class CausalEvent:
    """Represents a causal event extracted from text."""
    cause_entity: str
    effect_entity: str
    cause_description: str
    effect_description: str
    confidence: float
    article_id: str
    timestamp: datetime
    keywords: List[str] = field(default_factory=list)

class OpenAIClient:
    """Azure OpenAI API client for text generation."""
    
    def __init__(
        self,
        api_key: str = None,
        model: str = None,
        azure_endpoint: str = None,
        azure_api_version: str = None,
        azure_deployment: str = None
    ):
        # Prefer Azure-specific env vars; fall back to OpenAI key if explicitly passed
        self.api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("Azure OpenAI API key must be provided via parameter or AZURE_OPENAI_API_KEY environment variable")

        self.endpoint = azure_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        if not self.endpoint:
            raise ValueError("Azure OpenAI endpoint must be provided via parameter or AZURE_OPENAI_ENDPOINT environment variable")

        self.api_version = azure_api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2024-05-01-preview")

        # In Azure, the 'model' argument is the deployment name
        self.model = azure_deployment or model or os.getenv("AZURE_OPENAI_DEPLOYMENT")
        if not self.model:
            raise ValueError("Azure OpenAI deployment name must be provided via parameter, config 'azure_deployment', or AZURE_OPENAI_DEPLOYMENT env var")

        self.client = AsyncAzureOpenAI(
            api_key=self.api_key,
            azure_endpoint=self.endpoint,
            api_version=self.api_version
        )
        
    async def generate_response(self, system_prompt: str, user_prompt: str, 
                              max_tokens: int = 1000, temperature: float = 0.7) -> str:
        """Generate response using Azure OpenAI API."""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=30.0
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error generating Azure OpenAI response: {e}")
            raise

class CSVParser:
    """Handles parsing of CSV news files."""
    
    def __init__(self):
        self.articles: List[NewsArticle] = []
    
    def parse_file(self, file_path: Path) -> List[NewsArticle]:
        """Parse a single CSV file and extract news articles."""
        try:
            articles = []
            
            with open(file_path, 'r', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                
                for row in reader:
                    try:
                        # Extract data from CSV columns - flexible column mapping
                        title = row.get('title', row.get('headline', 'Untitled')).strip()
                        content = row.get('content', row.get('text', row.get('body', ''))).strip()
                        date = row.get('date', row.get('published_date', str(datetime.now().date()))).strip()
                        author = row.get('author', row.get('source', 'Unknown')).strip()
                        url = row.get('url', '').strip()
                        
                        # Use URL as author/source identifier if available
                        if not author or author == 'Unknown':
                            if 'economictimes.indiatimes.com' in url:
                                author = "Economic Times"
                            elif 'reuters.com' in url:
                                author = "Reuters"
                            elif 'bloomberg.com' in url:
                                author = "Bloomberg"
                            else:
                                author = "News Source"
                        
                        if content and title:  # Only add articles with content
                            article = NewsArticle(
                                title=title,
                                author=author,
                                date=date,
                                content=content,
                                source_file=str(file_path)
                            )
                            articles.append(article)
                            
                    except Exception as e:
                        logger.warning(f"Error parsing CSV row in {file_path}: {e}")
                        continue
                        
            logger.info(f"Parsed {len(articles)} articles from {file_path}")
            return articles
            
        except Exception as e:
            logger.error(f"Error parsing CSV file {file_path}: {e}")
            return []
    
    def parse_directory(self, directory_path: Path) -> List[NewsArticle]:
        """Parse all CSV files in a directory."""
        all_articles = []
        csv_files = list(directory_path.glob("*.csv"))
        
        logger.info(f"Found {len(csv_files)} CSV files in {directory_path}")
        
        for csv_file in csv_files:
            articles = self.parse_file(csv_file)
            all_articles.extend(articles)
        
        logger.info(f"Total articles parsed: {len(all_articles)}")
        return all_articles

class SentenceTransformerEmbeddingClient:
    """Local embeddings using Sentence-Transformers."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: Optional[str] = None):
        try:
            from sentence_transformers import SentenceTransformer
            self.model_name = model_name
            self.device = device
            self.model = SentenceTransformer(model_name, device=device)
            logger.info(f"Initialized SentenceTransformer with model: {model_name}")
        except ImportError:
            logger.error("sentence-transformers not installed. Install with: pip install sentence-transformers")
            raise
        except Exception as e:
            logger.error(f"Error initializing SentenceTransformer: {e}")
            raise

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return False

    async def get_embedding(self, text: str) -> List[float]:
        """Get embedding for a single text."""
        try:
            vec = self.model.encode(text, normalize_embeddings=True)
            return vec.tolist()
        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            raise

    async def get_embeddings_batch(self, texts: List[str], batch_size: int = 256) -> List[List[float]]:
        """Get embeddings for multiple texts in batches."""
        try:
            vecs = self.model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False
            )
            return [v.tolist() for v in vecs]
        except Exception as e:
            logger.error(f"Error getting batch embeddings: {e}")
            raise

class ChromaVectorDB:
    """Persistent vector database using ChromaDB."""
    
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = None
        self._initialize_collection()
    
    def _initialize_collection(self):
        """Initialize or get existing collection."""
        try:
            self.collection = self.client.get_collection("news_articles")
            logger.info(f"Loaded existing ChromaDB collection with {self.collection.count()} documents")
        except:
            self.collection = self.client.create_collection("news_articles")
            logger.info("Created new ChromaDB collection")
    
    def add_chunks(self, chunks: List[Dict], embeddings: List[List[float]]):
        """Add chunks and their embeddings to ChromaDB."""
        if not chunks or not embeddings:
            return
        
        # Prepare data for ChromaDB
        documents = [chunk['text'] for chunk in chunks]
        metadatas = [chunk.get('metadata', {}) for chunk in chunks]
        ids = [f"doc_{i}" for i in range(len(chunks))]
        
        # Add to collection
        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        logger.info(f"Added {len(chunks)} documents to ChromaDB")
    
    def search(self, query_embedding: List[float], n_results: int = 10) -> Dict:
        """Search for similar documents using ChromaDB."""
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=['documents', 'metadatas', 'distances']
            )
            
            return {
                'documents': results['documents'][0] if results['documents'] else [],
                'metadatas': results['metadatas'][0] if results['metadatas'] else [],
                'distances': results['distances'][0] if results['distances'] else []
            }
        except Exception as e:
            logger.error(f"ChromaDB search error: {e}")
            return {'documents': [], 'metadatas': [], 'distances': []}
    
    def count(self) -> int:
        """Return number of documents in database."""
        return self.collection.count() if self.collection else 0
    
    def clear(self):
        """Clear all documents from the collection."""
        if self.collection:
            self.collection.delete(where={})
            logger.info("Cleared ChromaDB collection")

class EntityExtractor:
    """Enhanced entity extraction for financial and business domains."""
    
    def __init__(self):
        # Load spaCy model (install: python -m spacy download en_core_web_lg)
        try:
            self.nlp = spacy.load("en_core_web_lg")
        except OSError:
            logger.warning("spaCy model not found. Install with: python -m spacy download en_core_web_lg")
            try:
                # Fallback to smaller model
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                logger.error("No spaCy model found. Install with: python -m spacy download en_core_web_sm")
                self.nlp = None
        
        # Domain-specific patterns
        self.sector_patterns = {
            'IT': ['information technology', 'IT sector', 'tech companies', 'software', 'hardware', 'technology stocks'],
            'Banking': ['banks', 'banking sector', 'financial institutions', 'lending', 'credit'],
            'Healthcare': ['healthcare', 'pharmaceutical', 'biotech', 'medical devices', 'hospitals'],
            'Energy': ['oil', 'gas', 'renewable energy', 'utilities', 'power generation'],
            'Manufacturing': ['manufacturing', 'industrial', 'factories', 'production', 'supply chain'],
            'Real Estate': ['real estate', 'property', 'housing', 'construction', 'REIT'],
            'Retail': ['retail', 'consumer goods', 'e-commerce', 'shopping', 'consumer spending']
        }
        
        # Economic indicators
        self.economic_indicators = [
            'GDP', 'inflation', 'interest rates', 'unemployment', 'consumer confidence',
            'stock market', 'commodity prices', 'currency exchange', 'trade deficit',
            'federal reserve', 'monetary policy', 'fiscal policy'
        ]
        
        # Causal keywords
        self.causal_keywords = [
            'because of', 'due to', 'caused by', 'resulting from', 'triggered by',
            'leads to', 'results in', 'causes', 'impacts', 'affects', 'influences',
            'driven by', 'stemming from', 'attributed to', 'linked to'
        ]
    
    def extract_entities(self, text: str, article_id: str) -> List[EntityMention]:
        """Extract entities from text with domain-specific enhancement."""
        entities = []
        
        if not self.nlp:
            return self._extract_pattern_based(text, article_id)
        
        # SpaCy NER
        try:su
            doc = self.nlp(text[:1000])  # Limit text length for performance
            for ent in doc.ents:
                entities.append(EntityMention(
                    text=ent.text,
                    label=ent.label_,
                    start=ent.start_char,
                    end=ent.end_char,
                    confidence=1.0
                ))
        except Exception as e:
            logger.warning(f"Error in spaCy NER: {e}")
            return self._extract_pattern_based(text, article_id)
        
        # Add sector-specific entities
        text_lower = text.lower()
        for sector, patterns in self.sector_patterns.items():
            for pattern in patterns:
                if pattern in text_lower:
                    start_pos = text_lower.find(pattern)
                    entities.append(EntityMention(
                        text=pattern.title(),
                        label='SECTOR',
                        start=start_pos,
                        end=start_pos + len(pattern),
                        confidence=0.8
                    ))
        
        # Add economic indicators
        for indicator in self.economic_indicators:
            if indicator.lower() in text_lower:
                start_pos = text_lower.find(indicator.lower())
                entities.append(EntityMention(
                    text=indicator,
                    label='ECONOMIC_INDICATOR',
                    start=start_pos,
                    end=start_pos + len(indicator),
                    confidence=0.9
                ))
        
        return entities
    
    def _extract_pattern_based(self, text: str, article_id: str) -> List[EntityMention]:
        """Fallback pattern-based entity extraction."""
        entities = []
        
        # Company patterns (basic)
        company_pattern = r'\b[A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)*(?:\s+(?:Inc|Corp|LLC|Ltd|Co))\.?\b'
        for match in re.finditer(company_pattern, text):
            entities.append(EntityMention(
                text=match.group(),
                label='ORG',
                start=match.start(),
                end=match.end(),
                confidence=0.7
            ))
        
        return entities

class CausalRelationshipExtractor:
    """Extracts causal relationships from text using pattern matching and ML."""
    
    def __init__(self):
        self.causal_patterns = [
            # Direct causation patterns
            (r'(.+?)\s+(?:caused|triggered|led to|resulted in)\s+(.+?)(?:\.|,|;|$)', 'CAUSES'),
            (r'(.+?)\s+(?:due to|because of|owing to|as a result of)\s+(.+?)(?:\.|,|;|$)', 'CAUSED_BY'),
            (r'(.+?)\s+(?:impacts?|affects?|influences?)\s+(.+?)(?:\.|,|;|$)', 'INFLUENCES'),
            
            # Economic causation patterns
            (r'(.+?)\s+(?:drives|boosts|hurts|damages)\s+(.+?)(?:\.|,|;|$)', 'ECONOMIC_IMPACT'),
            (r'(?:rising|falling|increasing|decreasing)\s+(.+?)\s+(?:puts pressure on|benefits)\s+(.+?)(?:\.|,|;|$)', 'MARKET_PRESSURE'),
            
            # Sector interdependence patterns
            (r'(.+?)\s+sector\s+(?:depends on|relies on|is tied to)\s+(.+?)(?:\.|,|;|$)', 'DEPENDENCY'),
            (r'weakness in\s+(.+?)\s+(?:spills over to|affects)\s+(.+?)(?:\.|,|;|$)', 'CONTAGION')
        ]
        
        # Sentiment-based causation indicators
        self.negative_indicators = ['decline', 'fall', 'drop', 'crash', 'collapse', 'weakness', 'pressure']
        self.positive_indicators = ['rise', 'growth', 'boom', 'strength', 'recovery', 'expansion']
    
    def extract_causal_events(self, text: str, entities: List[EntityMention], 
                            article_id: str, timestamp: datetime) -> List[CausalEvent]:
        """Extract causal relationships from text."""
        causal_events = []
        
        for pattern, relation_type in self.causal_patterns:
            try:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                
                for match in matches:
                    cause_text = match.group(1).strip()
                    effect_text = match.group(2).strip()
                    
                    # Extract entities from cause and effect
                    cause_entities = self._find_entities_in_span(entities, match.start(1), match.end(1))
                    effect_entities = self._find_entities_in_span(entities, match.start(2), match.end(2))
                    
                    if cause_entities and effect_entities:
                        for cause_entity in cause_entities:
                            for effect_entity in effect_entities:
                                confidence = self._calculate_causal_confidence(
                                    cause_text, effect_text, relation_type
                                )
                                
                                causal_event = CausalEvent(
                                    cause_entity=cause_entity.text,
                                    effect_entity=effect_entity.text,
                                    cause_description=cause_text,
                                    effect_description=effect_text,
                                    confidence=confidence,
                                    article_id=article_id,
                                    timestamp=timestamp,
                                    keywords=self._extract_keywords(cause_text + " " + effect_text)
                                )
                                causal_events.append(causal_event)
            except Exception as e:
                logger.warning(f"Error extracting causal events with pattern {pattern}: {e}")
                continue
        
        return causal_events
    
    def _find_entities_in_span(self, entities: List[EntityMention], start: int, end: int) -> List[EntityMention]:
        """Find entities within a text span."""
        return [entity for entity in entities if entity.start >= start and entity.end <= end]
    
    def _calculate_causal_confidence(self, cause_text: str, effect_text: str, relation_type: str) -> float:
        """Calculate confidence score for causal relationship."""
        base_confidence = 0.5
        
        # Boost confidence for economic/financial terms
        economic_terms = ['market', 'stock', 'price', 'profit', 'revenue', 'economy', 'sector']
        cause_economic = sum(1 for term in economic_terms if term in cause_text.lower())
        effect_economic = sum(1 for term in economic_terms if term in effect_text.lower())
        
        confidence = base_confidence + (cause_economic + effect_economic) * 0.1
        
        # Boost for strong causal indicators
        strong_indicators = ['directly', 'significantly', 'major', 'substantial']
        if any(indicator in (cause_text + effect_text).lower() for indicator in strong_indicators):
            confidence += 0.2
        
        return min(confidence, 1.0)
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords from causal description."""
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        return [word for word in words if word not in {'the', 'and', 'but', 'or', 'as', 'at', 'be', 'or'}]

class KnowledgeGraph:
    """Builds and queries a knowledge graph of entity relationships."""
    
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.entity_embeddings = {}
        self.temporal_events = []
        
    def add_entity(self, entity: str, entity_type: str, metadata: Dict = None):
        """Add entity to knowledge graph."""
        if not self.graph.has_node(entity):
            self.graph.add_node(entity, type=entity_type, **(metadata or {}))
    
    def add_relationship(self, edge: RelationshipEdge):
        """Add relationship edge to knowledge graph."""
        self.add_entity(edge.source, "UNKNOWN")  # Will be updated with proper type later
        self.add_entity(edge.target, "UNKNOWN")
        
        self.graph.add_edge(
            edge.source,
            edge.target,
            relation_type=edge.relation_type,
            confidence=edge.confidence,
            evidence=edge.evidence_text,
            article_id=edge.article_id,
            timestamp=edge.timestamp
        )
    
    def add_causal_event(self, event: CausalEvent):
        """Add causal event to knowledge graph."""
        self.add_entity(event.cause_entity, "ENTITY")
        self.add_entity(event.effect_entity, "ENTITY")
        
        edge = RelationshipEdge(
            source=event.cause_entity,
            target=event.effect_entity,
            relation_type="CAUSAL_INFLUENCE",
            confidence=event.confidence,
            evidence_text=f"{event.cause_description} -> {event.effect_description}",
            article_id=event.article_id,
            timestamp=event.timestamp
        )
        self.add_relationship(edge)
        self.temporal_events.append(event)
    
    def find_indirect_paths(self, source: str, target: str, max_path_length: int = 4) -> List[List[str]]:
        """Find indirect connection paths between entities."""
        # Guard: ensure nodes exist
        if source not in self.graph or target not in self.graph:
            return []
        
        try:
            # Find all simple paths up to max_path_length
            paths = list(nx.all_simple_paths(
                self.graph, source, target, cutoff=max_path_length
            ))
            
            # Sort paths by length and confidence
            scored_paths = []
            for path in paths:
                path_confidence = self._calculate_path_confidence(path)
                scored_paths.append((path, path_confidence))
            
            # Return top paths sorted by confidence
            scored_paths.sort(key=lambda x: x[1], reverse=True)
            return [path for path, _ in scored_paths[:10]]  # Top 10 paths
            
        except (nx.NetworkXNoPath, nx.NodeNotFound, nx.NetworkXError) as e:
            logger.debug(f"No path found between {source} and {target}: {e}")
            return []
        except Exception as e:
            logger.error(f"Error finding paths: {e}")
            return []
    
    def _calculate_path_confidence(self, path: List[str]) -> float:
        """Calculate confidence score for a connection path."""
        if len(path) < 2:
            return 0.0
        
        total_confidence = 1.0
        for i in range(len(path) - 1):
            source, target = path[i], path[i + 1]
            
            if self.graph.has_edge(source, target):
                edge_data = self.graph.get_edge_data(source, target)
                # Handle multiple edges between same nodes
                if isinstance(edge_data, dict):
                    confidence = max(data.get('confidence', 0.5) for data in edge_data.values())
                else:
                    confidence = edge_data.get('confidence', 0.5)
                
                total_confidence *= confidence
            else:
                total_confidence *= 0.1  # Penalty for missing direct connection
        
        # Apply path length penalty
        length_penalty = 0.9 ** (len(path) - 2)
        return total_confidence * length_penalty
    
    def get_temporal_influences(self, entity: str, time_window_days: int = 30) -> List[CausalEvent]:
        """Get temporal causal influences affecting an entity."""
        target_time = datetime.now()
        start_time = target_time - timedelta(days=time_window_days)
        
        influences = []
        for event in self.temporal_events:
            if (event.effect_entity == entity and 
                start_time <= event.timestamp <= target_time):
                influences.append(event)
        
        # Sort by recency and confidence
        influences.sort(key=lambda x: (x.timestamp, x.confidence), reverse=True)
        return influences
    
    def cluster_related_entities(self, target_entity: str, similarity_threshold: float = 0.7) -> Dict[str, List[str]]:
        """Cluster entities related to target entity by relationship type."""
        related = defaultdict(list)
        # Guard: target entity must exist in graph
        if target_entity not in self.graph:
            return {}
        
        try:
            # Direct connections
            for neighbor in self.graph.neighbors(target_entity):
                edge_data = self.graph.get_edge_data(target_entity, neighbor)
                if isinstance(edge_data, dict):
                    for data in edge_data.values():
                        relation_type = data.get('relation_type', 'UNKNOWN')
                        confidence = data.get('confidence', 0.0)
                        if confidence >= similarity_threshold:
                            related[relation_type].append(neighbor)
                
            # Reverse connections (entities that influence target)
            for predecessor in self.graph.predecessors(target_entity):
                edge_data = self.graph.get_edge_data(predecessor, target_entity)
                if isinstance(edge_data, dict):
                    for data in edge_data.values():
                        relation_type = "INFLUENCED_BY_" + data.get('relation_type', 'UNKNOWN')
                        confidence = data.get('confidence', 0.0)
                        if confidence >= similarity_threshold:
                            related[relation_type].append(predecessor)
        except Exception as e:
            logger.error(f"Error clustering related entities: {e}")
        
        return dict(related)
    
    def save_graph(self, filepath: str = "./knowledge_graph.pkl"):
        """Save the knowledge graph to disk using pickle."""
        try:
            graph_data = {
                'graph': self.graph,
                'entity_embeddings': self.entity_embeddings,
                'temporal_events': self.temporal_events
            }
            with open(filepath, 'wb') as f:
                pickle.dump(graph_data, f)
            logger.info(f"Knowledge graph saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving knowledge graph: {e}")
            raise
    
    def load_graph(self, filepath: str = "./knowledge_graph.pkl"):
        """Load the knowledge graph from disk using pickle."""
        try:
            with open(filepath, 'rb') as f:
                graph_data = pickle.load(f)
            
            self.graph = graph_data['graph']
            self.entity_embeddings = graph_data['entity_embeddings']
            self.temporal_events = graph_data['temporal_events']
            
            logger.info(f"Knowledge graph loaded from {filepath}")
            logger.info(f"Loaded {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
        except FileNotFoundError:
            logger.info(f"No existing knowledge graph found at {filepath}")
        except Exception as e:
            logger.error(f"Error loading knowledge graph: {e}")
            raise
    
    def graph_exists(self, filepath: str = "./knowledge_graph.pkl") -> bool:
        """Check if a saved knowledge graph exists."""
        return Path(filepath).exists()

class IndirectConnectionRetriever:
    """Enhanced retriever that finds indirect connections between concepts."""
    
    def __init__(self, knowledge_graph: KnowledgeGraph, vector_db, embedding_client):
        self.kg = knowledge_graph
        self.vector_db = vector_db
        self.embedding_client = embedding_client
        
        # Expansion strategies
        self.expansion_strategies = {
            'causal_chain': self._expand_causal_chain,
            'temporal_correlation': self._expand_temporal_correlation,
            'sector_contagion': self._expand_sector_contagion,
            'economic_indicators': self._expand_economic_indicators
        }
    
    async def retrieve_with_indirect_connections(self, query: str, primary_entity: str, 
                                               n_results: int = 10) -> Dict[str, Any]:
        """Retrieve documents considering indirect connections."""
        
        try:
            # Step 1: Standard retrieval
            query_embedding = await self.embedding_client.get_embedding(query)
            direct_results = self.vector_db.search(query_embedding, n_results)
            
            # Step 2: Identify query entities and expand search space
            expanded_queries = await self._generate_expansion_queries(query, primary_entity)
            
            # Step 3: Retrieve for expanded queries
            indirect_results = []
            for expanded_query in expanded_queries[:5]:  # Limit to top 5 expansions
                try:
                    expanded_embedding = await self.embedding_client.get_embedding(expanded_query['query'])
                    results = self.vector_db.search(expanded_embedding, n_results//2)
                    
                    # Add expansion metadata
                    for i, doc in enumerate(results['documents']):
                        indirect_results.append({
                            'document': doc,
                            'metadata': results['metadatas'][i],
                            'distance': results['distances'][i],
                            'expansion_type': expanded_query['type'],
                            'expansion_path': expanded_query.get('path', []),
                            'relevance_boost': expanded_query.get('boost', 1.0)
                        })
                except Exception as e:
                    logger.warning(f"Error in expanded query processing: {e}")
                    continue
            
            # Step 4: Combine and re-rank results
            combined_results = self._combine_direct_and_indirect_results(
                direct_results, indirect_results
            )
            
            return {
                'documents': combined_results,
                'expansion_used': len(expanded_queries) > 0,
                'indirect_connections': self._extract_connection_explanations(combined_results)
            }
        
        except Exception as e:
            logger.error(f"Error in indirect connection retrieval: {e}")
            # Fallback to direct results only
            query_embedding = await self.embedding_client.get_embedding(query)
            direct_results = self.vector_db.search(query_embedding, n_results)
            
            combined_results = [{
                'document': doc,
                'metadata': direct_results['metadatas'][i],
                'distance': direct_results['distances'][i],
                'final_score': 1.0 / (1.0 + direct_results['distances'][i]),
                'result_type': 'direct'
            } for i, doc in enumerate(direct_results['documents'])]
            
            return {
                'documents': combined_results,
                'expansion_used': False,
                'indirect_connections': []
            }
    
    async def _generate_expansion_queries(self, original_query: str, primary_entity: str) -> List[Dict]:
        """Generate expanded queries to find indirect connections."""
        expansion_queries = []
        
        for strategy_name, strategy_func in self.expansion_strategies.items():
            try:
                expanded = await strategy_func(original_query, primary_entity)
                expansion_queries.extend(expanded)
            except Exception as e:
                logger.warning(f"Error in expansion strategy {strategy_name}: {e}")
                continue
        
        return expansion_queries
    
    async def _expand_causal_chain(self, query: str, entity: str) -> List[Dict]:
        """Expand query based on causal chains in knowledge graph."""
        expansions = []
        
        # Find entities that causally influence the target entity
        indirect_paths = self.kg.find_indirect_paths(entity, entity, max_path_length=3)
        
        for path in indirect_paths[:3]:  # Limit to top 3 paths
            if len(path) > 2:  # Only consider indirect paths
                intermediate_entities = path[1:-1]  # Entities in the middle of the path
                
                expansion_query = f"{query} {' '.join(intermediate_entities)} impact influence"
                expansions.append({
                    'query': expansion_query,
                    'type': 'causal_chain',
                    'path': path,
                    'boost': self.kg._calculate_path_confidence(path)
                })
        
        return expansions
    
    async def _expand_temporal_correlation(self, query: str, entity: str) -> List[Dict]:
        """Expand based on temporal correlations and recent events."""
        expansions = []
        
        # Get recent causal influences
        recent_influences = self.kg.get_temporal_influences(entity, time_window_days=90)
        
        for influence in recent_influences[:3]:  # Top 3 recent influences
            expansion_query = f"{query} {influence.cause_entity} recent trends market conditions"
            expansions.append({
                'query': expansion_query,
                'type': 'temporal_correlation',
                'path': [influence.cause_entity, entity],
                'boost': influence.confidence
            })
        
        return expansions
    
    async def _expand_sector_contagion(self, query: str, entity: str) -> List[Dict]:
        """Expand based on sector interdependencies and contagion effects."""
        expansions = []
        
        # Find sector-related entities
        related_entities = self.kg.cluster_related_entities(entity, similarity_threshold=0.6)
        
        for relation_type, entities in related_entities.items():
            if 'SECTOR' in relation_type or 'CONTAGION' in relation_type:
                for related_entity in entities[:2]:  # Top 2 per relation type
                    expansion_query = f"{query} {related_entity} sector impact spillover effects"
                    expansions.append({
                        'query': expansion_query,
                        'type': 'sector_contagion',
                        'path': [related_entity, entity],
                        'boost': 0.8
                    })
        
        return expansions
    
    async def _expand_economic_indicators(self, query: str, entity: str) -> List[Dict]:
        """Expand based on economic indicators and macroeconomic factors."""
        economic_terms = [
            'interest rates', 'inflation', 'GDP growth', 'unemployment',
            'federal reserve policy', 'consumer confidence', 'market volatility'
        ]
        
        expansions = []
        for term in economic_terms[:3]:  # Top 3 economic factors
            expansion_query = f"{query} {term} economic impact market conditions"
            expansions.append({
                'query': expansion_query,
                'type': 'economic_indicators',
                'path': [term, entity],
                'boost': 0.7
            })
        
        return expansions
    
    def _combine_direct_and_indirect_results(self, direct_results: Dict, 
                                           indirect_results: List[Dict]) -> List[Dict]:
        """Combine and re-rank direct and indirect retrieval results."""
        combined = []
        
        # Add direct results with high base score
        for i, doc in enumerate(direct_results['documents']):
            combined.append({
                'document': doc,
                'metadata': direct_results['metadatas'][i],
                'distance': direct_results['distances'][i],
                'final_score': 1.0 / (1.0 + direct_results['distances'][i]),  # Convert distance to similarity
                'result_type': 'direct'
            })
        
        # Add indirect results with boosted scores
        for result in indirect_results:
            similarity_score = 1.0 / (1.0 + result['distance'])
            boosted_score = similarity_score * result['relevance_boost']
            
            combined.append({
                'document': result['document'],
                'metadata': result['metadata'],
                'distance': result['distance'],
                'final_score': boosted_score,
                'result_type': 'indirect',
                'expansion_type': result['expansion_type'],
                'expansion_path': result['expansion_path']
            })
        
        # Sort by final score and remove duplicates
        combined.sort(key=lambda x: x['final_score'], reverse=True)
        seen_docs = set()
        unique_results = []
        
        for result in combined:
            doc_hash = hash(result['document'][:100])  # Hash first 100 chars as identifier
            if doc_hash not in seen_docs:
                seen_docs.add(doc_hash)
                unique_results.append(result)
        
        return unique_results[:10]  # Return top 10 unique results
    
    def _extract_connection_explanations(self, results: List[Dict]) -> List[str]:
        """Generate explanations for indirect connections found."""
        explanations = []
        
        for result in results:
            if result['result_type'] == 'indirect':
                expansion_type = result.get('expansion_type', 'unknown')
                path = result.get('expansion_path', [])
                
                if expansion_type == 'causal_chain' and len(path) > 2:
                    explanations.append(
                        f"Found indirect connection: {path[0]} → {' → '.join(path[1:-1])} → {path[-1]}"
                    )
                elif expansion_type == 'sector_contagion':
                    explanations.append(
                        f"Sector contagion effect: {path[0]} impacts {path[-1]} through industry interconnections"
                    )
                elif expansion_type == 'temporal_correlation':
                    explanations.append(
                        f"Recent market influence: {path[0]} has been affecting {path[-1]} in recent trends"
                    )
                elif expansion_type == 'economic_indicators':
                    explanations.append(
                        f"Macroeconomic factor: {path[0]} influences {path[-1]} through broader economic conditions"
                    )
        
        return explanations

class EnhancedNewsRAGSystem:
    """Enhanced RAG system with indirect connection discovery capabilities and OpenAI integration."""
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Initialize Azure OpenAI client
        self.openai_client = OpenAIClient(
            api_key=config.get('azure_openai_api_key') or os.getenv('AZURE_OPENAI_API_KEY'),
            model=config.get('azure_deployment') or os.getenv('AZURE_OPENAI_DEPLOYMENT'),
            azure_endpoint=config.get('azure_openai_endpoint') or os.getenv('AZURE_OPENAI_ENDPOINT'),
            azure_api_version=config.get('azure_openai_api_version') or os.getenv('AZURE_OPENAI_API_VERSION'),
            azure_deployment=config.get('azure_deployment') or os.getenv('AZURE_OPENAI_DEPLOYMENT')
        )
        
        # Initialize CSV parser for reading article content
        self.csv_parser = CSVParser()
        
        # Initialize sentence transformer embedding client
        embedding_model = config.get('embedding_model', 'sentence-transformers/all-MiniLM-L6-v2')
        self.embedding_client = SentenceTransformerEmbeddingClient(
            model_name=embedding_model,
            device=config.get('embedding_device')
        )
        
        # Initialize persistent vector database
        chroma_path = config.get('chroma_persist_directory', './chroma_db')
        self.vector_db = ChromaVectorDB(persist_directory=chroma_path)
        
        # Initialize enhanced components
        self.entity_extractor = EntityExtractor()
        self.causal_extractor = CausalRelationshipExtractor()
        self.knowledge_graph = KnowledgeGraph()
        self.indirect_retriever = None
        
        self.processed_articles = []
    
    async def enhanced_ingest_data(self, data_directory: Path, force_reindex: bool = False) -> None:
        """Enhanced data ingestion that builds knowledge graph from CSV files."""
        
        # Check if we can load existing data
        if not force_reindex:
            if self.knowledge_graph.graph_exists() and self.vector_db.count() > 0:
                logger.info("Loading existing knowledge graph and vector database...")
                self.knowledge_graph.load_graph()
                logger.info("Existing data loaded successfully. Use force_reindex=True to rebuild.")
                return
            elif len(self.processed_articles) > 0:
                logger.info("Knowledge graph already built in memory. Use force_reindex=True to rebuild.")
                return
        
        logger.info(f"Starting enhanced data ingestion from {data_directory}")
        
        # Parse CSV files for articles
        articles = self.csv_parser.parse_directory(data_directory)
        if not articles:
            logger.error("No articles found to process")
            return
        
        logger.info(f"Found {len(articles)} articles from CSV files")
        
        # Create chunks for vector database
        all_chunks = []
        for i, article in enumerate(articles):
            # Simple chunking - split by paragraphs
            paragraphs = [p.strip() for p in article.content.split('\n\n') if p.strip()]
            
            for j, paragraph in enumerate(paragraphs):
                if len(paragraph) > 50:  # Only include substantial paragraphs
                    chunk = {
                        'text': paragraph,
                        'metadata': {
                            'title': article.title,
                            'author': article.author,
                            'date': article.date,
                            'source_file': article.source_file,
                            'chunk_index': j
                        }
                    }
                    all_chunks.append(chunk)
        
        logger.info(f"Created {len(all_chunks)} text chunks")
        
        # Generate embeddings using sentence transformers
        logger.info("Generating embeddings with SentenceTransformer...")
        async with self.embedding_client:
            chunk_texts = [chunk['text'] for chunk in all_chunks]
            # Process in smaller batches to avoid memory issues
            batch_size = 100
            all_embeddings = []
            
            for i in range(0, len(chunk_texts), batch_size):
                batch_texts = chunk_texts[i:i + batch_size]
                batch_embeddings = await self.embedding_client.get_embeddings_batch(batch_texts)
                all_embeddings.extend(batch_embeddings)
                
                if i % 500 == 0:
                    logger.info(f"Generated embeddings for {i}/{len(chunk_texts)} chunks")
        
        # Store in persistent vector database
        logger.info("Storing in ChromaDB...")
        self.vector_db.add_chunks(all_chunks, all_embeddings)
        
        # Build knowledge graph from articles
        logger.info("Building knowledge graph from articles...")
        
        for i, article in enumerate(articles):
            try:
                article_id = f"article_{i}"
                timestamp = datetime.now()  # In real system, parse from article.date
                
                # Extract entities
                entities = self.entity_extractor.extract_entities(article.content, article_id)
                
                # Extract causal relationships
                causal_events = self.causal_extractor.extract_causal_events(
                    article.content, entities, article_id, timestamp
                )
                
                # Add to knowledge graph
                for entity in entities:
                    self.knowledge_graph.add_entity(
                        entity.text, entity.label, 
                        {'confidence': entity.confidence, 'article_id': article_id}
                    )
                
                for event in causal_events:
                    self.knowledge_graph.add_causal_event(event)
                
                self.processed_articles.append({
                    'article': article,
                    'entities': entities,
                    'causal_events': causal_events
                })
                
                if i % 100 == 0:
                    logger.info(f"Processed {i}/{len(articles)} articles for knowledge graph")
                    
            except Exception as e:
                logger.error(f"Error processing article {i}: {e}")
                continue
        
        logger.info(f"Knowledge graph built with {self.knowledge_graph.graph.number_of_nodes()} nodes "
                   f"and {self.knowledge_graph.graph.number_of_edges()} edges")
        
        # Save knowledge graph to disk
        logger.info("Saving knowledge graph to disk...")
        self.knowledge_graph.save_graph()
        
        # Initialize indirect connection retriever
        self.indirect_retriever = IndirectConnectionRetriever(
            self.knowledge_graph,
            self.vector_db,
            self.embedding_client
        )
        
        logger.info("Enhanced data ingestion completed successfully")
    
    async def enhanced_query(self, user_query: str, n_results: int = 5) -> Dict[str, Any]:
        """Enhanced query processing with indirect connection discovery and OpenAI generation."""
        
        if not self.indirect_retriever:
            raise RuntimeError("Enhanced system not initialized. Call enhanced_ingest_data() first.")
        
        logger.info(f"Processing enhanced query: {user_query}")
        
        # Extract primary entity from query
        query_entities = self.entity_extractor.extract_entities(user_query, "query")
        if query_entities:
            primary_entity = query_entities[0].text
        else:
            if self.knowledge_graph.graph.number_of_nodes() > 0:
                # Pick a high-degree node as a reasonable starting point
                degrees = dict(self.knowledge_graph.graph.degree())
                primary_entity = max(degrees, key=degrees.get) if degrees else "market"
            else:
                primary_entity = "market"
        
        logger.info(f"Primary entity identified: {primary_entity}")
        
        # Retrieve with indirect connections
        enhanced_results = await self.indirect_retriever.retrieve_with_indirect_connections(
            user_query, primary_entity, n_results
        )
        
        # Prepare context for OpenAI with connection explanations
        retrieved_chunks = enhanced_results['documents']
        connection_explanations = enhanced_results['indirect_connections']
        
        # Generate enhanced response using OpenAI
        response = await self._generate_enhanced_response(
            retrieved_chunks, user_query, connection_explanations
        )
        
        return {
            'response': response,
            'direct_results_count': sum(1 for r in retrieved_chunks if r['result_type'] == 'direct'),
            'indirect_results_count': sum(1 for r in retrieved_chunks if r['result_type'] == 'indirect'),
            'connection_explanations': connection_explanations,
            'primary_entity': primary_entity,
            'retrieved_chunks': len(retrieved_chunks)
        }
    
    async def _generate_enhanced_response(self, retrieved_chunks: List[Dict], 
                                        user_query: str, connection_explanations: List[str]) -> str:
        """Generate enhanced response using OpenAI considering indirect connections."""
        
        # Enhanced system prompt
        system_prompt = """You are an Advanced News Research Assistant with expertise in identifying causal relationships and indirect connections between different sectors, companies, and economic factors.

Your capabilities include:
- Analyzing direct information from news articles
- Identifying indirect causal relationships and cross-sector influences
- Understanding temporal correlations and market contagion effects
- Connecting macroeconomic factors to specific industry performance

Guidelines:
- Provide comprehensive analysis based on the retrieved information
- When direct information is limited, explore indirect connections and causal chains
- Explain HOW different factors might be connected (e.g., supply chain, investor sentiment, regulatory impact)
- Consider multiple time horizons (immediate, short-term, long-term effects)
- Acknowledge uncertainty while providing informed analysis based on available evidence
- Highlight both positive and negative indirect influences
- Use clear, professional language suitable for business and financial analysis
- Structure your response with clear sections when appropriate"""

        # Construct enhanced user prompt
        context_section = "RETRIEVED INFORMATION:\n" + "="*60 + "\n\n"
        
        for i, chunk_data in enumerate(retrieved_chunks, 1):
            context_section += f"Source {i} ({'Direct Match' if chunk_data['result_type'] == 'direct' else 'Indirect Connection'}):\n"
            
            if chunk_data['result_type'] == 'indirect':
                context_section += f"Connection Type: {chunk_data.get('expansion_type', 'Unknown')}\n"
                if 'expansion_path' in chunk_data:
                    path = chunk_data['expansion_path']
                    context_section += f"Connection Path: {' → '.join(path)}\n"
            
            context_section += f"Relevance Score: {chunk_data.get('final_score', 0.0):.3f}\n"
            context_section += f"Content: {chunk_data['document']}\n"
            context_section += "-" * 40 + "\n\n"
        
        if connection_explanations:
            context_section += "IDENTIFIED INDIRECT CONNECTIONS:\n" + "="*60 + "\n"
            for i, explanation in enumerate(connection_explanations, 1):
                context_section += f"{i}. {explanation}\n"
            context_section += "\n"

        user_prompt = f"""{context_section}

USER QUERY: {user_query}

Please provide a comprehensive analysis that:
1. Directly addresses the user's question based on the available information
2. Explores relevant indirect connections and causal relationships
3. Explains the reasoning behind any connections you identify
4. Provides actionable insights where possible
5. Acknowledges any limitations in the analysis

Focus on being informative, analytical, and helpful while maintaining accuracy."""

        try:
            response = await self.openai_client.generate_response(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=1500,
                temperature=0.3  # Lower temperature for more focused analysis
            )
            return response
        except Exception as e:
            logger.error(f"Error generating OpenAI response: {e}")
            # Fallback to simple response
            return self._generate_fallback_response(retrieved_chunks, user_query, connection_explanations)
    
    def _generate_fallback_response(self, retrieved_chunks: List[Dict], 
                                   user_query: str, connection_explanations: List[str]) -> str:
        """Generate a fallback response when OpenAI is unavailable."""
        response_parts = []
        
        response_parts.append(f"Analysis for query: {user_query}\n")
        
        # Add direct findings
        direct_chunks = [c for c in retrieved_chunks if c['result_type'] == 'direct']
        if direct_chunks:
            response_parts.append("DIRECT FINDINGS:")
            for i, chunk in enumerate(direct_chunks[:3], 1):  # Top 3 direct results
                response_parts.append(f"{i}. {chunk['document'][:300]}...")
        
        # Add indirect connections
        if connection_explanations:
            response_parts.append("\nINDIRECT CONNECTIONS IDENTIFIED:")
            for explanation in connection_explanations:
                response_parts.append(f"• {explanation}")
        
        # Add summary
        response_parts.append(f"\nSUMMARY:")
        response_parts.append(f"Analysis based on {len(retrieved_chunks)} retrieved documents, ")
        response_parts.append(f"including {len(direct_chunks)} direct matches and {len(connection_explanations)} indirect connections.")
        
        if not retrieved_chunks:
            response_parts.append("\nNo relevant information found in the knowledge base for this query.")
        
        return "\n".join(response_parts)

# Usage Examples and Integration
class UsageExample:
    """Examples of how to use the enhanced RAG system for indirect connections."""
    
    @staticmethod
    async def example_it_sector_analysis():
        """Example: Analyzing IT sector decline through indirect connections."""
        
        config = {
            'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2',
            'embedding_device': None,  # Use CPU
            # Azure OpenAI config
            'azure_openai_api_key': os.getenv('AZURE_OPENAI_API_KEY'),
            'azure_openai_endpoint': os.getenv('AZURE_OPENAI_ENDPOINT'),
            'azure_openai_api_version': os.getenv('AZURE_OPENAI_API_VERSION', '2024-05-01-preview'),
            'azure_deployment': os.getenv('AZURE_OPENAI_DEPLOYMENT')
        }
        
        # Initialize enhanced system
        enhanced_rag = EnhancedNewsRAGSystem(config)
        
        # Ingest data with knowledge graph construction
        await enhanced_rag.enhanced_ingest_data(Path("./news_data"), force_reindex=True)
        
        # Query about IT sector decline
        query = "Why is the IT sector going down?"
        
        result = await enhanced_rag.enhanced_query(query)
        
        print("="*80)
        print("ENHANCED RAG ANALYSIS WITH OPENAI")
        print("="*80)
        print(f"Query: {query}")
        print(f"Primary Entity: {result['primary_entity']}")
        print(f"Direct Results: {result['direct_results_count']}")
        print(f"Indirect Results: {result['indirect_results_count']}")
        print("\nIdentified Connections:")
        for explanation in result['connection_explanations']:
            print(f"  • {explanation}")
        
        print("\nAI-Generated Analysis:")
        print(result['response'])

# Advanced Techniques Implementation (keeping existing classes)
class TemporalAnalyzer:
    """Analyzes temporal patterns in causal relationships."""
    
    def __init__(self, knowledge_graph: KnowledgeGraph):
        self.kg = knowledge_graph
    
    def detect_leading_indicators(self, target_entity: str, lookback_days: int = 180) -> List[Dict]:
        """Detect entities that historically precede changes in target entity."""
        
        target_events = [event for event in self.kg.temporal_events 
                        if event.effect_entity == target_entity]
        
        # Group by cause entity and analyze timing
        cause_timing = defaultdict(list)
        for event in target_events:
            cause_timing[event.cause_entity].append(event.timestamp)
        
        leading_indicators = []
        for cause_entity, timestamps in cause_timing.items():
            if len(timestamps) >= 3:  # Need multiple occurrences
                avg_lead_time = self._calculate_average_lead_time(timestamps)
                consistency = self._calculate_timing_consistency(timestamps)
                
                leading_indicators.append({
                    'entity': cause_entity,
                    'avg_lead_time_days': avg_lead_time,
                    'consistency_score': consistency,
                    'occurrences': len(timestamps)
                })
        
        return sorted(leading_indicators, key=lambda x: x['consistency_score'], reverse=True)
    
    def _calculate_average_lead_time(self, timestamps: List[datetime]) -> float:
        """Calculate average time between cause events."""
        if len(timestamps) < 2:
            return 0
        
        intervals = []
        for i in range(1, len(timestamps)):
            interval = (timestamps[i] - timestamps[i-1]).days
            intervals.append(interval)
        
        return sum(intervals) / len(intervals)
    
    def _calculate_timing_consistency(self, timestamps: List[datetime]) -> float:
        """Calculate consistency of timing (lower variance = higher consistency)."""
        if len(timestamps) < 2:
            return 0
        
        intervals = [(timestamps[i] - timestamps[i-1]).days 
                    for i in range(1, len(timestamps))]
        
        if not intervals:
            return 0
        
        mean_interval = sum(intervals) / len(intervals)
        variance = sum((x - mean_interval) ** 2 for x in intervals) / len(intervals)
        
        # Convert to consistency score (0-1, higher is more consistent)
        return 1 / (1 + variance / max(mean_interval, 1))

# Main execution example
async def main():
    """Example of using the enhanced RAG system with OpenAI and indirect connections."""
    
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    config = {
        # Sentence Transformer configuration
        'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2',
        'embedding_device': None,  # Use CPU by default
        
        # Azure OpenAI configuration
        'azure_openai_api_key': os.getenv('AZURE_OPENAI_API_KEY'),
        'azure_openai_endpoint': os.getenv('AZURE_OPENAI_ENDPOINT'),
        'azure_openai_api_version': os.getenv('AZURE_OPENAI_API_VERSION', '2024-05-01-preview'),
        'azure_deployment': os.getenv('AZURE_OPENAI_DEPLOYMENT'),
        
        # Persistence configuration
        'chroma_persist_directory': './chroma_db'
    }
    
    # Check if Azure OpenAI env is available
    if not config['azure_openai_api_key'] or not config['azure_openai_endpoint'] or not config['azure_deployment']:
        print("Warning: Azure OpenAI environment variables not set.")
        print("Please set:")
        print("  AZURE_OPENAI_API_KEY='your-azure-openai-key'")
        print("  AZURE_OPENAI_ENDPOINT='https://<your-resource>.openai.azure.com'")
        print("  AZURE_OPENAI_API_VERSION='2024-05-01-preview'  # optional")
        print("  AZURE_OPENAI_DEPLOYMENT='<your-deployment-name>'  # e.g., gpt-4o or gpt-35-turbo")
        return
    
    try:
        # Initialize enhanced system
        print("Initializing Enhanced News RAG System with OpenAI...")
        enhanced_rag = EnhancedNewsRAGSystem(config)
        
        # Ingest data and build knowledge graph
        data_directory = Path(".")
        print("Building knowledge graph from news articles...")
        await enhanced_rag.enhanced_ingest_data(data_directory, force_reindex=False)
        
        print("\n" + "="*80)
        print("ENHANCED RAG SYSTEM - AI-POWERED INDIRECT CONNECTION ANALYSIS")
        print("="*80)
        print("Type your question and press Enter. Type 'exit' to quit.\n")

        while True:
            user_q = input("Your question> ").strip()
            if not user_q:
                continue
            if user_q.lower() in {"exit", "quit", ":q", "q"}:
                print("Goodbye!")
                break
            try:
                result = await enhanced_rag.enhanced_query(user_q, n_results=8)
                print("-" * 60)
                print(f"Primary Entity: {result['primary_entity']}")
                print(f"Direct Results: {result['direct_results_count']}  |  Indirect Results: {result['indirect_results_count']}")
                if result['connection_explanations']:
                    print("Indirect Connections:")
                    for i, explanation in enumerate(result['connection_explanations'], 1):
                        print(f"  {i}. {explanation}")
                print("\nAnswer:")
                print(result['response'])
                print("="*80)
            except Exception as e:
                print(f"Error processing query: {e}")
                continue
    
    except Exception as e:
        print(f"System error: {e}")

if __name__ == "__main__":
    # Required packages:
    """
    pip install sentence-transformers numpy scikit-learn networkx spacy openai chromadb python-dotenv
    python -m spacy download en_core_web_lg
    
    # Set your Azure OpenAI vars (PowerShell examples):
    $env:AZURE_OPENAI_API_KEY = 'your-azure-openai-key'
    $env:AZURE_OPENAI_ENDPOINT = 'https://<your-resource>.openai.azure.com'
    $env:AZURE_OPENAI_API_VERSION = '2024-05-01-preview'
    $env:AZURE_OPENAI_DEPLOYMENT = '<your-deployment-name>'
    
    # Or use .env file with these variables
    """
    
    asyncio.run(main())