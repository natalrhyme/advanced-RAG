# Enhanced RAG System with Indirect Connection Discovery

This enhanced RAG (Retrieval-Augmented Generation) system reads news articles from CSV files and uses Sentence Transformers for embeddings to discover indirect connections between different sectors, companies, and economic factors.

## Features

- **CSV File Reading**: Reads news articles from CSV files with flexible column mapping
- **Sentence Transformers**: Uses local sentence transformer models for embeddings (no API keys required)
- **Indirect Connection Discovery**: Identifies causal relationships and cross-domain influences
- **Knowledge Graph**: Builds a graph of entity relationships for advanced analysis
- **Entity Extraction**: Enhanced entity extraction for financial and business domains
- **Causal Relationship Analysis**: Extracts causal relationships from text using pattern matching

## Installation

### Required Packages

```bash
pip install sentence-transformers numpy scikit-learn networkx spacy aiohttp
python -m spacy download en_core_web_lg
```

### Optional GPU Support

If you have a CUDA-capable GPU, you can enable GPU acceleration:

```python
config = {
    'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2',
    'embedding_device': 'cuda',  # Use GPU
}
```

## Usage

### Basic Setup

```python
import asyncio
from pathlib import Path
from RAG import EnhancedNewsRAGSystem

# Configuration
config = {
    'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2',
    'embedding_device': None,  # Use CPU
}

# Initialize system
enhanced_rag = EnhancedNewsRAGSystem(config)

# Ingest data from CSV files
data_directory = Path("./news_data")
await enhanced_rag.enhanced_ingest_data(data_directory, force_reindex=True)

# Query the system
result = await enhanced_rag.enhanced_query("Why is the IT sector declining?")
print(result['response'])
```

### CSV File Format

The system expects CSV files with the following columns (flexible mapping):

```csv
title,content,date,author,url
"Article Title","Article content goes here...","2024-01-15","Author Name","https://example.com"
```

**Supported column names:**
- **Title**: `title`, `headline`
- **Content**: `content`, `text`, `body`
- **Date**: `date`, `published_date`
- **Author**: `author`, `source`
- **URL**: `url` (optional)

### Available Sentence Transformer Models

The system supports various sentence transformer models:

- `sentence-transformers/all-MiniLM-L6-v2` (default, fast, good quality)
- `sentence-transformers/all-mpnet-base-v2` (better quality, slower)
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (multilingual)

## Example Queries

The system is designed to answer complex queries that benefit from indirect connection discovery:

- "Why is the IT sector going down?"
- "How do rising interest rates affect technology stocks?"
- "What's causing the decline in banking sector performance?"
- "How does real estate market weakness impact other sectors?"
- "What are the indirect effects of supply chain disruptions on tech companies?"

## System Architecture

### Components

1. **CSVParser**: Reads and parses CSV files containing news articles
2. **SentenceTransformerEmbeddingClient**: Generates embeddings using sentence transformers
3. **EntityExtractor**: Extracts entities from text with domain-specific enhancement
4. **CausalRelationshipExtractor**: Identifies causal relationships in text
5. **KnowledgeGraph**: Builds and queries a graph of entity relationships
6. **IndirectConnectionRetriever**: Finds indirect connections between concepts
7. **SimpleVectorDB**: In-memory vector database for document storage and retrieval

### Indirect Connection Types

The system identifies several types of indirect connections:

1. **Causal Chains**: A → B → C relationships
2. **Temporal Correlations**: Recent events affecting current conditions
3. **Sector Contagion**: Industry interdependencies and spillover effects
4. **Economic Indicators**: Macroeconomic factors influencing specific sectors

## Testing

Run the test script to see the system in action:

```bash
python test_rag_system.py
```

This will:
1. Create sample CSV data
2. Initialize the RAG system
3. Build the knowledge graph
4. Run example queries
5. Display results with indirect connections

## Advanced Features

### Custom Entity Patterns

You can extend the entity extraction with custom patterns:

```python
# Add custom sector patterns
entity_extractor.sector_patterns['CustomSector'] = ['custom terms', 'industry keywords']
```

### Causal Relationship Patterns

Extend causal relationship detection:

```python
# Add custom causal patterns
causal_extractor.causal_patterns.append(
    (r'(.+?)\s+custom_pattern\s+(.+?)(?:\.|,|;|$)', 'CUSTOM_RELATION')
)
```

### Knowledge Graph Analysis

Analyze the knowledge graph directly:

```python
# Find indirect paths between entities
paths = knowledge_graph.find_indirect_paths("Apple", "Federal Reserve", max_path_length=3)

# Get temporal influences
influences = knowledge_graph.get_temporal_influences("Technology", time_window_days=30)

# Cluster related entities
clusters = knowledge_graph.cluster_related_entities("Banking", similarity_threshold=0.7)
```

## Performance Considerations

- **Memory Usage**: The system loads all embeddings into memory
- **Processing Speed**: Sentence transformers are faster than API-based embeddings
- **Model Size**: Larger models provide better quality but use more memory
- **Batch Processing**: The system processes embeddings in batches for efficiency

## Troubleshooting

### Common Issues

1. **spaCy model not found**: Run `python -m spacy download en_core_web_lg`
2. **Sentence transformers not installed**: Run `pip install sentence-transformers`
3. **Memory issues**: Use a smaller model or reduce batch size
4. **CSV parsing errors**: Check column names and file encoding

### Debug Mode

Enable detailed logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Future Enhancements

- Integration with external LLM APIs for response generation
- Persistent vector database (ChromaDB, Pinecone)
- Advanced temporal analysis
- Multi-language support
- Real-time data ingestion
- Web interface for querying

## License

This project is for educational and research purposes.
