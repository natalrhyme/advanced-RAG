#!/usr/bin/env python3
"""
Test script for the Enhanced RAG System with CSV reading and Sentence Transformers
"""

import asyncio
import logging
from pathlib import Path
from RAG import EnhancedNewsRAGSystem

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_rag_system():
    """Test the enhanced RAG system with sample data."""
    
    # Configuration for sentence transformers
    config = {
        'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2',
        'embedding_device': None,  # Use CPU
    }
    
    try:
        # Initialize the enhanced RAG system
        print("🚀 Initializing Enhanced RAG System...")
        enhanced_rag = EnhancedNewsRAGSystem(config)
        
        # Create sample CSV data directory
        data_dir = Path("./sample_data")
        data_dir.mkdir(exist_ok=True)
        
        # Create a sample CSV file with news articles
        sample_csv_content = '''title,content,date,author,url
"Tech Sector Decline","The technology sector has been experiencing significant declines in recent months. Major tech companies like Apple, Microsoft, and Google have reported lower-than-expected earnings. This decline is attributed to several factors including rising interest rates, supply chain disruptions, and changing consumer spending patterns. The Federal Reserve's monetary policy has particularly impacted growth stocks, as higher interest rates make future earnings less valuable.","2024-01-15","Tech News","https://technews.com/tech-decline"
"Interest Rate Impact","The Federal Reserve's decision to raise interest rates has had widespread effects across financial markets. Banking stocks have benefited from higher net interest margins, while technology and growth stocks have suffered. Real estate markets are also feeling the pressure as mortgage rates increase, leading to slower home sales.","2024-01-20","Financial Times","https://financialtimes.com/interest-rates"
"Supply Chain Issues","Global supply chain disruptions continue to impact multiple industries. The semiconductor shortage has particularly affected automotive and technology sectors, leading to production delays and increased costs. These disruptions have contributed to inflationary pressures and affected corporate profit margins.","2024-01-25","Business Daily","https://businessdaily.com/supply-chain"
"Banking Performance","Banks have shown mixed performance in the current economic environment. While higher interest rates have improved net interest margins, concerns about loan quality and economic slowdown have weighed on stock prices. The sector's performance is closely tied to the overall economic outlook.","2024-01-30","Banking Weekly","https://bankingweekly.com/performance"
"Real Estate Trends","The real estate market is experiencing significant changes due to rising mortgage rates and economic uncertainty. Home sales have slowed as affordability becomes a major concern for buyers. The market's future depends heavily on interest rate trends and economic recovery patterns.","2024-02-05","Real Estate Journal","https://rejournal.com/market-trends"'''
        
        sample_csv_path = data_dir / "sample_news.csv"
        with open(sample_csv_path, 'w', encoding='utf-8') as f:
            f.write(sample_csv_content)
        
        print(f"📁 Created sample CSV file: {sample_csv_path}")
        
        # Ingest data and build knowledge graph
        print("📊 Building knowledge graph from CSV articles...")
        await enhanced_rag.enhanced_ingest_data(data_dir, force_reindex=True)
        
        # Test queries
        test_queries = [
            "Why is the technology sector declining?",
            "How do interest rates affect different sectors?",
            "What are the impacts of supply chain disruptions?",
            "How does banking sector performance relate to other industries?",
            "What factors influence real estate market trends?"
        ]
        
        print("\n" + "="*80)
        print("🧠 ENHANCED RAG SYSTEM - INDIRECT CONNECTION ANALYSIS")
        print("="*80)
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n🔍 Query {i}: {query}")
            print("-" * 60)
            
            try:
                result = await enhanced_rag.enhanced_query(query, n_results=5)
                
                print(f"🎯 Primary Entity: {result['primary_entity']}")
                print(f"📈 Direct Results: {result['direct_results_count']}")
                print(f"🔗 Indirect Results: {result['indirect_results_count']}")
                
                if result['connection_explanations']:
                    print("\n🔗 Indirect Connections Found:")
                    for j, explanation in enumerate(result['connection_explanations'], 1):
                        print(f"  {j}. {explanation}")
                
                print(f"\n📝 Analysis:\n{result['response']}")
                print("="*80)
                
            except Exception as e:
                print(f"❌ Error processing query: {e}")
                continue
        
        print("\n✅ RAG System test completed successfully!")
        
    except Exception as e:
        print(f"❌ System error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🔧 Testing Enhanced RAG System with CSV Reading and Sentence Transformers")
    print("📦 Required packages: sentence-transformers, numpy, scikit-learn, networkx, spacy")
    print("📥 Install with: pip install sentence-transformers numpy scikit-learn networkx spacy")
    print("📥 Download spaCy model: python -m spacy download en_core_web_lg")
    print()
    
    asyncio.run(test_rag_system())
