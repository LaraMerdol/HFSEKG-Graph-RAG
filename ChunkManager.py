import os
from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
import numpy as np
from dataclasses import dataclass, asdict
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib
from enum import Enum


@dataclass
class Chunk:
    """Represents a text chunk from an entity"""
    id: str
    entity_id: str
    entity_type: str  # 'Model', 'Dataset', 'Paper'
    text: str
    embedding: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = None
    
    def to_dict(self):
        data = asdict(self)
        if self.embedding is not None:
            data['embedding'] = self.embedding.tolist()
        return data

class ChunkConfig:
    """Configuration for chunking"""
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model

class Neo4jChunkExtractor:
    """Extract text from Neo4j for chunking"""
    
    # ---- Cypher queries for fetching text fields ----
    FETCH_MODEL_TEXT = """
    MATCH (m:Model)
    WHERE m.description IS NOT NULL AND trim(m.description) <> ""
      AND EXISTS {
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
      }
    RETURN m.id AS id, m.description AS description, 'Model' AS type
    LIMIT $limit
    """
    
    FETCH_DATASET_TEXT = """
    MATCH (d:Dataset)
    WHERE d.description IS NOT NULL AND trim(d.description) <> ""
      AND EXISTS {
        MATCH (d)-[:SUITABLE_FOR_Dataset]->(t:SETask)
      }
    RETURN d.id AS id, d.description AS description, 'Dataset' AS type
    LIMIT $limit
    """
    
    FETCH_PAPER_TEXT = """
    MATCH (p:Paper)
    WHERE p.summary IS NOT NULL AND trim(p.summary) <> ""
      AND EXISTS {
        MATCH (x)-[:CITES]->(p)
        WHERE (x:Model AND (x)-[:SUITABLE_FOR]->(:SETask))
           OR (x:Dataset AND (x)-[:SUITABLE_FOR_Dataset]->(:SETask))
      }
    RETURN DISTINCT p.id AS id, p.summary AS summary, 'Paper' AS type
    LIMIT $limit;
    """
    
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        self.driver.close()
    
    def fetch_texts_for_chunking(self, limit: int = 1000) -> List[Dict]:
        """Fetch all text fields that need chunking"""
        all_texts = []
        
        with self.driver.session() as session:
            # Fetch model descriptions
            model_results = session.run(self.FETCH_MODEL_TEXT, limit=limit)
            for record in model_results:
                all_texts.append({
                    'id': record['id'],
                    'text': record['description'],
                    'type': record['type']
                })
            
            # Fetch dataset descriptions
            dataset_results = session.run(self.FETCH_DATASET_TEXT, limit=limit)
            for record in dataset_results:
                all_texts.append({
                    'id': record['id'],
                    'text': record['description'],
                    'type': record['type']
                })
            
            # Fetch paper summaries
            paper_results = session.run(self.FETCH_PAPER_TEXT, limit=limit)
            for record in paper_results:
                all_texts.append({
                    'id': record['id'],
                    'text': record['summary'],
                    'type': record['type']
                })
        
        return all_texts
    
class ChunkingService:
    """Handles text chunking and embedding generation"""
    
    def __init__(self, config: ChunkConfig):
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        self.embedding_model = SentenceTransformer(config.embedding_model)
        self.chunks: List[Chunk] = []
    
    def create_chunks(self, texts: List[Dict]) -> List[Chunk]:
        """Create chunks from fetched texts"""
        chunks = []
        
        for item in texts:
            entity_id = item['id']
            entity_type = item['type']
            text = item['text']
            
            # Skip if text is too short
            if len(text.strip()) < 50:
                continue
            
            # Split into chunks
            chunk_texts = self.text_splitter.split_text(text)
            
            for i, chunk_text in enumerate(chunk_texts):
                # Create unique chunk ID
                chunk_id = hashlib.md5(
                    f"{entity_id}_{entity_type}_{i}_{chunk_text[:50]}".encode()
                ).hexdigest()
                
                chunk = Chunk(
                    id=chunk_id,
                    entity_id=entity_id,
                    entity_type=entity_type,
                    text=chunk_text,
                    metadata={
                        'chunk_index': i,
                        'total_chunks': len(chunk_texts),
                        'source': f"{entity_type}:{entity_id}"
                    }
                )
                chunks.append(chunk)
        
        self.chunks = chunks
        print(f"Created {len(chunks)} chunks from {len(texts)} documents")
        return chunks
    
    def generate_embeddings(self, chunks: List[Chunk]) -> List[Chunk]:
        """Generate embeddings for all chunks"""
        texts = [chunk.text for chunk in chunks]
        
        # Batch encode for efficiency
        embeddings = self.embedding_model.encode(
            texts, 
            show_progress_bar=True,
            batch_size=32
        )
        
        # Assign embeddings back to chunks
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding
        
        print(f"Generated embeddings for {len(chunks)} chunks")
        return chunks
    
    def process_all(self, texts: List[Dict]) -> List[Chunk]:
        """Complete pipeline: chunk + embed"""
        chunks = self.create_chunks(texts)
        chunks = self.generate_embeddings(chunks)
        return chunks