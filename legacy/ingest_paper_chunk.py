import os
import re
from typing import List
from dotenv import load_dotenv
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

from neo4j import GraphDatabase 
from neo4j_graphrag.llm import OpenAILLM 
from neo4j_graphrag.embeddings import OpenAIEmbeddings 
from neo4j_graphrag.retrievers import VectorRetriever, VectorCypherRetriever, Text2CypherRetriever
from neo4j_graphrag.generation import GraphRAG 
from neo4j_graphrag.schema import get_schema 


load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384 dims

# --- chunking ---
def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> List[str]:
    """
    Simple chunker with overlap.
    Good enough to start. Later you can switch to token-based chunking.
    """
    if not text:
        return []

    # Normalize whitespace a bit
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = min(n, start + max_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = max(0, end - overlap)

    return chunks


FETCH_PAPERS = """
MATCH (p:Paper)
WHERE p.summary IS NOT NULL AND trim(p.summary) <> ""
  AND EXISTS {
    MATCH (x)-[:CITES]->(p)
    WHERE (x:Model AND (x)-[:SUITABLE_FOR]->(:SETask))
       OR (x:Dataset AND (x)-[:SUITABLE_FOR_Dataset]->(:SETask))
  }
RETURN DISTINCT p.id AS id, p.summary AS summary
LIMIT $limit;
"""

UPSERT_CHUNK = """
MATCH (d:Paper {id: $model_id})
MERGE (c:Chunk {id: $chunk_id})
SET c.text = $text,
    c.embedding = $embedding,
    c.sourceLabel = "Paper",
    c.sourceId = $model_id,
    c.sourceProp = "summary",
    c.idx = $idx
MERGE (d)-[:HAS_CHUNK]->(c)
"""

def main(limit: int = 500):
    if not (NEO4J_URI and NEO4J_USERNAME and NEO4J_PASSWORD):
        raise RuntimeError("Missing Neo4j env vars. Check your .env file.")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    embedder = SentenceTransformer(EMBED_MODEL)

    with driver.session() as session:
        papers = session.run(FETCH_PAPERS, limit=limit).data()

    print(f"Found {len(papers)} Paper nodes with summary")

    for r in papers:
        paper_id = r["id"]
        desc = r["summary"]

        chunks = chunk_text(desc)
        if not chunks:
            continue

        # Embed all chunks at once (faster)
        vectors = embedder.encode(
            chunks,
            normalize_embeddings=True,  # good for cosine similarity
            batch_size=32,
            show_progress_bar=False,
        )

        with driver.session() as session:
            for i, (text, vec) in enumerate(zip(chunks, vectors)):
                chunk_id = f"{paper_id}::summary::{i}"
                session.run(
                    UPSERT_CHUNK,
                    model_id=paper_id,
                    chunk_id=chunk_id,
                    text=text,
                    embedding=vec.tolist(),
                    idx=i,
                )

        print(f"Ingested {len(chunks)} chunks for {paper_id}")

    driver.close()
    print("Done.")

if __name__ == "__main__":
    main(limit=3000)