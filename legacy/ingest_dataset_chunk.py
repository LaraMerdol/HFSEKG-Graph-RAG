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


FETCH_DATASETS = """
MATCH (d:Dataset)
WHERE d.description IS NOT NULL AND trim(d.description) <> ""
  AND EXISTS {
    MATCH (d)-[:SUITABLE_FOR_Dataset]-(t:SETask)
  }
RETURN d.id AS id, d.description AS description
LIMIT $limit
"""

UPSERT_CHUNK = """
MATCH (d:Dataset {id: $model_id})
MERGE (c:Chunk {id: $chunk_id})
SET c.text = $text,
    c.embedding = $embedding,
    c.sourceLabel = "Dataset",
    c.sourceId = $model_id,
    c.sourceProp = "description",
    c.idx = $idx
MERGE (d)-[:HAS_CHUNK]->(c)
"""

def main(limit: int = 500):
    if not (NEO4J_URI and NEO4J_USERNAME and NEO4J_PASSWORD):
        raise RuntimeError("Missing Neo4j env vars. Check your .env file.")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    embedder = SentenceTransformer(EMBED_MODEL)

    with driver.session() as session:
        datasets = session.run(FETCH_DATASETS, limit=limit).data()

    print(f"Found {len(datasets)} Dataset nodes with description")

    for r in datasets:
        dataset_id = r["id"]
        desc = r["description"]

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
                chunk_id = f"{dataset_id}::description::{i}"
                session.run(
                    UPSERT_CHUNK,
                    model_id=dataset_id,
                    chunk_id=chunk_id,
                    text=text,
                    embedding=vec.tolist(),
                    idx=i,
                )

        print(f"Ingested {len(chunks)} chunks for {dataset_id}")

    driver.close()
    print("Done.")

if __name__ == "__main__":
    main(limit=3000)