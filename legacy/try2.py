import os
import asyncio
from dotenv import load_dotenv
from neo4j import GraphDatabase

from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.indexes import create_vector_index

from sentence_transformers import SentenceTransformer
from graph_Schme import graph_scheme

load_dotenv()

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIMS = 384

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


class LocalEmbedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str):
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


def create_indexes(driver):
    # Vector index (safe-guard if already exists)
    try:
        create_vector_index(
            driver,
            name="chunkEmbeddings",
            label="Chunk",
            embedding_property="embedding",
            dimensions=EMBED_DIMS,
            similarity_fn="cosine",
        )
    except Exception as e:
        # Most common: "index already exists"
        print(f"[index] Skipping create_vector_index: {e}")

    with driver.session() as session:
        session.run("""
        CREATE CONSTRAINT chunk_id IF NOT EXISTS
        FOR (c:Chunk) REQUIRE c.id IS UNIQUE
        """)
        session.run("""
        CREATE INDEX model_id IF NOT EXISTS
        FOR (m:Model) ON (m.id)
        """)
        session.run("""
        CREATE INDEX dataset_id IF NOT EXISTS
        FOR (d:Dataset) ON (d.id)
        """)
        session.run("""
        CREATE INDEX paper_id IF NOT EXISTS
        FOR (p:Paper) ON (p.id)
        """)


def make_pipeline(driver):
    llm = OpenAILLM(model_name="gpt-4o", api_key=OPENAI_API_KEY)
    embedder = LocalEmbedder(EMBED_MODEL)

    return SimpleKGPipeline(
        driver=driver,
        llm=llm,
        embedder=embedder,
        entities=graph_scheme["entities"],
        relations=graph_scheme["relations"] ,
          from_pdf=False  )


def fetch_texts(driver, cypher, limit=300):
    with driver.session() as session:
        return session.run(cypher, limit=limit).data()


FETCH_MODEL_TEXT = """
MATCH (m:Model)
WHERE m.description IS NOT NULL AND trim(m.description) <> ""
RETURN m.id AS id, m.description AS text
LIMIT $limit
"""

FETCH_DATASET_TEXT = """
MATCH (d:Dataset)
WHERE d.description IS NOT NULL AND trim(d.description) <> ""
RETURN d.id AS id, d.description AS text
LIMIT $limit
"""

FETCH_PAPER_TEXT = """
MATCH (p:Paper)
WHERE p.summary IS NOT NULL AND trim(p.summary) <> ""
RETURN p.id AS id, p.summary AS text
LIMIT $limit
"""


async def ingest_all(pipeline, items):
    """
    items: list of tuples (source_id, text)
    """
    for source_id, text in items:
        # If your version needs document_text instead of text, switch here.
        await pipeline.run_async(text=text, metadata={"source_id": source_id})


VECTOR_SEARCH = """
CALL db.index.vector.queryNodes($index_name, $k, $query_vec)
YIELD node, score
RETURN node.id AS chunk_id, node.text AS text, score
ORDER BY score DESC
"""

def vector_search(driver, query_vec, k=5, index_name="chunkEmbeddings"):
    with driver.session() as session:
        return session.run(
            VECTOR_SEARCH,
            index_name=index_name,
            k=k,
            query_vec=query_vec,
        ).data()


def main():
    if not (NEO4J_URI and NEO4J_USERNAME and NEO4J_PASSWORD and OPENAI_API_KEY):
        raise RuntimeError("Missing env vars. Check NEO4J_* and OPENAI_API_KEY in .env")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

    # 1) Indexes
    create_indexes(driver)

    # 2) Build pipeline
    pipeline = make_pipeline(driver)

    # 3) Fetch texts
    models = fetch_texts(driver, FETCH_MODEL_TEXT, limit=300)
    datasets = fetch_texts(driver, FETCH_DATASET_TEXT, limit=300)
    papers = fetch_texts(driver, FETCH_PAPER_TEXT, limit=300)

    items = []
    items += [(f"Model:{r['id']}", r["text"]) for r in models]
    items += [(f"Dataset:{r['id']}", r["text"]) for r in datasets]
    items += [(f"Paper:{r['id']}", r["text"]) for r in papers]

    print(f"Ingesting {len(items)} text blobs...")

    # 4) Ingest (single asyncio.run)
    asyncio.run(ingest_all(pipeline, items))

    # 5) Test retrieval
    local = SentenceTransformer(EMBED_MODEL)
    qvec = local.encode(["model trained on code summarization"], normalize_embeddings=True)[0].tolist()

    hits = vector_search(driver, qvec, k=5)
    for h in hits:
        print(h["score"], h["chunk_id"], h["text"][:120])

    driver.close()
    print("Done.")


if __name__ == "__main__":
    main()