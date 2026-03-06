import os
import asyncio
from dotenv import load_dotenv
from neo4j import GraphDatabase

from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.indexes import create_vector_index

from graph_Schme import graph_scheme  # your schema dict

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ---- Cypher to fetch your text fields ----
FETCH_MODEL_TEXT = """
MATCH (m:Model)
WHERE m.description IS NOT NULL AND trim(m.description) <> ""
  AND EXISTS {
    MATCH (m)-[:SUITABLE_FOR]-(t:SETask)
  }
RETURN m.id AS id, m.description AS description
LIMIT $limit
"""
FETCH_DATASET_TEXT = """
MATCH (d:Dataset)
WHERE d.description IS NOT NULL AND trim(d.description) <> ""
  AND EXISTS {
    MATCH (d)-[:SUITABLE_FOR_Dataset]-(t:SETask)
  }
RETURN d.id AS id, d.description AS description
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
RETURN DISTINCT p.id AS id, p.summary AS summary
LIMIT $limit;
"""


def fetch_texts(driver, cypher, limit=3000):
    with driver.session() as session:
        return session.run(cypher, limit=limit).data()


def make_pipeline(driver):
    llm = OpenAILLM(model_name="gpt-4o", api_key=OPENAI_API_KEY)

    # IMPORTANT: This must match the embeddings you will use for queries later
    embedder = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

    pipeline = SimpleKGPipeline(
        driver=driver,
        llm=llm,
        embedder=embedder,
        entities=graph_scheme["entities"],
        relations=graph_scheme["relations"],
        from_pdf=False,
                )
    return pipeline, embedder


async def ingest_all(pipeline, items):
    for source_id, text in items:
        await pipeline.run_async(text=text)


def ensure_indexes(driver):
    # Create constraints / indexes for speed & uniqueness
    with driver.session() as session:
        session.run("""
        CREATE CONSTRAINT chunk_id IF NOT EXISTS
        FOR (c:Chunk) REQUIRE c.id IS UNIQUE
        """)

    # Create vector index over Chunk.embedding
    # NOTE: OpenAIEmbeddings dims are typically 1536 in this guide setup
    try:
        create_vector_index(
            driver,
            name="chunkEmbeddings",
            label="Chunk",
            embedding_property="embedding",
            dimensions=1536,
            similarity_fn="cosine",
        )
    except Exception as e:
        print(f"[index] Skipping create_vector_index: {e}")


# ---- vector search sanity check ----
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
        raise RuntimeError("Missing env vars. Check .env for NEO4J_* and OPENAI_API_KEY")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

    # 1) Build pipeline (OpenAI LLM + OpenAI embeddings)
    pipeline, embedder = make_pipeline(driver)

    # 2) Fetch texts from your existing graph
    models = fetch_texts(driver, FETCH_MODEL_TEXT, limit=3000)
    datasets = fetch_texts(driver, FETCH_DATASET_TEXT, limit=3000)
    papers = fetch_texts(driver, FETCH_PAPER_TEXT, limit=3000)

    items = []
    items += [(f"Model:{r['id']}", r["description"]) for r in models]
    items += [(f"Dataset:{r['id']}", r["description"]) for r in datasets]
    items += [(f"Paper:{r['id']}", r["summary"]) for r in papers]

    print(f"Ingesting {len(items)} texts...")

    # 3) Run ingestion (chunk + embed + write Chunk nodes)
    asyncio.run(ingest_all(pipeline, items))

    # 4) Create indexes AFTER ingestion (safe either way)
    ensure_indexes(driver)

    # 5) Sanity check vector retrieval using SAME embedder (OpenAIEmbeddings)
    query = "model trained on code summarization"
    qvec = embedder.embed_query(query)

    hits = vector_search(driver, qvec, k=5)
    for h in hits:
        print(h["score"], h["chunk_id"], h["text"][:120])

    driver.close()
    print("Done.")


if __name__ == "__main__":
    main()