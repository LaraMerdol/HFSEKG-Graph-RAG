import os
import json
import atexit
import re
from typing import Any, Dict, List

# Avoid Transformers trying to import TensorFlow/Keras
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

from dotenv import load_dotenv
from neo4j import GraphDatabase, Driver
from sentence_transformers import SentenceTransformer
from openai import OpenAI

load_dotenv()

# ----------------------------
# Configuration
# ----------------------------
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
VECTOR_INDEX_NAME = os.getenv("NEO4J_VECTOR_INDEX", "chunk_embedding")

if not (NEO4J_URI and NEO4J_USERNAME and NEO4J_PASSWORD):
    raise RuntimeError("Missing Neo4j env vars. Check your .env file.")

if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY env var.")

# ----------------------------
# Cypher queries
# ----------------------------
CYPHER_VECTOR_ONLY = f"""
CALL db.index.vector.queryNodes('{VECTOR_INDEX_NAME}', $k, $qEmbedding)
YIELD node AS c, score
OPTIONAL MATCH (m:Model)-[:HAS_CHUNK]->(c)
OPTIONAL MATCH (d:Dataset)-[:HAS_CHUNK]->(c)
OPTIONAL MATCH (p:Paper)-[:HAS_CHUNK]->(c)
WITH c, score,
     CASE
       WHEN m IS NOT NULL THEN 'Model'
       WHEN d IS NOT NULL THEN 'Dataset'
       WHEN p IS NOT NULL THEN 'Paper'
       ELSE 'Unknown'
     END AS source_type,
     coalesce(m.id, d.id, p.id) AS source_id,
     coalesce(m.name, d.name, p.title) AS source_name
RETURN score, c.text AS chunk_text, source_type, source_id, source_name
ORDER BY score DESC
LIMIT $limit
"""

CYPHER_GRAPH_ONLY = """
MATCH (se:SETask)
WHERE toLower(se.label) CONTAINS toLower($seTaskQuery)
MATCH (m:Model)-[:SUITABLE_FOR]->(se)
OPTIONAL MATCH (m)-[:TRAINED_ON]->(d:Dataset)
OPTIONAL MATCH (m)-[:CITES]->(p:Paper)
OPTIONAL MATCH (m)-[:IS_FINETUNED_FROM]->(base:Model)
OPTIONAL MATCH (m)-[:IS_ADAPTER_OF]->(adapterBase:Model)
RETURN
  m.id AS model_id,
  m.name AS model_name,
  se.label AS se_task,
  collect(DISTINCT d.name)[0..5] AS datasets,
  collect(DISTINCT p.title)[0..5] AS papers,
  collect(DISTINCT base.name)[0..3] AS finetuned_from,
  collect(DISTINCT adapterBase.name)[0..3] AS adapter_of
LIMIT $limit
"""

CYPHER_GRAPH_SHORTEST = """
MATCH (se:SETask)
WHERE toLower(se.label) CONTAINS toLower($seTaskQuery)

MATCH (m:Model)
MATCH sp = shortestPath(
  (m)-[
    :SUITABLE_FOR|
    IS_FINETUNED_FROM|
    IS_ADAPTER_OF|
    IS_MERGE_OF|
    IS_QUANTIZED_FROM|
    CITES|
    TRAINED_ON|
    DEFINED_FOR
  *1..$maxHops]-(se)
)

WITH m, se, sp, length(sp) AS hops
ORDER BY hops ASC, m.likes DESC, m.downloads DESC
LIMIT $limit

RETURN
  m.id AS model_id,
  m.name AS model_name,
  se.label AS se_task,
  hops AS distance_hops,
  [n IN nodes(sp) | labels(n)[0] + ":" + coalesce(n.id, n.name, n.title, n.label)] AS path_nodes,
  [r IN relationships(sp) | type(r)] AS path_rels
ORDER BY distance_hops ASC, m.likes DESC, m.downloads DESC
"""

# ----------------------------
# Reusable global clients
# ----------------------------
_embedder = SentenceTransformer(EMBED_MODEL)
_driver: Driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)
_openai_client = OpenAI(api_key=OPENAI_API_KEY)

atexit.register(_driver.close)

# ----------------------------
# Helpers
# ----------------------------
def validate_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got: {value}")

def embed_question(question: str) -> List[float]:
    if not question or not question.strip():
        raise ValueError("question cannot be empty")
    return _embedder.encode([question], normalize_embeddings=True)[0].tolist()

def strip_code_fences(text: str) -> str:
    text = text.strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    return text.strip()

def retrieve(
    question: str,
    se_task_query: str,
    k: int = 20,
    limit: int = 10,
    use_shortest: bool = True,
    max_hops: int = 1,
) -> Dict[str, List[Dict[str, Any]]]:
    validate_positive_int("k", k)
    validate_positive_int("limit", limit)
    validate_positive_int("max_hops", max_hops)

    q_vec = embed_question(question)

    with _driver.session() as session:
        vector_rows = session.run(
            CYPHER_VECTOR_ONLY,
            qEmbedding=q_vec,
            k=k,
            limit=limit,
        ).data()

        if use_shortest:
            graph_rows = session.run(
                CYPHER_GRAPH_SHORTEST,
                seTaskQuery=se_task_query,
                maxHops=max_hops,
                limit=limit,
            ).data()
        else:
            graph_rows = session.run(
                CYPHER_GRAPH_ONLY,
                seTaskQuery=se_task_query,
                limit=limit,
            ).data()

    return {
        "vector": vector_rows,
        "graph": graph_rows,
    }

def build_llm_payload(question: str, retrieval: Dict[str, Any], top_n: int) -> Dict[str, Any]:
    return {
        "question": question,
        "vector_results": retrieval.get("vector", [])[:50],
        "graph_results": retrieval.get("graph", [])[:50],
        "output_requirements": {
            "top_n": top_n,
            "fields": [
                "model_id",
                "model_name",
                "confidence_0_1",
                "why",
                "vector_evidence",
                "graph_evidence",
                "notes_on_conflicts",
            ],
        },
    }

def llm_summarize(question: str, retrieval: Dict[str, Any], top_n: int = 5):
    validate_positive_int("top_n", top_n)


    #SO, this is the current version, in the future we can let more advaced tecniques sucha s LLM to enable cypher query writing and so on!!
    system_prompt = (
        "You are a GraphRAG decision module for software engineering model search.\n"
        "You receive two independent retrieval outputs:\n"
        "1) vector search chunks (text evidence)\n"
        "2) graph traversal candidates (structured relations/path)\n"
        "Decide the best model recommendations for the user's question.\n"
        "If vector and graph disagree, explain why and prefer stronger evidence.\n"
        "Always cite evidence from the provided inputs using short quoted snippets.\n"
        "Return valid JSON only. Do not use markdown fences."
    )

    payload = build_llm_payload(question, retrieval, top_n)

    response = _openai_client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {
                "role": "system",
                "content": [{"type": "input_text", "text": system_prompt}],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": json.dumps(payload, ensure_ascii=False)}],
            },
        ],
    )

    raw_text = response.output_text.strip()
    cleaned_text = strip_code_fences(raw_text)

    try:
        return json.loads(cleaned_text)
    except json.JSONDecodeError:
        return {
            "raw_output": raw_text,
            "warning": "Model output was not valid JSON."
        }

def print_retrieval(retrieval: Dict[str, Any], use_shortest: bool) -> None:
    print("\n=== VECTOR RESULTS ===")
    for i, row in enumerate(retrieval["vector"], 1):
        chunk = (row.get("chunk_text") or "").replace("\n", " ")[:200]
        print(
            f"{i}) score={row.get('score', 0):.4f} | "
            f"{row.get('source_type')}:{row.get('source_name')} ({row.get('source_id')})"
        )
        print(f"    {chunk}...")

    if use_shortest:
        print("\n=== GRAPH RESULTS (SHORTEST PATH) ===")
        for i, row in enumerate(retrieval["graph"], 1):
            print(
                f"{i}) {row.get('model_name')} ({row.get('model_id')}) "
                f"| SETask: {row.get('se_task')}"
            )
            print(f"    Hops: {row.get('distance_hops')}")
            print(f"    Path rels: {row.get('path_rels')}")
    else:
        print("\n=== GRAPH RESULTS (DIRECT RELATIONS) ===")
        for i, row in enumerate(retrieval["graph"], 1):
            print(
                f"{i}) {row.get('model_name')} ({row.get('model_id')}) "
                f"| SETask: {row.get('se_task')}"
            )
            print(f"    Datasets: {row.get('datasets')}")
            print(f"    Papers: {row.get('papers')}")

def run_query(
    task_name: str | None = None,
    question: str | None = None,
    use_shortest: bool = False
) -> None:
    if question is None:
        if not task_name or not task_name.strip():
            raise ValueError("task_name cannot be empty when question is not provided")
        task_name = task_name.strip()
        question = f"Which model is good for {task_name}?"
        se_task_query = task_name
    else:
        question = question.strip()
        if not question:
            raise ValueError("question cannot be empty")
        # Ask separately which task keyword should be used for graph search
        se_task_query = input("Enter SETask query for graph search: ").strip()
        if not se_task_query:
            raise ValueError("SETask query cannot be empty")

    retrieval = retrieve(
        question=question,
        se_task_query=se_task_query,
        k=30,
        limit=5,
        use_shortest=use_shortest,
        max_hops=3,
    )

    print(f"\nQuestion: {question}")
    print(f"SETask query: {se_task_query}")
    print_retrieval(retrieval, use_shortest=use_shortest)

    print("\n=== LLM DECISION (JSON) ===")
    decision = llm_summarize(question, retrieval, top_n=5)
    print(json.dumps(decision, indent=2, ensure_ascii=False))


def main():
    use_shortest = False

    print("Interactive model search")
    print("Type a task name like: rapid prototyping")
    print("Type 'Q' to enter a custom full question")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("Enter task name (or Q): ").strip()

        if not user_input:
            print("Please enter a non-empty value.\n")
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Exiting.")
            break

        try:
            if user_input.lower() == "q":
                custom_question = input("Enter your full question: ").strip()
                if not custom_question:
                    print("Question cannot be empty.\n")
                    continue
                run_query(question=custom_question, use_shortest=use_shortest)
            else:
                run_query(task_name=user_input, use_shortest=use_shortest)

        except Exception as e:
            print(f"\nError: {e}")

        print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()