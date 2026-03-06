import os
from typing import List, Dict, Any
from dataclasses import dataclass
from enum import Enum
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")


@dataclass
class QueryResult:
    """Represents a query result from the graph"""
    content: str
    metadata: Dict[str, Any]
    score: float
    path: List[str]


class SearchStrategy(Enum):
    HYBRID = "hybrid"
    GRAPH_FIRST = "graph_first"
    VECTOR_FIRST = "vector_first"


class GraphRAGConfig:
    def __init__(
        self,
        neo4j_uri: str = NEO4J_URI,
        neo4j_user: str = NEO4J_USERNAME,
        neo4j_password: str = NEO4J_PASSWORD,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_depth: int = 3,
        top_k: int = 10,
    ):
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.embedding_model = embedding_model
        self.max_depth = max_depth
        self.top_k = top_k


class Neo4jConnection:
    """Handles Neo4j database connections and queries"""

    def __init__(self, config: GraphRAGConfig):
        self.config = config
        self.driver = GraphDatabase.driver(
            config.neo4j_uri,
            auth=(config.neo4j_user, config.neo4j_password),
            connection_timeout=30,
            max_connection_lifetime=3600,
            max_connection_pool_size=50,
        )

        # Optional: create chunk vector index here (LangChain can also do it)
        self._create_vector_indexes()

    def _create_vector_indexes(self):
        """
        For chunk-based retrieval, you mainly need a Chunk embedding vector index.
        If LangChain creates it for you, this is still harmless (IF NOT EXISTS).
        """
        chunk_index_query = """
        CREATE VECTOR INDEX chunk_embedding_index IF NOT EXISTS
        FOR (c:Chunk) ON (c.embedding)
        OPTIONS {indexConfig: {
          `vector.dimensions`: 384,
          `vector.similarity_function`: 'cosine'
        }}
        """

        try:
            with self.driver.session() as session:
                session.run(chunk_index_query)
        except Exception as e:
            print(f"Note: Vector index may already exist or need Neo4j 5.11+: {e}")

    def close(self):
        self.driver.close()

    def execute_query(self, query: str, params: Dict = None) -> List[Dict]:
        with self.driver.session() as session:
            result = session.run(query, params or {})
            return [record.data() for record in result]

    def get_model_context(self, model_id: str, depth: int = 1) -> Dict:
        query = f"""
        MATCH path = (m:Model)-[*1..{depth}]-(connected)
        WHERE m.id = $model_id
        RETURN m,
               collect(DISTINCT {{
                   node: connected,
                   relationship: type(relationships(path)[0]),
                   node_labels: labels(connected),
                   path: [node in nodes(path) | node.id]
               }}) as context
        """
        result = self.execute_query(query, {"model_id": model_id})
        return result[0] if result else {}

    def search_by_criteria(self, criteria: Dict) -> List[Dict]:
        where_clauses = []
        params = {}

        for key, value in criteria.items():
            if value:
                where_clauses.append(f"m.{key} = ${key}")
                params[key] = value

        where_str = " AND ".join(where_clauses) if where_clauses else "1=1"

        query = f"""
        MATCH (m:Model)
        WHERE {where_str}
        RETURN m
        LIMIT 50
        """

        return self.execute_query(query, params)