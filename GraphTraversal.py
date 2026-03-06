from typing import List, Dict, Any
from GraphRag import Neo4jConnection


class GraphTraversal:
    """Graph-only traversal and graph-based reranking."""

    def __init__(self, neo4j_conn: Neo4jConnection):
        self.neo4j = neo4j_conn

    def rerank_models_with_graph_boost(self, candidates: List[Dict[str, Any]], top_n: int = 5) -> List[Dict[str, Any]]:
        """
        Input: candidates from chunk semantic search, e.g.
          [{"id": "...", "semantic_score": 0.83, "evidence": [...]}, ...]

        Output: same list enriched with:
          relationship_count, connected_types, graph_boost, final_score
        """
        if not candidates:
            return []

        context_query = """
        MATCH (m:Model {id: $id})
        OPTIONAL MATCH (m)-[r]-(connected)
        WITH count(DISTINCT r) as rel_count,
             collect(DISTINCT labels(connected)[0]) as connected_types
        RETURN rel_count, connected_types
        """

        enriched = []
        for c in candidates:
            model_id = c.get("id")
            if not model_id:
                continue

            ctx = self.neo4j.execute_query(context_query, {"id": model_id})
            rel_count = int(ctx[0]["rel_count"]) if ctx else 0
            connected_types = ctx[0]["connected_types"] if ctx else []

            # Keep your same boost rule (max 0.2)
            graph_boost = min(0.2, rel_count * 0.02) if rel_count > 0 else 0.0

            semantic_score = float(c.get("semantic_score", 0.0))
            final_score = semantic_score + graph_boost

            enriched.append({
                **c,
                "relationship_count": rel_count,
                "connected_types": connected_types,
                "graph_boost": graph_boost,
                "final_score": final_score,
            })

        enriched.sort(key=lambda x: x["final_score"], reverse=True)
        return enriched[:top_n]

    def get_model_recommendations(self, task_description: str) -> List[Dict[str, Any]]:
        """
        Graph-first recommendations by matching SETask labels and expanding.
        """
        task_query = """
        MATCH (set:SETask)
        WHERE toLower(set.label) CONTAINS toLower($task)
           OR toLower($task) CONTAINS toLower(set.label)
        MATCH (m:Model)-[:SUITABLE_FOR]->(set)
        OPTIONAL MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        OPTIONAL MATCH (m)-[:CITES]->(p:Paper)
        OPTIONAL MATCH (m)-[:IS_FINETUNED_FROM]->(base:Model)
        OPTIONAL MATCH (m)-[:DEFINED_FOR]->(t:Task)

        RETURN m.id as model_id,
               m.name as model_name,
               m.description as description,
               m.downloads as downloads,
               m.likes as likes,
               set.label as se_task,
               collect(DISTINCT d.name) as datasets,
               collect(DISTINCT p.title) as papers,
               collect(DISTINCT base.name) as base_models,
               collect(DISTINCT t.label) as tasks
        ORDER BY m.downloads DESC
        LIMIT 10
        """
        return self.neo4j.execute_query(task_query, {"task": task_description})

    def expand_context(self, seed_entities: List[Dict[str, Any]], depth: int = 2) -> List[Dict[str, Any]]:
        """
        Expand from seed entities to gather broader context.
        Expects items to contain 'id' or 'model_id' and optionally 'entity_type'.
        """
        expanded = []
        for entity in seed_entities:
            entity_id = entity.get("id") or entity.get("model_id")
            entity_type = entity.get("entity_type", "Model")

            if entity_type == "Model" and entity_id:
                ctx = self.neo4j.get_model_context(entity_id, depth)
                if ctx:
                    expanded.append({"seed": entity, "context": ctx.get("context", [])})

        return expanded